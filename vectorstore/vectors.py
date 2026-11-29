"""The vectors of one index in memory, and nearest-neighbour search over them.

Two implementations with the same interface, chosen per index when it is
created:

- `FlatVectors` (the default): exact search, FAISS's flat index. Every query
  compares against every vector, which is fast up to some hundreds of
  thousands of vectors and is always exactly right.
- `HnswVectors`: approximate search over an HNSW graph. Much faster on large
  indexes (50,000 clustered 384-d vectors: ~0.08 ms a query instead of
  ~3.7 ms, finding the true top 10 ~100% of the time), at the cost of a graph
  that takes seconds to build and ~300 bytes a vector.

Either can hold its vectors compressed, chosen per index too (`precision` in
the search config): "float16" halves their memory and loses next to no
recall; "int8" quarters it, for a few points of recall. Distances are then
computed from the compressed vectors, so they're close, not exact.

Vectors are identified by int64 labels the caller assigns. Callers serialise
all calls with their own lock, which `HnswVectors` also takes (as `lock`)
when a background graph build finishes.
"""

import itertools
import json
import logging
import os
import struct
import threading
import time

import faiss
import numpy as np

from vectorstore import metrics

logger = logging.getLogger(__name__)

EXACT = "exact"
APPROXIMATE = "approximate"
# HNSW parameters: M links per node, and the candidate-list sizes used while
# building and while searching. Larger means better recall, slower, bigger.
DEFAULT_HNSW_M = 32
DEFAULT_EF_CONSTRUCTION = 64
DEFAULT_EF_SEARCH = 64
# Below this many vectors a graph isn't worth building: exact search is
# already well under a millisecond.
MIN_GRAPH_VECTORS = 2000
# A filter matching at most this many vectors (or this fraction of the
# index) is searched exactly over just those: as cheap as walking the graph,
# and exact, where a graph search restricted to a few nodes loses recall.
EXACT_FILTER_ROWS = 20000
EXACT_FILTER_FRACTION = 0.05
# Deleted vectors stay in the graph, skipped by searches, until they are more
# than this fraction of it (and at least MIN_GRAPH_VECTORS); then the vectors
# are compacted and the graph rebuilt.
MAX_DEAD_FRACTION = 0.25
# On an exact index, a filter matching at most this fraction of it is
# answered by copying out just the matching vectors and comparing against
# those; a broader one by a full scan that skips the rest. Measured on
# 100,000 vectors: copying wins below ~4% at 384 dimensions (1%: 0.26 vs
# 0.40 ms), and by more with fewer dimensions; scanning wins above.
FLAT_GATHER_FRACTION = 0.03
# Writes of at least this many vectors to an index with a graph are linked
# into it with the build threads.
PARALLEL_ADD = 256
# Saved graphs (see encode_graph): a graph is saved when it's built, and
# again once the vectors linked in since pass this fraction of it. A saved
# graph is used on load only if at most this fraction of the index's vectors
# would have to be linked in (new or changed since it was saved); otherwise
# building afresh in the background is better than linking them under the
# lock.
RESAVE_FRACTION = 0.25
REUSE_MAX_NEW_FRACTION = 0.25
GRAPH_MAGIC = b"S3VAH-HNSW\x01"
# Precision: how an index holds its vectors in memory, as given or compressed.
FLOAT32, FLOAT16, INT8 = "float32", "float16", "int8"
PRECISIONS = (FLOAT32, FLOAT16, INT8)
# int8 needs each dimension's range, learnt from vectors: an exact index
# holds float32 until it has this many, then compresses them all; an
# approximate one compresses when it builds its graph. Later vectors outside
# the range are clipped to it, so it's widened by this fraction each way
# (measured on 100,000 clustered vectors: recall@10 0.97-0.98 whether learnt
# from 1,000 vectors or all of them; without the margin, 0.95 from 1,000).
INT8_TRAIN_VECTORS = 1000
INT8_RANGE_MARGIN = 0.2


def search_config(mode: str | None = None, precision: str | None = None, **params) -> dict:
    """The manifest's "search" setting for an index: {"mode", ...params},
    plus "precision" if its vectors are held compressed ("float16" or "int8")."""
    mode = mode or EXACT
    precision = precision or FLOAT32
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {list(PRECISIONS)}, not {precision!r}")
    held = {} if precision == FLOAT32 else {"precision": precision}
    if mode == EXACT:
        if any(v is not None for v in params.values()):
            raise ValueError("exact search takes no parameters")
        return {"mode": EXACT, **held}
    if mode != APPROXIMATE:
        raise ValueError(f"search must be '{EXACT}' or '{APPROXIMATE}', not {mode!r}")
    out = {"mode": APPROXIMATE, "m": DEFAULT_HNSW_M, "ef_construction": DEFAULT_EF_CONSTRUCTION,
           "ef_search": DEFAULT_EF_SEARCH, **held}
    for key, value in params.items():
        if key not in out or key in ("mode", "precision"):
            raise ValueError(f"unknown approximate search parameter {key!r}")
        if value is None:
            continue
        limits = {"m": (4, 128), "ef_construction": (8, 1024), "ef_search": (8, 4096)}[key]
        if not isinstance(value, int) or isinstance(value, bool) or not limits[0] <= value <= limits[1]:
            raise ValueError(f"{key} must be an integer from {limits[0]} to {limits[1]}")
        out[key] = value
    return out


def build_threads_from_env() -> int:
    """S3VAH_GRAPH_BUILD_THREADS: threads one graph build may use (default:
    half the cores, so serving keeps the rest)."""
    raw = os.environ.get("S3VAH_GRAPH_BUILD_THREADS", "").strip()
    if not raw:
        return max(1, (os.cpu_count() or 2) // 2)
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"S3VAH_GRAPH_BUILD_THREADS must be a number, not {raw!r}") from None
    if value < 1:
        raise ValueError("S3VAH_GRAPH_BUILD_THREADS must be at least 1")
    return value


def bytes_per_vector(dim: int, kind: str) -> int:
    """Memory one vector takes held as `kind`."""
    return {FLOAT32: 4, FLOAT16: 2, INT8: 1}[kind] * dim


def _quantizer(dim: int, kind: str, train: np.ndarray | None = None):
    """An empty FAISS index holding `kind` (float16 or int8) vectors; int8
    learns its ranges from `train`."""
    qt = faiss.ScalarQuantizer.QT_fp16 if kind == FLOAT16 else faiss.ScalarQuantizer.QT_8bit
    sq = faiss.IndexScalarQuantizer(dim, qt, faiss.METRIC_L2)
    if kind == INT8:
        sq.sq.rangestat = faiss.ScalarQuantizer.RS_minmax
        sq.sq.rangestat_arg = INT8_RANGE_MARGIN
        sq.train(train)
    return sq


def _codes(index, rows: int) -> np.ndarray:
    """A flat-codes index's stored codes, (rows, code size) uint8, without copying."""
    return faiss.rev_swig_ptr(index.codes.data(), rows * index.code_size).reshape(rows, index.code_size)


def _decode(index, rows: int, which=None) -> np.ndarray:
    """Rows `which` (default: all) of a flat index's vectors, as a new float32 array."""
    if isinstance(index, faiss.IndexFlatL2):
        view = faiss.rev_swig_ptr(index.get_xb(), rows * index.d).reshape(rows, index.d)
        return np.array(view if which is None else view[which])
    codes = _codes(index, rows)
    return index.sa_decode(np.ascontiguousarray(codes if which is None else codes[which]))


def encode_graph(graph, labels: np.ndarray, alive: np.ndarray, incarnation: str, m: int, ef_construction: int):
    """A saved graph as buffers to write in order: GRAPH_MAGIC, an 8-byte
    header length, a JSON header, every node's label (int64) and whether
    it was live (uint8), then FAISS's serialisation of the graph (with its
    vectors). `incarnation` ties it to one life of the index."""
    nodes = graph.ntotal
    if len(labels) != nodes or len(alive) != nodes:
        raise ValueError("labels and alive must have one entry per graph node")
    kind = FLOAT32 if isinstance(graph, faiss.IndexHNSWFlat) else _kind_of(faiss.downcast_index(graph.storage))
    header = {"format": 1, "dim": graph.d, "m": m, "ef_construction": ef_construction, "nodes": nodes,
              "incarnation": incarnation}
    if kind != FLOAT32:
        header["precision"] = kind
    header = json.dumps(header).encode()
    return [GRAPH_MAGIC, struct.pack(">Q", len(header)), header, np.ascontiguousarray(labels, dtype="<i8").data,
            np.ascontiguousarray(alive, dtype=np.uint8).data, faiss.serialize_index(graph).data]


def _kind_of(storage) -> str:
    if isinstance(storage, faiss.IndexFlatL2):
        return FLOAT32
    return FLOAT16 if storage.sq.qtype == faiss.ScalarQuantizer.QT_fp16 else INT8


def decode_graph(blob, dim: int, m: int, ef_construction: int, incarnation: str, precision: str = FLOAT32):
    """(graph, labels, alive) from encode_graph's bytes. Raises ValueError if
    they're damaged or don't belong to this index (another incarnation,
    dimension, M, efConstruction or precision)."""
    view = memoryview(blob)
    try:
        if bytes(view[: len(GRAPH_MAGIC)]) != GRAPH_MAGIC:
            raise ValueError("not a saved graph")
        at = len(GRAPH_MAGIC)
        (size,) = struct.unpack(">Q", view[at: at + 8])
        at += 8
        header = json.loads(bytes(view[at: at + size]))
        at += size
        expected = {"format": 1, "dim": dim, "m": m, "ef_construction": ef_construction, "incarnation": incarnation}
        wrong = {k: header.get(k) for k, v in expected.items() if header.get(k) != v}
        if header.get("precision", FLOAT32) != precision:
            wrong["precision"] = header.get("precision", FLOAT32)
        if wrong:
            raise ValueError(f"saved graph doesn't fit this index: {wrong}")
        nodes = header["nodes"]
        labels = np.frombuffer(view[at: at + 8 * nodes], dtype="<i8").astype(np.int64)
        at += 8 * nodes
        alive = np.frombuffer(view[at: at + nodes], dtype=np.uint8).astype(bool)
        at += nodes
        if len(labels) != nodes or len(alive) != nodes:
            raise ValueError("saved graph is damaged: it's shorter than its header says")
        # Already the concrete type. (Not downcast_index: the proxy it'd
        # replace owns the index, and would free it when collected.)
        graph = faiss.deserialize_index(np.frombuffer(view[at:], dtype=np.uint8))
    except (struct.error, json.JSONDecodeError, KeyError, TypeError, RuntimeError) as e:
        raise ValueError(f"saved graph is damaged: {e}") from None
    want = faiss.IndexHNSWFlat if precision == FLOAT32 else faiss.IndexHNSWSQ
    if not isinstance(graph, want) or graph.ntotal != nodes or graph.d != dim or (
        precision != FLOAT32 and _kind_of(faiss.downcast_index(graph.storage)) != precision
    ):
        raise ValueError("saved graph is damaged: its index doesn't match its header")
    return graph, labels, alive


def _hits(distances: np.ndarray, labels: np.ndarray) -> tuple[list[float], list[int]]:
    # FAISS pads short result sets with label -1: drop those.
    keep = labels != -1
    return distances[keep].tolist(), labels[keep].tolist()


class FlatVectors:
    """Exact search: FAISS's flat L2 index, keyed by label. With `precision`
    "float16" or "int8", every query is still compared with every vector,
    but with their compressed form (int8: once there are
    INT8_TRAIN_VECTORS of them to learn its ranges from; float32 till then)."""

    mode = EXACT
    extra_bytes_per_vector = 0

    def __init__(self, dim: int, precision: str = FLOAT32):
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {list(PRECISIONS)}")
        self.dim = dim
        self.kind = precision
        inner = _quantizer(dim, FLOAT16) if precision == FLOAT16 else faiss.IndexFlatL2(dim)
        self._index = faiss.IndexIDMap2(inner)
        self._untrained = precision == INT8  # float32 until there are enough vectors to learn int8's ranges

    @property
    def lossless(self) -> bool:
        """Whether `get` returns exactly the vectors added."""
        return self.kind == FLOAT32

    @property
    def bytes_per_vector(self) -> int:
        return bytes_per_vector(self.dim, self.kind)

    @property
    def ntotal(self) -> int:
        return self._index.ntotal

    def add(self, vectors: np.ndarray, labels: np.ndarray) -> None:
        self._index.add_with_ids(vectors, labels)
        if self._untrained and self._index.ntotal >= INT8_TRAIN_VECTORS:
            self._compress()

    def _compress(self) -> None:
        """Re-hold the float32 vectors as int8, learning the ranges from them."""
        ids = faiss.vector_to_array(self._index.id_map).copy()
        floats = self._index.index.reconstruct_n(0, self._index.ntotal)
        index = faiss.IndexIDMap2(_quantizer(self.dim, INT8, floats))
        index.add_with_ids(floats, ids)
        self._index = index
        self._untrained = False

    def remove(self, labels: np.ndarray) -> None:
        if len(labels):
            self._index.remove_ids(labels)

    def get(self, labels: np.ndarray) -> np.ndarray:
        """The stored vectors of `labels` (all present), as a new (n, dim)
        array: decompressed, so not exactly the ones added unless `lossless`."""
        return self._index.reconstruct_batch(labels)

    def search(self, q: np.ndarray, k: int, allowed=None, exact: bool = False):
        """(squared L2 distances, labels), closest first, of up to k vectors
        (among the `allowed` labels, a collection, if given)."""
        k = min(k, self.ntotal if allowed is None else len(allowed))
        if k <= 0:
            return [], []
        if allowed is None:
            distances, labels = self._index.search(q, k)
            return _hits(distances[0], labels[0])
        wanted = np.fromiter(allowed, dtype=np.int64, count=len(allowed))
        if len(wanted) <= FLAT_GATHER_FRACTION * self.ntotal:
            # Few matches: compare against just their vectors (looked up by
            # label in C++), not a scan of the whole index.
            distances, rows = faiss.knn(q, self._index.reconstruct_batch(wanted), k)
            keep = rows[0] != -1
            return distances[0][keep].tolist(), wanted[rows[0][keep]].tolist()
        sel = faiss.IDSelectorBatch(wanted)
        distances, labels = self._index.search(q, k, params=faiss.SearchParameters(sel=sel))
        return _hits(distances[0], labels[0])

    def close(self) -> None:
        pass


class HnswVectors:
    """Approximate search: an HNSW graph, built in the background.

    Vectors live in rows of an append-only flat array; `_labels[row]` is a
    row's label and `_alive[row]` whether it's still current. A removal
    only marks its row dead (an HNSW graph can't drop nodes), and searches
    skip dead rows; once they pass MAX_DEAD_FRACTION, live rows are copied
    into a fresh array and the graph rebuilt.

    Until the graph exists, every search is exact, over the flat array. The
    graph is built from a copy of the rows there are when the build starts,
    off the caller's lock; when it's done, rows added meanwhile are added to
    it, and the graph's own storage (the same rows, in the same order)
    replaces the flat array, so the vectors are held once. A build that
    finds the array replaced meanwhile (by compaction) is thrown away.

    With `precision` "float16" or "int8", the graph holds its vectors
    compressed (int8's ranges learnt from the vectors it's built from).
    Until it's built they're held as float32, so compression starts with
    the graph.
    """

    mode = APPROXIMATE

    def __init__(
        self,
        dim: int,
        m: int = DEFAULT_HNSW_M,
        ef_construction: int = DEFAULT_EF_CONSTRUCTION,
        ef_search: int = DEFAULT_EF_SEARCH,
        lock=None,
        builder=None,
        build_threads: int = 1,
        build: bool = True,
        precision: str = FLOAT32,
    ):
        """`builder` (an Executor) runs graph builds in the background, taking
        `lock` to install the result; None builds inline, under the
        caller's lock (for tests). `build=False` never builds a graph: every
        search is exact (for short-lived processes such as the CLI)."""
        if builder is not None and lock is None:
            raise ValueError("a background graph builder needs the caller's lock")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {list(PRECISIONS)}")
        self.kind = precision
        self.dim = dim
        self.m, self.ef_construction, self.ef_search = m, ef_construction, ef_search
        self._lock = lock or threading.Lock()
        self._builder = builder
        self._build_threads = build_threads
        # The rows: float32, or once there's a graph, its storage (compressed, if so chosen).
        self._flat = faiss.IndexFlatL2(dim)
        self._graph = None
        self._labels = np.empty(0, dtype=np.int64)
        self._alive = np.empty(0, dtype=bool)
        self._rows = 0
        self._row_of: dict[int, int] = {}
        self._dead = 0
        self._generation = 0  # bumped whenever the rows are compacted
        self._building = False
        self._closed = not build  # a closed index never builds or installs a graph
        self.graph_builds = 0
        # Called (holding the lock) when the graph should be saved: once
        # built, and after enough growth (RESAVE_FRACTION). Set by the store.
        self.saver = None
        self._saved_rows = 0

    # Graph links (~2M int32 at level 0, more on upper levels) plus row bookkeeping.
    @property
    def extra_bytes_per_vector(self) -> int:
        return int(self.m * 2 * 4 * 1.2) + 16 + 100

    @property
    def lossless(self) -> bool:
        """Whether `get` returns exactly the vectors added."""
        return self.kind == FLOAT32

    @property
    def bytes_per_vector(self) -> int:
        return bytes_per_vector(self.dim, self.kind)

    @property
    def ntotal(self) -> int:
        return len(self._row_of)

    @property
    def has_graph(self) -> bool:
        return self._graph is not None

    def _floats(self, which=None) -> np.ndarray:
        """Rows `which` (default: all), as a new float32 array (decompressed)."""
        if self._rows == 0:
            return np.empty((0, self.dim), dtype=np.float32)
        return _decode(self._flat, self._rows, which)

    def _ranges(self):
        """int8's learnt ranges (FAISS's trained vector), if the rows are int8 already."""
        if self.kind == INT8 and not isinstance(self._flat, faiss.IndexFlatL2):
            return faiss.vector_to_array(self._flat.sq.trained).copy()
        return None

    def add(self, vectors: np.ndarray, labels: np.ndarray) -> None:
        n = len(labels)
        if n == 0:
            return
        start, end = self._rows, self._rows + n
        if end > len(self._labels):
            cap = max(end, 2 * len(self._labels), 1024)
            self._labels = np.resize(self._labels, cap)
            self._alive = np.concatenate([self._alive, np.zeros(cap - len(self._alive), dtype=bool)])
        if self._graph is not None:
            # Appends to its storage, which is self._flat, and links the new
            # nodes: ~0.1 ms a vector at 100k, so a big write gets the build
            # threads (FAISS inserts a batch in parallel).
            self._with_threads(self._build_threads if n >= PARALLEL_ADD else 1, self._graph.add, vectors)
        else:
            self._flat.add(vectors)
        self._labels[start:end] = labels
        self._alive[start:end] = True
        self._rows = end
        for row, label in enumerate(labels.tolist(), start):
            old = self._row_of.get(label)
            if old is not None:  # re-added without a remove: the new row wins
                self._alive[old] = False
                self._dead += 1
            self._row_of[label] = row
        if self._graph is not None and self._rows - self._saved_rows > max(
            MIN_GRAPH_VECTORS, RESAVE_FRACTION * self._saved_rows
        ):
            self._request_save()
        self._maybe_build()

    def get(self, labels: np.ndarray) -> np.ndarray:
        """The stored vectors of `labels` (all present), as a new (n, dim) array."""
        rows = np.fromiter(map(self._row_of.__getitem__, labels.tolist()), np.int64, len(labels))
        return self._floats(rows)

    def remove(self, labels: np.ndarray) -> None:
        for label in labels.tolist():
            row = self._row_of.pop(label, None)
            if row is not None:
                self._alive[row] = False
                self._dead += 1
        if self._dead > max(MIN_GRAPH_VECTORS, MAX_DEAD_FRACTION * self._rows):
            self._compact()

    def _compact(self) -> None:
        """Copy the live rows into a fresh array; the graph is rebuilt."""
        rows = np.flatnonzero(self._alive[: self._rows])
        vectors = self._floats(rows)
        labels = self._labels[rows].copy()
        if isinstance(self._flat, faiss.IndexFlatL2):
            self._flat = faiss.IndexFlatL2(self.dim)
        else:  # stay compressed, with the same ranges: decoding and encoding again gives the same codes
            flat = faiss.clone_index(self._flat)
            flat.reset()
            self._flat = flat
        self._flat.add(vectors)
        self._graph = None
        self._labels = labels
        self._alive = np.ones(len(labels), dtype=bool)
        self._rows = len(labels)
        self._row_of = dict(zip(labels.tolist(), range(len(labels))))
        self._dead = 0
        self._generation += 1
        self._maybe_build()

    def _maybe_build(self) -> None:
        if self._graph is not None or self._building or self._closed or self.ntotal < MIN_GRAPH_VECTORS:
            return
        self._building = True
        generation, rows = self._generation, self._rows
        vectors = self._floats()  # a copy: the build runs without the lock
        ranges = self._ranges()
        if self._builder is None:
            self._install(generation, rows, self._build_graph(vectors, ranges))
            return
        try:
            self._builder.submit(self._build_in_background, generation, rows, vectors, ranges)
        except RuntimeError:  # the pool is shut down (interpreter exiting): stay exact
            self._building = False

    def _new_graph(self, vectors: np.ndarray, ranges=None):
        """An empty graph holding vectors as `kind`. int8 takes `ranges` (see
        `_ranges`), or learns them from `vectors`."""
        if self.kind == FLOAT32:
            return faiss.IndexHNSWFlat(self.dim, self.m)
        qt = faiss.ScalarQuantizer.QT_fp16 if self.kind == FLOAT16 else faiss.ScalarQuantizer.QT_8bit
        graph = faiss.IndexHNSWSQ(self.dim, qt, self.m)
        storage = faiss.downcast_index(graph.storage)
        if self.kind == INT8:
            storage.sq.rangestat = faiss.ScalarQuantizer.RS_minmax
            storage.sq.rangestat_arg = INT8_RANGE_MARGIN
            if ranges is not None:
                faiss.copy_array_to_vector(ranges, storage.sq.trained)
                storage.is_trained = graph.is_trained = True
                return graph
        graph.train(vectors)
        return graph

    def _build_graph(self, vectors: np.ndarray, ranges=None):
        started = time.perf_counter()
        try:
            graph = self._new_graph(vectors, ranges)
            graph.hnsw.efConstruction = self.ef_construction
            graph.hnsw.efSearch = self.ef_search
            self._with_threads(self._build_threads, graph.add, vectors)
        except Exception:
            metrics.graph_builds.labels("failed").inc()
            raise
        seconds = time.perf_counter() - started
        metrics.graph_builds.labels("built").inc()
        metrics.graph_build_duration.observe(seconds)
        logger.info("HNSW graph built", extra={"vectors": len(vectors), "seconds": round(seconds, 3)})
        return graph

    @staticmethod
    def _with_threads(threads: int, fn, *args):
        # OpenMP's thread count is per calling thread: this doesn't change
        # the single-threaded searches the server runs on other threads.
        if threads <= 1:
            return fn(*args)
        faiss.omp_set_num_threads(threads)
        try:
            return fn(*args)
        finally:
            faiss.omp_set_num_threads(1)

    def _build_in_background(self, generation: int, rows: int, vectors: np.ndarray, ranges=None) -> None:
        try:
            graph = self._build_graph(vectors, ranges)
        except Exception:
            # Nobody reads the future: log it, and let the next write retry.
            logger.warning("building an HNSW graph failed; searches stay exact until a later write retries it",
                           exc_info=True)
            with self._lock:
                self._building = False
            return
        with self._lock:
            self._install(generation, rows, graph)

    def _install(self, generation: int, rows: int, graph) -> None:
        """Make `graph`, built from rows [0, rows), the graph (caller holds the lock)."""
        self._building = False
        if self._closed or generation != self._generation:
            self._maybe_build()  # compacted meanwhile: build again from the new rows
            return
        if self._rows > rows:
            graph.add(self._floats(np.arange(rows, self._rows)))
        self._graph = graph
        self._flat = faiss.downcast_index(graph.storage)
        self.graph_builds += 1
        self._request_save()

    def _request_save(self) -> None:
        self._saved_rows = self._rows
        if self.saver is not None and not self._closed:
            self.saver()

    def snapshot(self, incarnation: str) -> list:
        """The graph and its rows as buffers to write one after another (see
        encode_graph), or None if there's no graph. Caller holds the lock."""
        if self._graph is None:
            return None
        return encode_graph(self._graph, self._labels[: self._rows], self._alive[: self._rows], incarnation,
                            self.m, self.ef_construction)

    def load_graph(self, blob: bytes, incarnation: str, vectors: np.ndarray, labels: np.ndarray) -> dict | None:
        """Start from a saved graph instead of building one: on an empty
        index, instead of `add(vectors, labels)`.

        A saved node is reused for a label only if it was live when saved
        and holds exactly the label's current vector, bit for bit; every
        other current vector (new, or changed since) is linked in, and the
        nodes nobody reuses are dead. So a saved graph can't make a search
        see a vector that isn't current, however old it is. Returns
        {"reused", "linked", "dead"}, or None (nothing changed) if the blob
        doesn't fit this index or too much has changed since (see
        REUSE_MAX_NEW_FRACTION): then call `add` as usual.
        """
        if self._rows or self._closed:
            return None
        graph, saved_labels, saved_alive = decode_graph(blob, self.dim, self.m, self.ef_construction, incarnation,
                                                        self.kind)
        storage_index = faiss.downcast_index(graph.storage)
        if self.kind == FLOAT32:
            storage = faiss.rev_swig_ptr(storage_index.get_xb(), graph.ntotal * self.dim)
            storage = storage.reshape(graph.ntotal, self.dim)

            def held(vecs):
                return vecs
        else:  # compare codes: a node is reused if it holds what the vector compresses to
            storage = _codes(storage_index, graph.ntotal)

            def held(vecs):
                return storage_index.sa_encode(np.ascontiguousarray(vecs))
        live_rows = np.flatnonzero(saved_alive)
        node_of = dict(zip(saved_labels[live_rows].tolist(), live_rows.tolist()))
        nodes = np.fromiter(map(node_of.get, labels.tolist(), itertools.repeat(-1)), np.int64, len(labels))
        same = nodes >= 0
        idx = np.flatnonzero(same)
        for lo in range(0, len(idx), 65536):  # compare in slices: no full-size copy
            part = idx[lo: lo + 65536]
            same[part] = (storage[nodes[part]] == held(vectors[part])).all(axis=1)
        new = np.flatnonzero(~same)
        if len(new) > REUSE_MAX_NEW_FRACTION * len(labels):
            return None
        rows = graph.ntotal
        self._labels = saved_labels.copy()
        self._alive = np.zeros(rows, dtype=bool)
        reused = nodes[same]
        self._alive[reused] = True
        self._row_of = dict(zip(labels[same].tolist(), reused.tolist()))
        self._graph = graph
        self._flat = faiss.downcast_index(graph.storage)
        self._graph.hnsw.efSearch = self.ef_search
        self._rows = rows
        self._dead = rows - len(reused)
        self._saved_rows = rows
        if len(new):
            self.add(np.ascontiguousarray(vectors[new]), labels[new])  # links them; may ask for a save
        if self._dead > max(MIN_GRAPH_VECTORS, MAX_DEAD_FRACTION * self._rows):
            self._compact()  # mostly dead: start over from the live rows
        return {"reused": len(reused), "linked": len(new), "dead": self._dead}

    def search(self, q: np.ndarray, k: int, allowed=None, exact: bool = False):
        """(squared L2 distances, labels), closest first, of up to k vectors
        (among the `allowed` labels, a collection, if given). Approximate
        once the graph is built, unless `exact`; a selective filter is
        always searched exactly."""
        if allowed is not None:
            # Label -> row in C (map over dict.get), not a Python loop: this
            # is most of the cost of a broad filter.
            rows = np.fromiter(map(self._row_of.get, allowed, itertools.repeat(-1)), np.int64, len(allowed))
            rows = rows[rows >= 0]
            candidates = len(rows)
        else:
            rows, candidates = None, self.ntotal
        k = min(k, candidates)
        if k <= 0:
            return [], []
        selective = rows is not None and candidates <= max(EXACT_FILTER_ROWS, EXACT_FILTER_FRACTION * self.ntotal)
        if self._graph is None or exact or selective:
            return self._exact(q, k, rows)
        mask = None
        if rows is not None:
            mask = np.zeros(self._rows, dtype=bool)
            mask[rows] = True
        elif self._dead:
            mask = self._alive[: self._rows]
        params = faiss.SearchParametersHNSW(efSearch=max(self.ef_search, k))
        if mask is not None:
            bits = np.packbits(mask, bitorder="little")  # must outlive the search
            params.sel = sel = faiss.IDSelectorBitmap(self._rows, faiss.swig_ptr(bits))  # noqa: F841
        distances, found = self._graph.search(q, k, params=params)
        return self._labelled(distances[0], found[0])

    def _exact(self, q: np.ndarray, k: int, rows: np.ndarray | None):
        if rows is not None and len(rows) <= EXACT_FILTER_ROWS:
            # Few rows: copy just those and compare against them.
            distances, found = faiss.knn(q, self._floats(rows), k)
            found = found[0]
            keep = found != -1
            return self._labelled(distances[0][keep], rows[found[keep]])
        if rows is None and not self._dead:
            distances, found = self._flat.search(q, k)
        else:
            if rows is None:
                mask = self._alive[: self._rows]
            else:
                mask = np.zeros(self._rows, dtype=bool)
                mask[rows] = True
            bits = np.packbits(mask, bitorder="little")
            sel = faiss.IDSelectorBitmap(self._rows, faiss.swig_ptr(bits))
            distances, found = self._flat.search(q, k, params=faiss.SearchParameters(sel=sel))
        return self._labelled(distances[0], found[0])

    def _labelled(self, distances: np.ndarray, rows: np.ndarray):
        keep = rows != -1
        return distances[keep].tolist(), self._labels[rows[keep]].tolist()

    def close(self) -> None:
        """Stop installing graphs into this (evicted or replaced) index."""
        self._closed = True
