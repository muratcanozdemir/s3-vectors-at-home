import contextlib
import gc
import hashlib
import heapq
import json
import logging
import math
import os
import random
import re
import struct
import sys
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import faiss
import numpy as np
from minio.error import S3Error

from minio import Minio
from vectorstore import metrics
from vectorstore.embedding import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_MODEL,
    MODELS,
    ModelUnavailableError,
    available_models,
    default_model_from_env,
    load_embedder,
    model_spec,
)
from vectorstore.filters import FilterIndex, validate_filter, validate_metadata
from vectorstore.fulltext import (
    HYBRID_CANDIDATES,
    TextIndex,
    analyze,
    fuse,
    metadata_text,
    top,
)
from vectorstore.remote_embedding import RemoteModelSpec
from vectorstore.rerank import (
    DEFAULT_RERANKER,
    OnnxReranker,
    rerank_candidates_from_env,
    reranker_spec,
)
from vectorstore.vectors import (
    APPROXIMATE,
    FLOAT32,
    FlatVectors,
    HnswVectors,
    build_threads_from_env,
    search_config,
)

logger = logging.getLogger(__name__)

BUCKET = "vectors"
DEFAULT_INDEX = "default"
MAX_DOC_ID_LENGTH = 512
MAX_TOP_K = 1000
MAX_PAGE_SIZE = 1000
MAX_BATCH_QUERIES = 100
# How the text API matches a query: by embedding, by words (BM25), or both.
SEARCH_MODES = ("vector", "keyword", "hybrid")
# A document's expiry (unix seconds), kept with its metadata under a key no
# caller can use ("$" keys are refused), and hidden from callers.
EXPIRES_KEY = "$expires_at"
MAX_FACET_FIELDS = 20
MAX_FACET_VALUES = 1000
# Grouping (`group_by`): at most this many matches per value, found among at
# most GROUP_SCAN_LIMIT of the best matches.
MAX_GROUP_SIZE = 100
GROUP_SCAN_LIMIT = 10_000
# Diversifying (MMR, `diversify`): `true` weighs diversity this much (0..1),
# picking among at least DIVERSIFY_CANDIDATES of the best matches (3 x the
# results wanted, if more, up to DIVERSIFY_MAX_CANDIDATES).
DEFAULT_DIVERSITY = 0.5
DIVERSIFY_CANDIDATES = 100
DIVERSIFY_MAX_CANDIDATES = 2 * MAX_TOP_K
# Index names: 1-63 of [a-z0-9-], not starting or ending with "-".
_INDEX_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

# -- storage layout (v4) ------------------------------------------------------
# An index is a small JSON *manifest* plus immutable *segments*:
#
#   indexes/<name>.manifest.json                 the one object written with CAS
#   segments/<name>/<incarnation>/<uuid>.seg     never modified once written
#
# A segment holds records: an upsert (doc_id, text, metadata, vector) or a
# tombstone (doc_id). A write uploads one segment with its records, then
# appends it to the manifest with a conditional PUT, so its cost depends on
# the size of the write, not of the index. Every record has a sequence
# number (a segment written by a writer takes the one the manifest assigns
# it; merged segments store each record's own), and a document's current
# version is its record with the highest seq. That makes merging segments
# (compaction) invisible to readers, and lets a process that already has
# the index in memory catch up by reading only records newer than what it
# has seen.
#
# The manifest:
#   {"format": 4, "incarnation": "<hex>", "dim": 384, "next_seq": 12,
#    "segments": [{"key", "first_seq", "last_seq", "bytes", "full"}, ...],
#    "writers": {"<writer id>": [<last write counter>, <unix time>], ...}}
# "full" marks a merge of the whole index, which drops tombstones. Each
# incarnation (one create/delete lifetime of a name) has its own segment
# prefix, so deleting an index can never sweep away the segments of a newer
# index of the same name. "writers" lets a writer whose append succeeded
# but was reported as a conflict see that it already landed (see `_commit`).
FORMAT = 4
INDEX_PREFIX = "indexes/"
MANIFEST_SUFFIX = ".manifest.json"
SEGMENT_PREFIX = "segments/"
ALIASES_KEY = "aliases.json"  # the text API's aliases: {"aliases": {alias: index}}
# How long a worker trusts the aliases it has read, before checking again:
# an alias moved by another worker is seen by every worker within this.
ALIAS_TTL_S = 1.0
# Reindexing: documents embedded and written per batch, and how many passes
# it makes to catch up with writes to the source made during the copy.
REINDEX_BATCH = 256
REINDEX_ROUNDS = 5
GRAPH_PREFIX = "graphs/"  # saved HNSW graphs: graphs/{index}/{incarnation}.hnsw
SEGMENT_MAGIC = b"S3VAH-SEG\x01"

# Compaction: after a write, segments are merged size-tiered, like a binary
# counter, so there are O(log n) of them and each record is rewritten
# O(log n) times over its life. Merges run in the background and swap the
# merged segment in with the same conditional PUT as any write. A merge
# result is capped so it stays a single PUT; `compact()` (full compaction)
# splits its output into parts of at most this size instead.
MAX_SEGMENT_BYTES = 1024**3
# A merge waits until it can take at least this many segments. Every merge
# is a manifest write, which makes concurrent writers retry, so batching
# them keeps contention down (~4x fewer than merging pairwise) without
# changing the O(log n) bounds.
MIN_MERGE = 4
# Merge sooner than the size rule would when there are more segments than this.
MAX_SEGMENTS = 64
# Safety margins for deleting segments nothing references (orphans: left by
# a crash between uploading a segment and appending it, or by a failed
# write). A writer re-uploads its segment if it has waited longer than
# SEGMENT_MAX_PENDING_S to append it, and gives up after INDEX_WRITE_TIMEOUT_S,
# so an unreferenced segment older than ORPHAN_GRACE_S can't be one that is
# about to be appended. Assumes clocks within ~45 minutes of each other.
SEGMENT_MAX_PENDING_S = 600
ORPHAN_GRACE_S = 3600
# How long a writer's entry stays in the manifest. Must exceed INDEX_WRITE_TIMEOUT_S.
WRITER_TTL_S = 3600
COMPACTION_ATTEMPTS = 5

# Older layouts, only ever read, to migrate the first time an index is used:
#   v3: one object per index, "indexes/<name>.v3.bin" (FAISS + all docs);
#   v2: root "index.v2.bin" (FAISS + {id: doc_id}) plus per-doc objects;
#   v1: root "faiss.index" + "index.ids.json" plus per-doc objects.
# v1/v2 only ever held the default index. Per-doc objects are "<doc_id>.npy"
# (vector) and "<doc_id>.meta.json" ({"doc_id", "text"}). Old objects are
# left in place after migration (nothing reads them again; delete them once
# you no longer need to roll back) -- except that deleting an index also
# deletes its v3 object, so it can't be migrated back to life.
LEGACY_V3_SUFFIX = ".v3.bin"
LEGACY_V3_MAGIC = b"S3VAH-IDX\x03"
LEGACY_V2_INDEX_OBJ = "index.v2.bin"
LEGACY_V2_MAGIC = b"S3VAH-IDX\x01"

# Reads of several segments (or of legacy per-doc objects) run in parallel.
# Kept below minio-py's urllib3 pool size (10) so workers don't queue for
# connections.
DEFAULT_IO_WORKERS = 8
# Compare-and-swap retries for manifest writes that lose a race to another
# writer. Each retry reloads the manifest; backoff is exponential with full
# jitter, capped, so contending writers spread out instead of colliding in
# lockstep. A writer keeps retrying for up to INDEX_WRITE_TIMEOUT_S: a time
# budget rather than a count, because how many attempts a write needs grows
# with the number of writers (32 processes writing flat out against local
# MinIO needed up to 36), while what a caller can wait for doesn't.
# INDEX_WRITE_ATTEMPTS is only a backstop.
INDEX_WRITE_TIMEOUT_S = 30.0
INDEX_WRITE_ATTEMPTS = 1000
INDEX_WRITE_BACKOFF_BASE_S = 0.005
INDEX_WRITE_BACKOFF_CAP_S = 0.25
# Conditional writes go out as a single PUT (conditions on multipart
# uploads are a different, less widely supported mechanism), and S3 caps a
# single PUT at 5 GiB.
MAX_SINGLE_PUT_BYTES = 5 * 1024**3
# Throwaway objects for the startup conditional-write probe.
PROBE_PREFIX = "_probe/"
# S3 error codes meaning "a conditional write lost to a concurrent change".
_CONFLICT_CODES = {"PreconditionFailed", "ConditionalRequestConflict"}


class ObjectNotFoundError(Exception):
    """Raised when a requested object does not exist in the backing store."""


class IndexNotFoundError(LookupError):
    """The named index doesn't exist (create it first)."""


class NameTakenError(Exception):
    """An index or alias name that's taken, or an index still named by aliases."""


class IndexAlreadyExistsError(Exception):
    """An index with that name already exists."""


class ConditionalWritesUnsupportedError(RuntimeError):
    """The object store doesn't enforce If-Match / If-None-Match on PUT.

    Without that, concurrent writers in different processes would silently
    overwrite each other's index updates, so the store refuses to run.
    """


class IndexWriteConflictError(RuntimeError):
    """An index update kept losing to concurrent writers and gave up.

    Nothing was applied: the index is exactly as other writers left it. The
    operation can be retried.
    """


class IndexCorruptError(RuntimeError):
    """Stored index data is missing or unreadable (a referenced segment is
    gone, or an object doesn't parse). Not the caller's fault: the API
    reports it as a server error."""


class _WriteConflict(Exception):
    """Internal: one conditional PUT lost a race."""


class _SavedGraph:
    """A saved HNSW graph's bytes, to start an index's graph from on load."""

    def __init__(self, blob: bytes, incarnation: str, report):
        self.blob, self.incarnation, self._report = blob, incarnation, report

    def load_into(self, vectors: HnswVectors, searchable: np.ndarray, labels: np.ndarray) -> bool:
        started = time.perf_counter()
        try:
            got = vectors.load_graph(self.blob, self.incarnation, searchable, labels)
        except ValueError as e:
            self._report("damaged", error=str(e))
            return False
        finally:
            self.blob = None  # let it go: the graph holds what it needs
        if got is None:
            self._report("stale")
            return False
        self._report("used", **got, seconds=round(time.perf_counter() - started, 3))
        return True


class _PartsReader:
    """A read()-able stream over buffers, for put_object, without joining them."""

    def __init__(self, parts):
        self._parts = [memoryview(p).cast("B") for p in parts]
        self.length = sum(len(p) for p in self._parts)
        self._i = self._at = 0

    def read(self, size: int = -1) -> bytes:
        out = []
        want = self.length if size is None or size < 0 else size
        while want > 0 and self._i < len(self._parts):
            part = self._parts[self._i]
            chunk = part[self._at: self._at + want]
            out.append(chunk)
            want -= len(chunk)
            self._at += len(chunk)
            if self._at >= len(part):
                self._i, self._at = self._i + 1, 0
        return b"".join(out)


class _DocumentChanged(Exception):
    """Internal: a document a write was based on changed before it committed."""


class _SegmentMissing(Exception):
    """Internal: a segment listed in a manifest is gone (merged away meanwhile?)."""


def object_key_id(doc_id: str) -> int:
    """Deterministic 63-bit id for a doc_id, used as its FAISS vector id.

    A hash rather than insertion order keeps the vector tied to its doc_id
    through removals and updates. Two doc_ids hashing to the same id is
    astronomically unlikely, but it is detected (see `add_documents`)
    rather than allowed to silently overwrite a document.
    """
    digest = hashlib.sha1(doc_id.encode("utf-8")).digest()[:8]
    return int.from_bytes(digest, "big", signed=False) & 0x7FFFFFFFFFFFFFFF


def require_unicode(value: str, what: str) -> None:
    """Reject strings that aren't valid Unicode (lone surrogates such as
    "\\ud800", which JSON can carry): they can't be encoded as UTF-8, so the
    tokenizer or the hash of a key would fail on them later, as a 500."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{what} must be valid Unicode (it contains a lone surrogate)") from None


def unit_rows(vectors: np.ndarray) -> np.ndarray:
    """Rows scaled to unit length, as float32. Norms are taken in float64:
    in float32, squaring 1e20 overflows to infinity and squaring 1e-20
    underflows to zero, which would wreck (or falsely reject as all-zero)
    perfectly good vectors."""
    v64 = np.asarray(vectors, dtype=np.float64)
    return (v64 / np.linalg.norm(v64, axis=-1, keepdims=True)).astype(np.float32)


def row_norms(vectors: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(vectors, dtype=np.float64), axis=-1)


def validate_doc_id(doc_id: str) -> None:
    if not isinstance(doc_id, str) or not doc_id:
        raise ValueError("doc_id must be a non-empty string")
    require_unicode(doc_id, "doc_id")
    # Not an object key any more, but it is a URL path segment in the API.
    if "/" in doc_id:
        raise ValueError("doc_id must not contain '/'")
    if len(doc_id) > MAX_DOC_ID_LENGTH:
        raise ValueError(f"doc_id must be at most {MAX_DOC_ID_LENGTH} characters")


def validate_index_name(name: str) -> None:
    if not isinstance(name, str) or not _INDEX_NAME_RE.match(name):
        raise ValueError(
            "index name must be 1-63 characters of lowercase letters, digits and '-', "
            "not starting or ending with '-'"
        )


def manifest_key(name: str) -> str:
    return f"{INDEX_PREFIX}{name}{MANIFEST_SUFFIX}"


def legacy_v3_key(name: str) -> str:
    return f"{INDEX_PREFIX}{name}{LEGACY_V3_SUFFIX}"


def _segment_dir(name: str, incarnation: str | None = None) -> str:
    return f"{SEGMENT_PREFIX}{name}/" + (f"{incarnation}/" if incarnation else "")


# -- segments -----------------------------------------------------------------
# A record is (seq, doc_id, text, metadata, vector, spans); text is None for
# a tombstone (then metadata, vector and spans are None too). seq is None in
# a segment a writer uploads: it is the seq the manifest gives that segment.
# `vector` is a (block, row) reference into a 2-D float32 array, so a
# segment's vectors stay one block and are gathered with one fancy-index per
# block, not stacked row by row (which made loading a 50k-doc index 2x
# slower). `spans` is None for a document with one vector; a long text split
# into chunks has one vector per chunk, rows row..row+len(spans)-1, and
# spans [[start, end], ...] gives the characters of the text each covers.
#
# Blob: SEGMENT_MAGIC | u64 big-endian length of header JSON |
#   header JSON {"dim", "records": [[seq, doc_id, text, metadata(, spans)], ...]} |
#   float32 little-endian vectors of the upsert records, in record order.
# A record without a fifth element has one vector, so segments written
# before chunking existed read unchanged.


def _vector_count(rec: tuple) -> int:
    return len(rec[5]) if rec[5] else 1


def _encode_segment(dim: int, records: list[tuple]) -> bytes:
    header = json.dumps(
        {"dim": dim, "records": [[seq, d, t, m, sp] if sp else [seq, d, t, m] for seq, d, t, m, _, sp in records]},
        separators=(",", ":"),
    ).encode()
    upserts = [r for r in records if r[2] is not None]
    body = (
        _gather([r[4] for r in upserts], dim, [_vector_count(r) for r in upserts]).astype("<f4", copy=False).tobytes()
        if upserts
        else b""
    )
    return b"".join((SEGMENT_MAGIC, struct.pack(">Q", len(header)), header, body))


def _corrupt_on_error(what: str):
    """Decorate a decoder of stored data: any failure to parse it (bad magic,
    truncation, bad JSON, wrong sizes) becomes IndexCorruptError naming the
    object. It is the store's data that is broken, not the caller's
    request, so it must not surface as a ValueError (which the API reports
    as 400 Bad Request)."""

    def wrap(fn):
        def decode(blob, key, *args):
            try:
                return fn(blob, key, *args)
            except IndexCorruptError:
                raise
            except (ValueError, TypeError, KeyError, IndexError, struct.error) as e:
                raise IndexCorruptError(f"{what} {key!r} is unreadable: {e}") from e

        decode.__name__ = fn.__name__
        decode.__doc__ = fn.__doc__
        return decode

    return wrap


@_corrupt_on_error("segment")
def _decode_segment(blob: bytes, key: str, dim: int, default_seq: int) -> list[tuple]:
    if not blob.startswith(SEGMENT_MAGIC):
        raise ValueError(f"{key} is not a recognised segment")
    pos = len(SEGMENT_MAGIC)
    (header_len,) = struct.unpack_from(">Q", blob, pos)
    pos += 8
    header = json.loads(blob[pos: pos + header_len])
    if header["dim"] != dim:
        raise ValueError(f"{key} has dimension {header['dim']}, the index {dim}")
    n_vectors = sum((len(r[4]) if len(r) > 4 else 1) for r in header["records"] if r[2] is not None)
    vectors = np.frombuffer(blob, dtype="<f4", offset=pos + header_len)
    if vectors.size != n_vectors * dim:
        raise ValueError(f"{key} is corrupt: {vectors.size} floats for {n_vectors} vectors of {dim}")
    block = vectors.reshape(n_vectors, dim).astype(np.float32, copy=False)
    out, i = [], 0
    for seq, doc_id, text, metadata, *rest in header["records"]:
        seq = seq if seq is not None else default_seq
        if text is None:
            out.append((seq, doc_id, None, None, None, None))
        else:
            spans = rest[0] if rest else None
            out.append((seq, doc_id, text, metadata, (block, i), spans))
            i += len(spans) if spans else 1
    return out


def _gather(refs: list[tuple[np.ndarray, int]], dim: int, counts: list[int] | None = None) -> np.ndarray:
    """Stack (block, row) vector references into one (len(refs), dim) array.

    With `counts`, reference i stands for counts[i] consecutive rows from
    `row` on (a chunked document's vectors), and the result has sum(counts) rows.
    """
    blocks: dict[int, tuple[int, np.ndarray]] = {}
    which = np.fromiter((blocks.setdefault(id(b), (len(blocks), b))[0] for b, _ in refs), np.int64, len(refs))
    rows = np.fromiter((r for _, r in refs), np.int64, len(refs))
    if counts is not None and any(c != 1 for c in counts):
        c = np.asarray(counts, dtype=np.int64)
        firsts = np.cumsum(c) - c  # where each reference's rows start in the output
        rows = np.repeat(rows - firsts, c) + np.arange(int(c.sum()))
        which = np.repeat(which, c)
    if len(blocks) == 1:
        (_, block), = blocks.values()
        if len(rows) == len(block) and np.array_equal(rows, np.arange(len(block))):
            return np.ascontiguousarray(block, dtype=np.float32)  # the whole block, in order
        return np.ascontiguousarray(block[rows], dtype=np.float32)
    out = np.empty((len(rows), dim), dtype=np.float32)
    for i, block in blocks.values():
        mask = which == i
        out[mask] = block[rows[mask]]
    return out


def _latest(records) -> dict[str, tuple]:
    """doc_id -> its record with the highest seq."""
    latest: dict[str, tuple] = {}
    for rec in records:
        cur = latest.get(rec[1])
        if cur is None or rec[0] > cur[0]:
            latest[rec[1]] = rec
    return latest


def _plan_merge(segments: list[dict]) -> tuple[int, int] | None:
    """Which run of segments [i, j) to merge after a write, if any.

    Size-tiered, like carrying in a binary counter: the run is the newest
    segments, extended while the one before them is no bigger than their
    total, and is merged once it has MIN_MERGE segments. With equal-sized
    writes that keeps O(log n + MIN_MERGE) segments. Runs are capped at
    MAX_SEGMENT_BYTES; past MAX_SEGMENTS segments, more are merged.
    """
    n = len(segments)
    if n < 2:
        return None
    sizes = [s["bytes"] for s in segments]
    i, total = n - 1, sizes[-1]
    while i > 0 and sizes[i - 1] <= total:
        i -= 1
        total += sizes[i]
    forced = n > MAX_SEGMENTS
    if forced:
        i = min(i, MAX_SEGMENTS // 2 - 1)
    while n - i >= 2 and sum(sizes[i:]) > MAX_SEGMENT_BYTES:
        i += 1
    return (i, n) if n - i >= (2 if forced else MIN_MERGE) else None


def chunk_label(doc_id: str, chunk: int) -> int:
    """FAISS id of a document's vector for chunk `chunk`. Chunk 0's is the
    document's own id, so unchunked documents need no extra bookkeeping."""
    return object_key_id(doc_id) if chunk == 0 else object_key_id(f"{doc_id}\x00{chunk}")


class _IndexState:
    """One index in memory: its vectors plus every document's fields.

    `docs` maps a document's id (`object_key_id`) -> {"doc_id", "text",
    "metadata"}, plus "spans" and "labels" for a document split into
    chunks. `by_id` is the reverse lookup, derived from `docs`. `vectors`
    (see vectorstore.vectors) holds one vector per chunk: chunk 0 under the
    document's id, chunk i under `chunk_label(doc_id, i)`; `owner` maps each
    of the latter to (document id, i). `filters` indexes the metadata
    fields filters have used, built on the first filtered search. `texts`
    maps a field to its full-text (BM25) index, built on the first search
    of it: None is the document text, any other name a metadata key.
    """

    __slots__ = ("_filter_entries", "_text_entries", "_vector_bytes", "by_id", "dim", "docs", "expiring", "filters",
                 "metric", "model", "nbytes", "owner", "raw", "texts", "vectors")

    def __init__(self, dim: int, metric: str = "cosine", raw: bool = False, vectors=None):
        # Vectors are compared by squared L2 distance. For "cosine" they are
        # unit length (text embeddings already are; raw vectors are
        # normalised on the way in), so cosine distance is d/2. With `raw`,
        # each doc also keeps the vector it was given, returned as-is.
        self.dim = dim
        self.metric = metric
        self.raw = raw
        self.vectors = vectors or FlatVectors(dim)
        self.docs: dict[int, dict] = {}
        self.by_id: dict[str, int] = {}
        self.owner: dict[int, tuple[int, int]] = {}
        self.filters: FilterIndex | None = None
        self.texts: dict[str | None, TextIndex] = {}
        self.expiring: list[tuple[float, int]] = []  # a heap of (expires_at, document id); stale entries skipped
        self.model: str | None = None  # a text index's embedding model
        # Estimated memory held, kept up to date by `apply` (see `_batch_bytes`).
        self.nbytes = 0
        self._filter_entries = 0  # filter index entries counted in nbytes
        self._text_entries = 0  # full-text index entries counted in nbytes
        self._vector_bytes = (
            int(1.1 * self.vectors.bytes_per_vector) + 56 + (4 * dim + 112 if raw else 0)
            + self.vectors.extra_bytes_per_vector
        )

    def _count_filter_bytes(self):
        # ~100 bytes a (document, value) entry: a set slot plus its share of the value's dict entry.
        entries = self.filters.entries if self.filters is not None else 0
        self.nbytes += 100 * (entries - self._filter_entries)
        self._filter_entries = entries
        # ~50 bytes a (term, document) posting or document length: measured
        # with tracemalloc, 100,000 documents of 60 words (198 MB).
        entries = sum(t.entries + t.documents for t in self.texts.values())
        self.nbytes += 50 * (entries - self._text_entries)
        self._text_entries = entries

    def apply(self, latest: dict[str, tuple], saved_graph: "_SavedGraph | None" = None):
        """Make each doc_id in `latest` ({doc_id: record}) match its record.
        `saved_graph`, on a first apply, is a graph to start from (see
        HnswVectors.load_graph) instead of building one."""
        if not latest:
            return
        keys = {doc_id: object_key_id(doc_id) for doc_id in latest}
        filters = self.filters
        if self.docs:
            gone = []
            for k in keys.values():
                doc = self.docs.pop(k, None)
                if doc is None:
                    continue
                del self.by_id[doc["doc_id"]]
                if filters is not None:
                    filters.remove(k, doc["metadata"])
                for field, text_index in self.texts.items():
                    text_index.remove(k, _field_text(doc["text"], doc["metadata"], field))
                self.nbytes -= _batch_bytes(
                    self._vector_bytes,
                    [(None, doc["doc_id"], doc["text"], doc["metadata"], None, doc.get("spans"))],
                    1 + len(doc.get("labels", ())),
                )
                gone.append(k)
                for label in doc.get("labels", ()):
                    del self.owner[label]
                    gone.append(label)
            if gone:
                self.vectors.remove(np.array(gone, dtype="int64"))
        upserts = [rec for rec in latest.values() if rec[2] is not None]
        if not upserts:
            self._count_filter_bytes()
            return
        chunked = any(rec[5] for rec in upserts)
        counts = [len(rec[5]) if rec[5] else 1 for rec in upserts] if chunked else None
        vectors = _gather([rec[4] for rec in upserts], self.dim, counts)
        searchable = vectors
        if self.raw and self.metric == "cosine":
            searchable = unit_rows(vectors)
        docs, by_id, raw = self.docs, self.by_id, self.raw
        # Runs once per document on every load, so the common case (no
        # chunks) is one tight loop, and the size estimate is batch sums.
        labels, row = [], 0
        for rec in upserts:
            doc_id = rec[1]
            key = keys[doc_id]
            doc = {"doc_id": doc_id, "text": rec[2], "metadata": rec[3]}
            if raw:
                doc["vector"] = vectors[row].copy()
            labels.append(key)
            n = len(rec[5]) if chunked and rec[5] else 1
            if n > 1:
                doc["spans"] = rec[5]
                doc["labels"] = [chunk_label(doc_id, i) for i in range(1, n)]
                for i, label in enumerate(doc["labels"], 1):
                    self.owner[label] = (key, i)
                labels.extend(doc["labels"])
            docs[key] = doc
            by_id[doc_id] = key
            row += n
        if filters is not None:
            for rec in upserts:
                filters.add(keys[rec[1]], rec[3])
        for rec in upserts:
            if EXPIRES_KEY in rec[3]:
                heapq.heappush(self.expiring, (rec[3][EXPIRES_KEY], keys[rec[1]]))
        for field, text_index in self.texts.items():
            for rec in upserts:
                text_index.add(keys[rec[1]], _field_text(rec[2], rec[3], field))
        self.nbytes += _batch_bytes(self._vector_bytes, upserts, row)
        self._count_filter_bytes()
        searchable = np.ascontiguousarray(searchable, dtype=np.float32)
        label_array = np.array(labels, dtype="int64")
        if saved_graph is not None and isinstance(self.vectors, HnswVectors) and saved_graph.load_into(
            self.vectors, searchable, label_array
        ):
            return
        self.vectors.add(searchable, label_array)

    def expire(self, now: float) -> int:
        """Drop the documents whose expiry has passed, here in memory (as if
        deleted: every worker drops them at the same time, and compaction
        removes them for good). Returns how many. Cheap when none are due."""
        expiring, gone = self.expiring, {}
        while expiring and expiring[0][0] <= now:
            at, key = heapq.heappop(expiring)
            doc = self.docs.get(key)
            if doc is not None and doc["metadata"].get(EXPIRES_KEY) == at:  # not replaced since
                gone[doc["doc_id"]] = (None, doc["doc_id"], None, None, None, None)
        if gone:
            self.apply(gone)
            metrics.expired_documents.inc(len(gone))
        return len(gone)

    def like_vector(self, doc_id: str) -> np.ndarray:
        """The vector to search with for documents like `doc_id`: its
        stored vector, or the mean of its chunks' (unit length)."""
        key = self.by_id.get(doc_id)
        if key is None:
            raise ValueError(f"like: there's no document {doc_id!r} in this index")
        labels = np.array([key, *self.docs[key].get("labels", ())], dtype="int64")
        v = self.vectors.get(labels).mean(axis=0)
        norm = float(np.linalg.norm(v))
        return (v / norm if norm else v).astype(np.float32)

    def chunk_vectors(self, found: list[tuple[dict, int]]) -> np.ndarray:
        """The stored vectors of [(doc, chunk)], one row each."""
        labels = [self.by_id[doc["doc_id"]] if chunk == 0 else doc["labels"][chunk - 1] for doc, chunk in found]
        if not labels:
            return np.empty((0, self.dim), dtype=np.float32)
        return self.vectors.get(np.array(labels, dtype="int64"))

    def filter_index(self) -> FilterIndex:
        if self.filters is None:
            self.filters = FilterIndex(self.docs, metadata=lambda doc: doc["metadata"])
        return self.filters

    def matching(self, filter: dict) -> set[int]:
        """Ids of the documents whose metadata matches `filter`."""
        selected = self.filter_index().select(filter)
        self._count_filter_bytes()
        return selected

    def text_index(self, field: str | None) -> TextIndex:
        """The full-text index of `field` (None: the document text), built on first use."""
        index = self.texts.get(field)
        if index is None:
            index = TextIndex()
            for key, doc in self.docs.items():
                index.add(key, _field_text(doc["text"], doc["metadata"], field))
            self.texts[field] = index
            self._count_filter_bytes()
        return index

    def ranked(
        self,
        q: np.ndarray | None,
        texts: list[tuple[str | None, str]],
        top_k: int,
        filter: dict | None,
        exact: bool = False,
    ) -> list[tuple[dict, int, dict]]:
        """Full-text or hybrid search: the top_k [(doc, chunk, scores)] best first.

        `texts` is [(field, query text)] (field None: the document text).
        Without `q`, documents are ranked by their BM25 score summed over
        the fields. With `q` too, the top HYBRID_CANDIDATES of the vector
        search (see `search`) and of the full-text ranking are fused by
        Reciprocal Rank Fusion. `scores` is {"bm25": {field: score} for the
        fields the document matched, "text": their sum or None, "distance":
        squared L2 distance if the vector search found it, else None,
        "fused": the RRF score of a hybrid search, else None}. `chunk` is
        the vector search's closest chunk, or else the chunk sharing most
        terms with the query.
        """
        how = "hybrid" if q is not None else "text"
        started = time.perf_counter()
        try:
            return self._ranked(q, texts, top_k, filter, exact)
        finally:
            metrics.search_duration.labels(how).observe(time.perf_counter() - started)
            metrics.searches.labels(how).inc()

    def _ranked(self, q, texts, top_k, filter, exact):
        allowed = None
        if filter:
            allowed = self.matching(filter)
            if not allowed:
                return []
        n = max(top_k, HYBRID_CANDIDATES)
        found: dict[int, tuple[float, int]] = {}  # vector search: key -> (distance, chunk)
        if q is not None:
            for d, doc, chunk in self._search(q, n, filter, exact):
                found[self.by_id[doc["doc_id"]]] = (float(d), chunk)
        total: dict[int, float] = {}
        per_field: dict[int, dict] = {}
        terms = []
        for field, text in texts:
            field_terms = analyze(text)
            terms.extend(field_terms)
            for key, score in self.text_index(field).scores(field_terms, allowed).items():
                total[key] = total.get(key, 0.0) + score
                per_field.setdefault(key, {})[field] = score
        if q is None:
            ranked = top(total, top_k)
        else:
            ranked = fuse([list(found), [key for _, key in top(total, n)]], top_k)
        out = []
        for score, key in ranked:
            doc = self.docs[key]
            distance, chunk = found.get(key, (None, None))
            if chunk is None:
                chunk = _best_chunk(doc, terms)
            out.append((doc, chunk, {"bm25": per_field.get(key, {}), "text": total.get(key), "distance": distance,
                                     "fused": score if q is not None else None}))
        return out

    def search(
        self, q: np.ndarray, top_k: int, filter: dict | None, exact: bool = False
    ) -> list[tuple[float, dict, int]]:
        """See `_search`; this times it, for /metrics."""
        how = "approximate" if isinstance(self.vectors, HnswVectors) and not exact else "exact"
        started = time.perf_counter()
        try:
            return self._search(q, top_k, filter, exact)
        finally:
            metrics.search_duration.labels(how).observe(time.perf_counter() - started)
            metrics.searches.labels(how).inc()

    def _search(
        self, q: np.ndarray, top_k: int, filter: dict | None, exact: bool = False
    ) -> list[tuple[float, dict, int]]:
        """[(squared L2 distance, doc, chunk)] of the top_k closest documents
        matching `filter`, closest first. A chunked document counts once, at
        its closest chunk: more vectors are asked for until top_k distinct
        documents are found or every candidate has been seen. Exact unless
        the index searches approximately (and `exact` isn't set)."""
        allowed = None
        if filter:
            keys = self.matching(filter)
            if not keys:
                return []
            if self.owner:
                keys = [*keys, *(label for k in keys for label in self.docs[k].get("labels", ()))]
            allowed = keys  # labels: a document's id is its first chunk's
            candidates = len(allowed)
        else:
            candidates = self.vectors.ntotal
            if candidates == 0:
                return []
        k = min(top_k * 2 if self.owner else top_k, candidates)
        while True:
            distances, labels = self.vectors.search(q, k, allowed, exact)
            hits, seen = [], set()
            for d, label in zip(distances, labels):
                key, chunk = self.owner.get(label, (label, 0))
                if key in seen:
                    continue
                seen.add(key)
                hits.append((d, self.docs[key], chunk))
                if len(hits) == top_k:
                    return hits
            if k >= candidates:
                return hits
            k = min(k * 2, candidates)


QUERY_CACHE_ENTRIES = 1024  # default S3VAH_QUERY_CACHE
MAX_QUERY_CACHE_ENTRIES = 1_000_000


class QueryCache:
    """The embeddings of recent search queries, by (model, text), so a
    query searched again (a retry, the next page, a dashboard refreshing)
    isn't embedded again. Least recently used ones make room; `entries`
    0 keeps none. About 1.5 KB an entry at 384 dimensions."""

    def __init__(self, entries: int = QUERY_CACHE_ENTRIES):
        self.entries = entries
        self._vectors: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, model: str, text: str) -> np.ndarray | None:
        with self._lock:
            vec = self._vectors.get((model, text))
            if vec is not None:
                self._vectors.move_to_end((model, text))
        metrics.query_cache.labels("hit" if vec is not None else "miss").inc()
        return vec

    def put(self, model: str, text: str, vec: np.ndarray) -> None:
        if self.entries == 0:
            return
        vec = np.array(vec, dtype=np.float32)  # a copy, read-only: callers can't change it
        vec.flags.writeable = False
        with self._lock:
            self._vectors[(model, text)] = vec
            self._vectors.move_to_end((model, text))
            while len(self._vectors) > self.entries:
                self._vectors.popitem(last=False)

    def __len__(self) -> int:
        return len(self._vectors)


def query_cache_from_env() -> int:
    raw = os.environ.get("S3VAH_QUERY_CACHE", "").strip().lower()
    if not raw:
        return QUERY_CACHE_ENTRIES
    if raw == "off":
        return 0
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"S3VAH_QUERY_CACHE must be a number of queries or off, not {raw!r}") from None
    if not 0 <= value <= MAX_QUERY_CACHE_ENTRIES:
        raise ValueError(f"S3VAH_QUERY_CACHE must be from 0 to {MAX_QUERY_CACHE_ENTRIES:,}")
    return value


class IndexCache:
    """Which loaded indexes a process keeps in memory, under one byte budget.

    Shared by every VectorStore of a process (the text API's and one per S3
    Vectors bucket), so the budget is per process, as memory is. Each entry
    is a (store, index) whose in-memory state was estimated at `nbytes`.
    When the total exceeds `max_bytes`, the least recently used indexes are
    dropped from their store's cache; they're reloaded from the object store
    the next time they're used. The index being used right now is never
    dropped, so one index bigger than the budget still works (alone).
    `max_bytes=None` keeps everything, as before there was a budget.

    All changes to the stores' cache dicts are made here, under this
    object's lock, so what it counts is exactly what the stores hold.
    Evicting pops another store's entry without that store's lock: a thread
    using the index keeps its reference and finishes normally, and an entry
    is only ever a correct snapshot for its manifest ETag, so a missing one
    just means a reload. (Taking the other store's lock here could deadlock
    two stores evicting each other.)
    """

    def __init__(self, max_bytes: int | None = None):
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("the cache budget must not be negative")
        self.max_bytes = max_bytes
        if max_bytes is not None:
            metrics.cache_budget.set(max_bytes)
        self._lock = threading.Lock()
        # (id(store), name) -> (store, name, bytes), least recently used first.
        self._entries: OrderedDict[tuple[int, str], tuple[VectorStore, str, int]] = OrderedDict()
        self._total = 0
        self.evictions = 0

    def put(self, store: "VectorStore", name: str, cached: "_Cached") -> None:
        """Make `cached` store's entry for `name`, as the most recently used;
        then evict others until the total fits the budget."""
        key = (id(store), name)
        with self._lock:
            self._discard(key)
            store._cache[name] = cached
            self._entries[key] = (store, name, cached.state.nbytes)
            self._total += cached.state.nbytes
            metrics.cache_bytes.inc(cached.state.nbytes)
            metrics.cache_indexes.inc()
            if self.max_bytes is None:
                return
            while self._total > self.max_bytes and len(self._entries) > 1:
                vkey, (vstore, vname, _) = next(iter(self._entries.items()))
                self._discard(vkey)
                evicted = vstore._cache.pop(vname, None)
                if evicted is not None:
                    evicted.state.vectors.close()  # don't finish building a graph nobody will use
                self.evictions += 1
                metrics.cache_evictions.inc()
                logger.debug("index dropped from memory", extra={"index": vname, "budget_bytes": self.max_bytes})

    def drop(self, store: "VectorStore", name: str) -> None:
        with self._lock:
            self._discard((id(store), name))
            store._cache.pop(name, None)

    def touch(self, store: "VectorStore", name: str) -> None:
        """Mark store's index `name` as just used."""
        with self._lock:
            key = (id(store), name)
            if key in self._entries:
                self._entries.move_to_end(key)

    def _discard(self, key) -> None:
        old = self._entries.pop(key, None)
        if old is not None:
            self._total -= old[2]
            metrics.cache_bytes.dec(old[2])
            metrics.cache_indexes.dec()

    def stats(self) -> dict:
        """{"indexes", "bytes", "max_bytes", "evictions"} for this process."""
        with self._lock:
            return {
                "indexes": len(self._entries),
                "bytes": self._total,
                "max_bytes": self.max_bytes,
                "evictions": self.evictions,
            }


def _batch_bytes(vector_bytes: int, records: list[tuple], n_vectors: int) -> int:
    """Rough memory a set of upsert records takes once applied, with
    n_vectors vectors between them: each vector's float32 row (FAISS grows
    its arrays geometrically, so ~10% over) and FAISS id-map entry, and the
    raw copy if kept (all in `vector_bytes`), plus the Python objects for
    text, metadata and bookkeeping. An estimate, to compare indexes against
    the cache budget: within ~5% of measured RSS for 384- and 1024-dimension
    indexes. Computed as sums over the batch, since it runs on every load."""
    getsizeof = sys.getsizeof
    size = n_vectors * vector_bytes + 200 * len(records)
    size += sum(map(getsizeof, (r[2] for r in records))) + sum(map(getsizeof, (r[1] for r in records)))
    size += 110 * sum(map(len, (r[3] for r in records)))
    size += sum(56 + 40 * len(v) for r in records if r[3] for v in r[3].values() if type(v) is list)
    size += 150 * sum(len(r[5]) for r in records if r[5])  # chunk labels, owner entries and spans
    return size


class _Cached:
    """A loaded index: manifest, its ETag, and the state it describes.

    `applied` is the highest seq the state reflects: every record with a
    seq up to it has been applied, none after.
    """

    __slots__ = ("applied", "etag", "manifest", "state")

    def __init__(self, etag: str, manifest: dict, state: _IndexState, applied: int):
        self.etag, self.manifest, self.state, self.applied = etag, manifest, state, applied


def _new_manifest(
    dim: int, incarnation: str, metric: str = "cosine", raw: bool = False, config=None, search=None, model=None
) -> dict:
    # "metric": "cosine" or "euclidean". "raw": the index holds caller-given
    # vectors (S3 Vectors API) rather than unit-length text embeddings.
    # "config": free-form settings of the API that created the index.
    # "search": how it's searched (vectorstore.vectors.search_config);
    # manifests without one (older ones) are searched exactly. "model": the
    # embedding model of a text index (vectorstore.embedding.MODELS);
    # without one (older manifests), the default model.
    manifest = {
        "format": FORMAT,
        "incarnation": incarnation,
        "dim": dim,
        "metric": metric,
        "raw": raw,
        "created": time.time(),
        "config": config or {},
        "search": search or search_config(),
        "next_seq": 1,
        "segments": [],
        "writers": {},
    }
    if model is not None:
        manifest["model"] = model
    return manifest


def _encode_manifest(manifest: dict) -> bytes:
    return json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode()


@_corrupt_on_error("manifest")
def _decode_manifest(blob: bytes, key: str) -> dict:
    try:
        manifest = json.loads(blob)
    except ValueError:
        raise ValueError(f"{key} is not a recognised index manifest") from None
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValueError(f"{key} is not a recognised index manifest")
    return manifest


class VectorStore:
    """Named vector indexes over an object store, searched with FAISS.

    Takes its object-store client and embedder as constructor arguments, so
    it can be built once from env vars for the real app (`get_store`) or
    directly with fakes in tests.

    Indexes. A store holds any number of named indexes; "default" always
    exists (it's created on first use, migrating data from older layouts if
    there is any). Others are created and deleted explicitly. Every method
    takes `index=`, defaulting to "default".

    Concurrency. Any number of processes (uvicorn workers, CLI runs) may
    read and write the same bucket. A write uploads its records as a new,
    immutable segment, then appends the segment to the index's manifest
    with a conditional PUT (`If-Match` on the ETag it read). If another
    writer got there first the PUT is rejected, and the writer reloads,
    re-checks and re-appends the same segment, so no update is lost. The
    manifest assigns each append a sequence number, and a document's newest
    record wins, so concurrent writes to the *same* doc_id are ordered too:
    the last successful append wins, text, metadata and vector together.
    `self._lock` serialises the same within one process and guards the
    cached FAISS objects, which aren't safe to search while being mutated.

    The default index is never deleted, so its one-time migration from the
    old layout can't run twice. A deleted named index stays deleted: a
    writer that loses to the delete reloads, finds no index and fails with
    IndexNotFoundError rather than re-creating it.

    Caching. Each loaded index is kept in memory with its manifest's ETag.
    Every operation does a cheap HEAD on the manifest; when it changed, only
    the new manifest and the segments with records not yet seen are read.

    Compaction. `compaction` is "background" (default: merges run on a
    background thread after writes), "inline" (run before the write
    returns; for tests) or "off".
    """

    def __init__(
        self,
        client: Minio,
        embedder,
        bucket: str = BUCKET,
        io_workers: int = DEFAULT_IO_WORKERS,
        compaction: str = "background",
        prefix: str = "",
        default_index: str | None = DEFAULT_INDEX,
        index_name_re: re.Pattern = _INDEX_NAME_RE,
        raw_vectors: bool = False,
        io_pool: ThreadPoolExecutor | None = None,
        compactor: ThreadPoolExecutor | None = None,
        verify_conditional_writes: bool = True,
        chunk_overlap: int | None = DEFAULT_CHUNK_OVERLAP,
        cache: IndexCache | None = None,
        graph_build: str = "background",
        graph_builder: ThreadPoolExecutor | None = None,
        graph_build_threads: int | None = None,
        embedder_factory=None,
        reranker_factory=None,
        models: dict | None = None,
        default_model: str | None = None,
        graph_save: bool | None = None,
        query_cache: int | None = None,
    ):
        """`prefix`, `default_index`, `index_name_re` and `raw_vectors` let one
        bucket hold several independent namespaces of indexes (the S3
        Vectors API uses one per vector bucket): keys go under `prefix`;
        `default_index` (None: none) always exists; names must match
        `index_name_re`; and with `raw_vectors` an index stores the vectors
        it is given (not embeddings of text) and returns them exactly.

        `io_pool` and `compactor` share thread pools between stores (many
        namespaces must not mean many threads each), and
        `verify_conditional_writes=False` skips the startup probe for a store
        whose client another store has already checked.

        `chunk_overlap` is how many tokens consecutive chunks of a long text
        share; None turns chunking off (long texts are embedded truncated).

        `cache` is the process's memory budget for loaded indexes, shared
        between stores (see IndexCache); by default the store has its own,
        unlimited one.

        Approximate-search indexes build their HNSW graphs on `graph_builder`
        (shared between stores like `io_pool`; default: one thread of the
        store's own) with `graph_build_threads` threads each (default:
        S3VAH_GRAPH_BUILD_THREADS, or half the cores). `graph_build="inline"`
        builds them before the write or load returns instead, for tests, and
        "off" never builds them: approximate indexes are searched exactly
        (for short-lived processes such as the CLI, which would otherwise
        wait at exit for a graph nobody will use).

        `models` is {name: spec} of the embedding models text indexes can
        be created with (default: the built-in vectorstore.embedding.MODELS;
        see `available_models` for remote ones), and `default_model` the one
        new text indexes use when none is given (default: all-MiniLM-L6-v2).
        `embedder` is the default model's embedder; `embedder_factory(name)`
        loads another model's the first time an index created with it is
        used (default: `load_embedder` of its spec). `reranker_factory(name)`
        loads a reranker the first time a search asks for it (default:
        OnnxReranker.from_hub). `query_cache` is how many search queries'
        embeddings to keep (default: S3VAH_QUERY_CACHE, else
        QUERY_CACHE_ENTRIES; 0: none).
        """
        if compaction not in ("background", "inline", "off"):
            raise ValueError("compaction must be 'background', 'inline' or 'off'")
        if graph_build not in ("background", "inline", "off"):
            raise ValueError("graph_build must be 'background', 'inline' or 'off'")
        self._prefix = prefix
        self._default = default_index
        self._name_re = index_name_re
        self._raw = raw_vectors
        self._chunk_overlap = chunk_overlap
        self._client = client
        self._models = dict(MODELS) if models is None else dict(models)
        self._default_model = default_model or DEFAULT_MODEL
        model_spec(self._default_model, self._models)
        self._embedders: dict[str, object] = {}
        if embedder is not None:
            self._embedders[getattr(embedder, "name", self._default_model)] = embedder
        self._embedder_factory = embedder_factory or (lambda name: load_embedder(self._models[name]))
        self._embedders_lock = threading.Lock()
        self._reranker_factory = reranker_factory or OnnxReranker.from_hub
        self._rerankers: dict[str, object] = {}
        self._rerank_candidates = rerank_candidates_from_env()
        self._query_cache = QueryCache(query_cache_from_env() if query_cache is None else query_cache)
        self._dims: dict[str, int] = {}
        self._bucket = bucket
        self._lock = threading.Lock()
        self._io = io_pool or ThreadPoolExecutor(max_workers=io_workers, thread_name_prefix="vectorstore-io")
        self._cache: dict[str, _Cached] = {}
        self._aliases: tuple[float, str | None, dict] | None = None  # (read at, etag, {alias: index})
        self._cache_budget = cache or IndexCache()
        self._graph_build = graph_build
        self._graph_builder = graph_builder
        self._graph_build_threads = graph_build_threads or build_threads_from_env()
        # Save approximate indexes' graphs, and start from them on load
        # (default: S3VAH_GRAPH_SAVE, on). Never when graphs aren't built.
        self._graph_save = (graph_save if graph_save is not None else graph_save_from_env()) and graph_build != "off"
        # Identifies this store's writes in manifests; see `_commit`.
        self._writer_id = uuid.uuid4().hex[:16]
        self._write_counter = 0
        self._compaction = compaction
        self._compactor = compactor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="vectorstore-compact")
        self._compact_lock = threading.Lock()
        self._compact_idle = threading.Condition(self._compact_lock)
        self._compacting: set[str] = set()
        self._compact_again: set[str] = set()
        if verify_conditional_writes:
            self._ensure_bucket()
            self._verify_conditional_writes()

    # -- object store helpers -------------------------------------------

    def _display(self, name: str) -> str:
        """The index as logs name it: "papers", or "bucket/index" in an S3 Vectors bucket."""
        return f"{self._prefix.rstrip('/').rpartition('/')[2]}/{name}" if self._prefix else name

    def _mkey(self, name: str) -> str:
        return self._prefix + manifest_key(name)

    def _v3key(self, name: str) -> str:
        return self._prefix + legacy_v3_key(name)

    def _segdir(self, name: str, incarnation: str | None = None) -> str:
        return self._prefix + _segment_dir(name, incarnation)

    def resolve(self, name: str) -> str:
        """The index `name` names: itself, or the index it's an alias of."""
        return self._resolve(name)

    def _resolve(self, name: str) -> str:
        """The index `name` names: itself, or the index it's an alias of.
        Checks the name first. Only the text API has aliases."""
        self._check_name(name)
        if self._raw or name == self._default:
            return name
        return self._alias_map().get(name, name)

    def _alias_map(self, fresh: bool = False) -> dict[str, str]:
        """{alias: index}, re-read at most every ALIAS_TTL_S (or now, if `fresh`)."""
        cached = self._aliases
        if not fresh and cached is not None and time.monotonic() - cached[0] < ALIAS_TTL_S:
            return cached[2]
        key = self._prefix + ALIASES_KEY
        etag = self._etag(key)
        if etag is None:
            aliases = {}
        elif cached is not None and cached[1] == etag:
            aliases = cached[2]
        else:
            blob, etag = self._get_with_etag(key)
            aliases = json.loads(blob)["aliases"]
        self._aliases = (time.monotonic(), etag, aliases)
        return aliases

    def _change_aliases(self, change) -> dict[str, str]:
        """Apply `change(aliases) -> aliases` by compare-and-swap; returns the new map."""
        key = self._prefix + ALIASES_KEY
        for _ in range(INDEX_WRITE_ATTEMPTS):
            try:
                blob, etag = self._get_with_etag(key)
                current = json.loads(blob)["aliases"]
            except ObjectNotFoundError:
                etag, current = None, {}
            new = change(dict(current))
            try:
                etag = self._put_conditional(key, json.dumps({"aliases": new}, sort_keys=True).encode(), etag)
            except _WriteConflict:
                time.sleep(random.uniform(0, INDEX_WRITE_BACKOFF_CAP_S))
                continue
            self._aliases = (time.monotonic(), etag, new)
            return new
        raise IndexWriteConflictError("the aliases kept changing; retry")

    def list_aliases(self) -> dict[str, str]:
        """{alias: index} of every alias, sorted by alias."""
        return dict(sorted(self._alias_map(fresh=True).items()))

    def set_alias(self, alias: str, index: str) -> None:
        """Point `alias` at `index`, creating it or moving it. Every route and
        method that takes an index takes an alias too, and works on the index
        it points to; moving it is atomic, so a reader sees the old index or
        the new one. NameTakenError if `alias` is an index's name or `index`
        is an alias; IndexNotFoundError if `index` doesn't exist."""
        if self._raw:
            raise ValueError("only text indexes have aliases")
        self._check_name(alias)
        self._check_name(index)
        if alias == self._default or self._read_manifest(alias) is not None:
            raise NameTakenError(f"{alias!r} is an index; an alias needs a name of its own")
        if index != self._default and self._read_manifest(index) is None:
            if index in self._alias_map(fresh=True):
                raise NameTakenError(f"{index!r} is an alias; point {alias!r} at an index")
            raise IndexNotFoundError(index)

        def change(aliases):
            if index in aliases:
                raise NameTakenError(f"{index!r} is an alias; point {alias!r} at an index")
            return {**aliases, alias: index}

        self._change_aliases(change)

    def delete_alias(self, alias: str) -> bool:
        """Remove `alias` (its index stays). False if there's no such alias."""
        self._check_name(alias)
        if alias not in self._alias_map(fresh=True):
            return False
        found = []

        def change(aliases):
            found.append(aliases.pop(alias, None) is not None)
            return aliases

        self._change_aliases(change)
        return found[-1]

    def _check_name(self, name: str) -> None:
        if self._name_re is _INDEX_NAME_RE:
            validate_index_name(name)
        elif not isinstance(name, str) or not self._name_re.match(name):
            raise ValueError(f"invalid index name {name!r}")

    def _ensure_bucket(self):
        if self._client.bucket_exists(self._bucket):
            return
        try:
            self._client.make_bucket(self._bucket)
        except S3Error as e:
            # Lost the race to another process creating it: that's fine.
            # (BucketAlreadyExists, owned by someone else, is a real error.)
            if e.code != "BucketAlreadyOwnedByYou":
                raise

    def _put_conditional(self, key: str, data: bytes, if_match: str | None) -> str:
        """PUT `data` only if `key` is still at ETag `if_match` (None: only if absent).

        Returns the new ETag, or raises _WriteConflict if the condition
        failed. Uses minio-py's single-request `_put_object` because its
        public `put_object` treats unknown headers as user metadata: an
        If-Match passed there is sent as `x-amz-meta-if-match` and silently
        ignored. `_verify_conditional_writes` checks at startup that the
        conditions are really enforced, so a library or server change can't
        quietly turn this back into an unconditional write.
        """
        if len(data) > MAX_SINGLE_PUT_BYTES:
            raise ValueError(f"object is {len(data)} bytes; a single PUT is capped at {MAX_SINGLE_PUT_BYTES}")
        headers = {"Content-Type": "application/octet-stream"}
        if if_match is None:
            headers["If-None-Match"] = "*"
        else:
            headers["If-Match"] = f'"{if_match}"'
        with metrics.object_store_request("put") as outcome:
            try:
                result = self._client._put_object(self._bucket, key, data, headers)
            except S3Error as e:
                # NoSuchKey: we expected a version to replace but the key is gone.
                if e.code in _CONFLICT_CODES or (if_match is not None and e.code == "NoSuchKey"):
                    outcome["result"] = "conflict"
                    raise _WriteConflict(key) from e
                raise
        return _normalize_etag(result.etag)

    def _verify_conditional_writes(self):
        key = f"{PROBE_PREFIX}{uuid.uuid4().hex}"
        try:
            self._put_conditional(key, b"1", if_match=None)
            for label, if_match in (("If-None-Match: *", None), ("a stale If-Match", "0" * 32)):
                try:
                    self._put_conditional(key, b"2", if_match=if_match)
                except _WriteConflict:
                    continue
                raise ConditionalWritesUnsupportedError(
                    f"the object store accepted a PUT with {label} that should have been "
                    "rejected; it doesn't enforce conditional writes, which concurrent "
                    "index updates rely on (MinIO supports them in releases since late 2024)"
                )
        finally:
            self._delete_object(key)

    def _get_with_etag(self, key: str) -> tuple[bytes, str]:
        with metrics.object_store_request("get") as outcome:
            try:
                resp = self._client.get_object(self._bucket, key)
            except S3Error as e:
                if e.code == "NoSuchKey":
                    outcome["result"] = "not_found"
                    raise ObjectNotFoundError(key) from e
                raise
            try:
                return resp.read(), _require_etag(resp.headers.get("ETag"), key)
            finally:
                resp.close()
                resp.release_conn()

    def _get_bytes(self, key: str) -> bytes:
        return self._get_with_etag(key)[0]

    def _get_if_exists(self, key: str) -> bytes | None:
        try:
            return self._get_bytes(key)
        except ObjectNotFoundError:
            return None

    def _etag(self, key: str) -> str | None:
        with metrics.object_store_request("head") as outcome:
            try:
                return _require_etag(self._client.stat_object(self._bucket, key).etag, key)
            except S3Error as e:
                if e.code in ("NoSuchKey", "NoSuchObject"):
                    outcome["result"] = "not_found"
                    return None
                raise

    def _delete_object(self, key: str):
        with metrics.object_store_request("delete") as outcome:
            try:
                self._client.remove_object(self._bucket, key)
            except S3Error as e:
                if e.code != "NoSuchKey":
                    raise
                outcome["result"] = "not_found"

    def _delete_quietly(self, keys):
        """Best-effort cleanup: a failure only leaves an orphan for a later sweep."""
        for key in keys:
            try:
                self._delete_object(key)
            except Exception:
                logger.warning("could not delete %s; a later compaction will", key, exc_info=True)

    def _embedder(self, model: str | None = None):
        """Model `model`'s embedder, loaded on first use (outside the index
        lock: loading a model takes seconds). Raises ModelUnavailableError,
        also for a model this server doesn't have (an index created with a
        remote model since removed from S3VAH_REMOTE_MODELS, say). None:
        the default model."""
        model = model or self._default_model
        embedder = self._embedders.get(model)
        if embedder is None:
            if model not in self._models:
                raise ModelUnavailableError(
                    f"embedding model {model!r} isn't configured on this server; available: {', '.join(self._models)}")
            with self._embedders_lock:
                embedder = self._embedders.get(model)
                if embedder is None:
                    started = time.perf_counter()
                    embedder = self._embedders[model] = self._embedder_factory(model)
                    metrics.model_loads.labels(model).inc()
                    logger.info("embedding model loaded",
                                extra={"model": model, "seconds": round(time.perf_counter() - started, 3)})
        return embedder

    def _reranker(self, name: str):
        """Reranker `name`, loaded on first use. Raises ModelUnavailableError."""
        reranker = self._rerankers.get(name)
        if reranker is None:
            with self._embedders_lock:
                reranker = self._rerankers.get(name)
                if reranker is None:
                    started = time.perf_counter()
                    reranker = self._rerankers[name] = self._reranker_factory(name)
                    metrics.model_loads.labels(name).inc()
                    logger.info("reranker loaded", extra={"model": name,
                                                          "seconds": round(time.perf_counter() - started, 3)})
        return reranker

    def _embed_many(self, texts: list[str], model: str | None = None, queries: bool = False,
                    cached: bool = True) -> np.ndarray:
        """Embed `texts` with `model`: as search queries if `queries` (a
        model may embed queries differently, with a prefix), else as
        documents. Queries come from the query cache when it has them
        (unless not `cached`); the others are embedded in one call."""
        model = model or self._default_model
        if queries and cached and self._query_cache.entries and texts:
            cache = self._query_cache
            known = {t: cache.get(model, t) for t in dict.fromkeys(texts)}
            missing = [t for t, v in known.items() if v is None]
            if missing:
                for t, vec in zip(missing, self._embed_many(missing, model, queries=True, cached=False)):
                    cache.put(model, t, vec)
                    known[t] = vec
            return np.stack([known[t] for t in texts]).astype(np.float32)
        embedder = self._embedder(model)
        started = time.perf_counter()
        encode_queries = getattr(embedder, "encode_queries", None) if queries else None
        vecs = encode_queries(texts) if encode_queries else embedder.encode(texts, normalize_embeddings=True)
        metrics.embed_duration.labels(model).observe(time.perf_counter() - started)
        metrics.embedded_texts.labels(model).inc(len(texts))
        return np.asarray(vecs, dtype=np.float32).reshape(len(texts), -1)

    def _embed(self, text: str, model: str | None = None) -> np.ndarray:
        return self._embed_many([text], model)[0]

    def _chunk_spans(self, text: str, model: str | None = None) -> list[tuple[int, int]]:
        """Spans of `text` to embed one vector each (see OnnxEmbedder.chunk_spans)."""
        split = getattr(self._embedder(model), "chunk_spans", None)
        if self._chunk_overlap is None or split is None:
            return [(0, len(text))]
        return split(text, self._chunk_overlap) or [(0, len(text))]

    def _embedding_dim(self, model: str | None = None) -> int:
        model = model or self._default_model
        if model not in self._dims:
            self._dims[model] = int(self._embed("dimension probe", model).shape[0])
        return self._dims[model]

    def _index_model(self, index: str) -> str:
        """The embedding model of text index `index`. From the cache when it
        holds the index, without a request: a model is fixed for an index's
        lifetime, and writers and searches re-check it under the lock in
        case the index was re-created with another model meanwhile."""
        cached = self._cache.get(index)
        if cached is None:
            with self._lock:
                cached = self._ensure(index)
        model = cached.state.model or DEFAULT_MODEL
        recorded = cached.manifest.get("model_fingerprint")
        spec = self._models.get(model)
        if recorded is not None and isinstance(spec, RemoteModelSpec) and spec.fingerprint != recorded:
            raise ModelUnavailableError(
                f"index {index!r} was created with embedding model {model!r} as {recorded}, but it's now configured "
                f"as {spec.fingerprint}: its vectors wouldn't be comparable. Restore the model's settings, or "
                "create a new index")
        return model

    def _graph_key(self, name: str, incarnation: str) -> str:
        return f"{self._prefix}{GRAPH_PREFIX}{name}/{incarnation}.hnsw"

    def _save_graph(self, name: str, incarnation: str, vectors: HnswVectors) -> None:
        """Save `vectors`' graph (called by it, holding the lock). The graph
        is serialised now, as it is; uploading runs off the lock, on the
        graph builder (inline when graphs build inline)."""
        parts = vectors.snapshot(incarnation)
        if parts is None:
            return
        key = self._graph_key(name, incarnation)

        def upload():
            started = time.perf_counter()
            try:
                size = self._put_parts(key, parts)
            except Exception:
                metrics.graph_saves.labels("failed").inc()
                logger.warning("saving an HNSW graph failed; the next build or growth retries it",
                               extra={"index": self._display(name)}, exc_info=True)
                return
            metrics.graph_saves.labels("saved").inc()
            logger.info("HNSW graph saved", extra={
                "index": self._display(name), "bytes": size, "seconds": round(time.perf_counter() - started, 3),
            })

        if self._graph_build != "background":
            upload()
            return
        try:
            self._graph_builder.submit(upload)
        except RuntimeError:
            pass  # shutting down: the next start builds (and saves) it again

    def _put_parts(self, key: str, parts: list) -> int:
        """Unconditionally PUT the concatenation of `parts` (buffers), without
        joining them in memory first. Returns the size."""
        reader = _PartsReader(parts)
        with metrics.object_store_request("put"):
            self._client.put_object(self._bucket, key, reader, reader.length)
        return reader.length

    def _new_state(self, manifest: dict, name: str | None = None) -> "_IndexState":
        dim = manifest["dim"]
        search = manifest.get("search") or search_config()
        kind = search.get("precision", FLOAT32)
        vectors = FlatVectors(dim, kind)
        if search["mode"] == APPROXIMATE:
            builder = None
            if self._graph_build == "background":
                if self._graph_builder is None:
                    self._graph_builder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vectorstore-graph")
                builder = self._graph_builder
            vectors = HnswVectors(
                dim,
                m=search["m"],
                ef_construction=search["ef_construction"],
                ef_search=search["ef_search"],
                lock=self._lock,
                builder=builder,
                build_threads=self._graph_build_threads,
                build=self._graph_build != "off",
                precision=kind,
            )
            if self._graph_save and name is not None:
                incarnation = manifest["incarnation"]
                vectors.saver = lambda: self._save_graph(name, incarnation, vectors)
        state = _IndexState(dim, manifest.get("metric", "cosine"), manifest.get("raw", False), vectors)
        state.model = manifest.get("model") or (None if manifest.get("raw") else DEFAULT_MODEL)
        return state

    # -- the in-memory cache ----------------------------------------------------
    # Every change to `self._cache` goes through these, so the process-wide
    # IndexCache knows what is held and can evict to stay in its budget.

    def _cache_put(self, name: str, cached: _Cached) -> None:
        self._cache_budget.put(self, name, cached)

    def _cache_drop(self, name: str) -> None:
        self._cache_budget.drop(self, name)

    def cache_stats(self) -> dict:
        """Memory held by loaded indexes in this process: see IndexCache.stats."""
        return self._cache_budget.stats()

    # -- reading an index -----------------------------------------------------

    def _read_manifest(self, name: str) -> tuple[dict, str] | None:
        try:
            blob, etag = self._get_with_etag(self._mkey(name))
        except ObjectNotFoundError:
            return None
        return _decode_manifest(blob, self._mkey(name)), etag

    def _fetch(self, manifest: dict, entries: list[dict]) -> list[tuple]:
        """All records of `entries`, read in parallel. Raises _SegmentMissing."""

        def read(entry):
            try:
                blob = self._get_bytes(entry["key"])
            except ObjectNotFoundError:
                raise _SegmentMissing(entry["key"]) from None
            return _decode_segment(blob, entry["key"], manifest["dim"], entry["first_seq"])

        try:
            results = list(self._io.map(read, entries)) if len(entries) > 1 else [read(e) for e in entries]
        except RuntimeError:
            # The pool is shut down: the interpreter is exiting while a
            # background merge runs (say, at the end of a CLI command).
            # Finish it serially rather than fail it.
            results = [read(e) for e in entries]
        return [rec for recs in results for rec in recs]

    def _load(self, name: str, stale: bool = False) -> _Cached | None:
        """The index as currently stored, or None if it doesn't exist (yet).

        Must be called with `self._lock` held. Serves the cache when the
        manifest's ETag is unchanged; otherwise reads the manifest and only
        the records the cached state hasn't seen (or everything, for a new
        incarnation or after a full merge the cache can't follow). `stale`
        skips the HEAD when the caller knows the manifest changed.
        """
        key = self._mkey(name)
        missing_before = None
        while True:
            cached = self._cache.get(name)
            if not stale:
                etag = self._etag(key)
                if etag is None:
                    self._cache_drop(name)
                    return None
                if cached is not None and cached.etag == etag:
                    self._cache_budget.touch(self, name)
                    return cached
            stale = False
            got = self._read_manifest(name)
            if got is None:
                self._cache_drop(name)
                return None
            manifest, etag = got
            try:
                fresh = self._catch_up(name, cached, manifest, etag)
            except _SegmentMissing as e:
                # Merged away after we read the manifest: a newer manifest
                # no longer lists it. The same manifest listing it twice
                # means the segment is really gone.
                if missing_before == (etag, e.args[0]):
                    raise IndexCorruptError(f"index {name!r} lists segment {e.args[0]!r}, which doesn't exist") from None
                missing_before = (etag, e.args[0])
                continue
            self._cache_put(name, fresh)
            return fresh

    def _catch_up(self, name: str, cached: _Cached | None, manifest: dict, etag: str) -> _Cached:
        applied = manifest["next_seq"] - 1
        entries = manifest["segments"]
        if (
            cached is not None
            and cached.manifest["incarnation"] == manifest["incarnation"]
            and cached.applied <= applied
            # A full merge dropped tombstones the cache may not have seen.
            and not any(e["full"] and e["first_seq"] <= cached.applied < e["last_seq"] for e in entries)
        ):
            started = time.perf_counter()
            newer = self._fetch(manifest, [e for e in entries if e["last_seq"] > cached.applied])
            metrics.index_loads.labels("incremental").inc()
            metrics.index_load_duration.labels("incremental").observe(time.perf_counter() - started)
            latest = _latest(r for r in newer if r[0] > cached.applied)
            # Fetching can't fail past this point; drop the cache entry while
            # mutating so a failure can't leave a half-applied state cached.
            self._cache_drop(name)
            state = cached.state
        else:
            started = time.perf_counter()
            saved_graph = None
            if self._graph_save and entries and (manifest.get("search") or {}).get("mode") == APPROXIMATE:
                # Fetched alongside the segments; usually as big as they are.
                saved_graph = self._io.submit(self._get_if_exists, self._graph_key(name, manifest["incarnation"]))
            with _gc_paused():
                latest = {d: r for d, r in _latest(self._fetch(manifest, entries)).items() if r[2] is not None}
                state = self._new_state(manifest, name)
                graph = self._start_from_saved_graph(name, manifest, saved_graph)
                state.apply(latest, graph)
            seconds = time.perf_counter() - started
            metrics.index_loads.labels("full").inc()
            metrics.index_load_duration.labels("full").observe(seconds)
            (logger.info if entries else logger.debug)("index loaded", extra={
                "index": self._display(name), "documents": len(state.docs), "vectors": state.vectors.ntotal,
                "segments": len(entries), "seconds": round(seconds, 3),
            })
            return _Cached(etag, manifest, state, applied)
        state.apply(latest)
        return _Cached(etag, manifest, state, applied)

    def _start_from_saved_graph(self, name: str, manifest: dict, saved) -> "_SavedGraph | None":
        """The saved graph for `state.apply` to start from, or None."""
        if saved is None:
            return None
        try:
            blob = saved.result()
        except Exception:
            logger.warning("reading the saved HNSW graph failed; building one instead",
                           extra={"index": self._display(name)}, exc_info=True)
            metrics.graph_loads.labels("unreadable").inc()
            return None
        if blob is None:
            metrics.graph_loads.labels("missing").inc()
            return None
        return _SavedGraph(blob, manifest["incarnation"], lambda outcome, **extra: self._graph_loaded(name, outcome, extra))

    def _graph_loaded(self, name: str, outcome: str, extra: dict) -> None:
        metrics.graph_loads.labels(outcome).inc()
        fields = {"index": self._display(name), **extra}
        if outcome == "used":
            logger.info("HNSW graph loaded instead of built", extra=fields)
        elif outcome == "damaged":
            logger.warning("the saved HNSW graph is unusable; building one instead", extra=fields)
        else:
            logger.info("the saved HNSW graph is out of date; building one instead", extra=fields)

    # -- creating an index (and migrating older layouts) -----------------

    def _ensure(self, name: str, stale: bool = False) -> _Cached:
        """The index, creating the default one (migrated, or empty) if needed.

        Must hold `self._lock`. Only ever *creates* (If-None-Match), so if two
        processes migrate at once exactly one result is kept.
        """
        for _ in range(INDEX_WRITE_ATTEMPTS):
            cached = self._load(name, stale)
            if cached is not None:
                if cached.state.expiring:
                    cached.state.expire(time.time())
                return cached
            stale = False
            initial = self._initial_records(name)
            if initial is None:
                raise IndexNotFoundError(name)
            dim, records, model = initial
            try:
                self._create(name, dim, records, model=model)
            except _WriteConflict:
                continue  # someone else created it first: use theirs
        raise IndexWriteConflictError("index kept changing while being created; retry the operation")

    def _create(
        self, name: str, dim: int, records: list[tuple], metric: str = "cosine", config=None, search=None, model=None
    ):
        """Create the manifest, with `records` (seq None) as its first segment.

        Raises _WriteConflict if the index already exists.
        """
        if model is None and not self._raw:
            model = DEFAULT_MODEL
        manifest = _new_manifest(dim, uuid.uuid4().hex[:16], metric, self._raw, config, search, model)
        spec = self._models.get(model) if model else None
        if isinstance(spec, RemoteModelSpec):
            manifest["model_fingerprint"] = spec.fingerprint
        seg_key = None
        if records:
            blob = _encode_segment(dim, records)
            seg_key = f"{self._segdir(name, manifest['incarnation'])}{uuid.uuid4().hex}.seg"
            self._put_conditional(seg_key, blob, if_match=None)
            manifest["segments"].append(
                {"key": seg_key, "first_seq": 1, "last_seq": 1, "bytes": len(blob), "full": True}
            )
            manifest["next_seq"] = 2
        try:
            self._put_conditional(self._mkey(name), _encode_manifest(manifest), if_match=None)
        except _WriteConflict:
            if seg_key:  # never referenced: the manifest already existed
                self._delete_quietly([seg_key])
            raise

    def _initial_records(self, name: str) -> tuple[int, list[tuple], str | None] | None:
        """(dim, records, model) to create index `name` from; None if it
        doesn't exist. Model None: the default model of earlier versions,
        whose vectors legacy layouts hold."""
        blob = self._get_if_exists(self._v3key(name))
        if blob is not None:
            return (*_decode_v3(blob, self._v3key(name)), None)
        if name != self._default or self._prefix:
            return None  # legacy layouts only ever held the root default index
        legacy = self._legacy_docs()
        if not legacy:
            return self._embedding_dim(self._default_model), [], self._default_model
        dim = next(iter(legacy.values()))[0].shape[0]
        return dim, [(None, d, text, {}, (vec.reshape(1, -1), 0), None) for d, (vec, text) in legacy.items()], None

    def _legacy_docs(self) -> dict[str, tuple[np.ndarray, str]]:
        """{doc_id: (vector, text)} from a v1/v2 bucket; {} if there is none.

        A v2 index decides which docs are live (its map is what search used);
        without one, every doc with both a vector and a text object is. Docs
        missing either object are skipped: on the old layout they were
        unreachable (list skipped them) or had no vector to search by.
        """
        names = {obj.object_name for obj in self._client.list_objects(self._bucket)}
        if LEGACY_V2_INDEX_OBJ in names:
            blob = self._get_bytes(LEGACY_V2_INDEX_OBJ)
            if not blob.startswith(LEGACY_V2_MAGIC):
                raise IndexCorruptError(f"{LEGACY_V2_INDEX_OBJ} is not a recognised v2 index blob")
            (ids_len,) = struct.unpack_from(">Q", blob, len(LEGACY_V2_MAGIC))
            start = len(LEGACY_V2_MAGIC) + 8
            live = list(json.loads(blob[start: start + ids_len]).values())
        else:
            live = [n.removesuffix(".npy") for n in names if n.endswith(".npy")]
        live = [d for d in live if f"{d}.npy" in names and f"{d}.meta.json" in names]

        def read(doc_id):
            vec = np.frombuffer(self._get_bytes(f"{doc_id}.npy"), dtype=np.float32)
            text = json.loads(self._get_bytes(f"{doc_id}.meta.json")).get("text", "")
            return doc_id, (vec, text)

        return dict(self._io.map(read, live))

    # -- writing --------------------------------------------------------------

    def _commit(self, name: str, records: list[tuple], needed) -> bool:
        """`_append`, timed and counted for /metrics."""
        started = time.perf_counter()
        result = "error"
        try:
            committed = self._append(name, records, needed)
            result = "committed" if committed else "noop"
            return committed
        except IndexWriteConflictError:
            result = "gave_up"
            logger.warning("index write gave up: it kept losing to concurrent writers",
                           extra={"index": self._display(name), "seconds": round(time.perf_counter() - started, 3)})
            raise
        finally:
            metrics.commits.labels(result).inc()
            metrics.commit_duration.observe(time.perf_counter() - started)

    def _append(self, name: str, records: list[tuple], needed) -> bool:
        """Append `records` (seq None) to index `name` as one segment, with CAS.

        `needed(state)` is called on the current state before each attempt:
        it may raise to abort (nothing is written), or return False if the
        write has become a no-op. Returns True if the records are in the
        index when this returns, False if they turned out not to be needed.

        Retrying is safe because the segment is the same on every attempt
        and each attempt starts from a freshly loaded manifest. One case
        needs care: an append that *landed* but was reported as a conflict
        (the response was lost and urllib3's retry of the PUT hit our own
        new ETag). Re-appending would re-apply our records over any newer
        write to the same doc_ids, and deleting "our unused" segment would
        break the index. So every append also records this store's write
        counter in the manifest's "writers" map, which compaction keeps,
        and each attempt first checks whether that counter already landed.

        The segment is deleted only when it is known to be unreferenced: a
        manifest read after our last append attempt didn't contain it. If an
        append's outcome is unknown (an error other than a conflict), the
        segment stays; if nothing references it, a later sweep removes it.
        """
        self._write_counter += 1
        counter = self._write_counter
        mkey = self._mkey(name)
        seg_key, seg_blob, uploaded_at = None, None, 0.0
        unresolved = False  # an append whose outcome we haven't seen yet
        conflicted = False
        started = time.monotonic()
        try:
            for attempt in range(INDEX_WRITE_ATTEMPTS + 1):
                try:
                    cached = self._ensure(name, stale=conflicted)
                except IndexNotFoundError:
                    unresolved = False  # no manifest, so nothing references the segment
                    raise
                manifest = cached.manifest
                if manifest["writers"].get(self._writer_id, [0])[0] >= counter:
                    unresolved, seg_key = False, None  # it landed; the segment is in use
                    return True
                unresolved = False
                if attempt == INDEX_WRITE_ATTEMPTS:
                    break  # that was the final check, after the last attempt
                if not needed(cached.state):
                    return False
                if time.monotonic() - started > INDEX_WRITE_TIMEOUT_S:
                    break
                seg_dir = self._segdir(name, manifest["incarnation"])
                stale = seg_key is not None and (
                    not seg_key.startswith(seg_dir) or time.monotonic() - uploaded_at > SEGMENT_MAX_PENDING_S
                )
                if stale:
                    self._delete_quietly([seg_key])  # known unreferenced: just checked
                    seg_key = None
                if seg_key is None:
                    if seg_blob is None:
                        seg_blob = _encode_segment(manifest["dim"], records)
                    seg_key = f"{seg_dir}{uuid.uuid4().hex}.seg"
                    self._put_conditional(seg_key, seg_blob, if_match=None)
                    uploaded_at = time.monotonic()
                seq = manifest["next_seq"]
                now = time.time()
                writers = {w: v for w, v in manifest["writers"].items() if v[1] >= now - WRITER_TTL_S}
                writers[self._writer_id] = [counter, now]
                new = {
                    **manifest,
                    "next_seq": seq + 1,
                    "segments": [
                        *manifest["segments"],
                        {"key": seg_key, "first_seq": seq, "last_seq": seq, "bytes": len(seg_blob), "full": False},
                    ],
                    "writers": writers,
                }
                unresolved = True
                try:
                    new_etag = self._put_conditional(mkey, _encode_manifest(new), if_match=cached.etag)
                except _WriteConflict:
                    conflicted = True
                    metrics.write_conflicts.inc()
                    logger.debug("index write lost to another writer; retrying",
                                 extra={"index": self._display(name), "attempt": attempt + 1})
                    time.sleep(
                        random.uniform(0, min(INDEX_WRITE_BACKOFF_CAP_S, INDEX_WRITE_BACKOFF_BASE_S * 2 ** min(attempt, 30)))
                    )
                    continue
                unresolved, seg_key = False, None
                # The new manifest is exactly the old one plus our segment, so
                # the new state is the cached one plus our records. Drop the
                # entry while mutating in case applying fails half-way.
                self._cache_drop(name)
                cached.state.apply(_latest((seq, *r[1:]) for r in records))
                self._cache_put(name, _Cached(new_etag, new, cached.state, seq))
                return True
            raise IndexWriteConflictError(
                f"index update kept losing to concurrent writers for {time.monotonic() - started:.0f} s "
                f"({attempt} attempts); retry the operation"
            )
        finally:
            if seg_key is not None and not unresolved:
                self._delete_quietly([seg_key])

    def _after_write(self, name: str):
        """Merge segments if the size rule says so (see `_plan_merge`)."""
        if self._compaction == "off":
            return
        with self._lock:
            cached = self._cache.get(name)
            if cached is None or _plan_merge(cached.manifest["segments"]) is None:
                return
        if self._compaction == "inline":
            self._compact_safely(name, full=False)
            return
        with self._compact_lock:
            if name in self._compacting:
                self._compact_again.add(name)  # run once more when the current merge ends
                return
            self._compacting.add(name)
        self._compactor.submit(self._compact_loop, name)

    def _compact_loop(self, name: str):
        while True:
            self._compact_safely(name, full=False)
            with self._compact_lock:
                if name in self._compact_again:
                    self._compact_again.discard(name)
                    continue
                self._compacting.discard(name)
                self._compact_idle.notify_all()
                return

    def _compact_safely(self, name: str, full: bool):
        try:
            self._compact_timed(name, full)
        except Exception:
            logger.warning("compaction failed; a later write will retry it", extra={"index": self._display(name)},
                           exc_info=True)

    def _compact_timed(self, name: str, full: bool) -> bool:
        """`_compact`, timed and counted for /metrics, and logged."""
        started = time.perf_counter()
        try:
            merged = self._compact(name, full)
        except Exception:
            metrics.compactions.labels("failed").inc()
            raise
        seconds = time.perf_counter() - started
        metrics.compactions.labels("merged" if merged else "skipped").inc()
        metrics.compaction_duration.observe(seconds)
        if merged:
            (logger.info if full else logger.debug)(
                "segments merged", extra={"index": self._display(name), "full": full, "seconds": round(seconds, 3)}
            )
        return merged

    def wait_for_compaction(self, timeout: float | None = None) -> bool:
        """Block until no background merge is running. False on timeout."""
        with self._compact_lock:
            return self._compact_idle.wait_for(lambda: not self._compacting, timeout)

    def _compact(self, name: str, full: bool) -> bool:
        """Merge a run of segments into one (or, for `full`, all into parts).

        Doesn't hold `self._lock`: it only reads immutable segments and
        changes the manifest by CAS like any writer. The merged segments
        replace the run in the manifest only if that run is still there,
        unchanged; if another merge got to it first, ours is dropped.
        Returns True if a merge was committed.
        """
        got = self._read_manifest(name)
        if got is None:
            return False
        manifest, etag = got
        entries = manifest["segments"]
        run = (0, len(entries)) if full else _plan_merge(entries)
        if run is None or (full and len(entries) < 2 and all(e["full"] for e in entries)):
            if full:
                self._sweep(name, manifest)
            return False
        i, j = run
        merged = entries[i:j]
        try:
            latest = _latest(self._fetch(manifest, merged))
        except _SegmentMissing:
            return False  # merged away by someone else meanwhile
        is_full = i == 0
        now = time.time()
        latest = {d: (r[0], d, None, None, None, None) if r[3] and r[3].get(EXPIRES_KEY, now + 1) <= now else r
                  for d, r in latest.items()}  # expired: deleted (a tombstone hides older versions)
        if is_full:  # nothing older remains for a tombstone to hide
            latest = {d: r for d, r in latest.items() if r[2] is not None}
        first_seq, last_seq = min(e["first_seq"] for e in merged), max(e["last_seq"] for e in merged)
        parts = _split_parts(sorted(latest.values()), manifest["dim"])
        incarnation = manifest["incarnation"]
        seg_dir = self._segdir(name, incarnation)
        new_entries, started = [], time.monotonic()
        for blob in parts:
            key = f"{seg_dir}{uuid.uuid4().hex}.seg"
            self._put_conditional(key, blob, if_match=None)
            new_entries.append(
                {"key": key, "first_seq": first_seq, "last_seq": last_seq, "bytes": len(blob), "full": is_full}
            )
        new_keys = {e["key"] for e in new_entries}
        old_keys = [e["key"] for e in merged]
        unresolved = False  # a manifest PUT whose outcome we haven't seen yet
        try:
            for _ in range(COMPACTION_ATTEMPTS):
                if time.monotonic() - started > SEGMENT_MAX_PENDING_S:
                    break
                entries = manifest["segments"]
                pos = _find_run([e["key"] for e in entries], old_keys)
                if manifest["incarnation"] != incarnation or pos is None or (is_full and pos != 0):
                    break  # the run changed under us: another merge got to it first
                new = {**manifest, "segments": [*entries[:pos], *new_entries, *entries[pos + len(old_keys):]]}
                unresolved = True
                try:
                    self._put_conditional(self._mkey(name), _encode_manifest(new), if_match=etag)
                except _WriteConflict:
                    got = self._read_manifest(name)
                    if got is None:
                        unresolved = False  # index deleted: nothing references our parts
                        break
                    manifest, etag = got
                    unresolved = False
                    if not new_keys & {e["key"] for e in manifest["segments"]}:
                        continue
                    # It landed after all (the response was lost). If our parts
                    # aren't listed any more they were merged again, which
                    # also means the run is gone; either way it's committed.
                new_keys = set()
                self._delete_quietly(old_keys)  # readers that still list them reload
                if is_full:
                    self._sweep(name, new)
                return True
            return False
        finally:
            if new_keys and not unresolved:
                self._delete_quietly(new_keys)

    def _sweep(self, name: str, manifest: dict):
        """Delete this index's segments that `manifest` doesn't reference and
        that are older than ORPHAN_GRACE_S (see the constants)."""
        referenced = {e["key"] for e in manifest["segments"]}
        cutoff = datetime.now(UTC).timestamp() - ORPHAN_GRACE_S
        orphans = [
            obj.object_name
            for obj in self._client.list_objects(self._bucket, prefix=self._segdir(name), recursive=True)
            if obj.object_name not in referenced
            and obj.last_modified is not None
            and obj.last_modified.timestamp() < cutoff
        ]
        # Graphs of earlier lives of the index (deleted by a process that
        # died before cleaning up): never loaded again.
        current = self._graph_key(name, manifest["incarnation"])
        orphans += [
            obj.object_name
            for obj in self._client.list_objects(self._bucket, prefix=f"{self._prefix}{GRAPH_PREFIX}{name}/")
            if obj.object_name != current
            and obj.last_modified is not None
            and obj.last_modified.timestamp() < cutoff
        ]
        self._delete_quietly(orphans)

    # -- indexes --------------------------------------------------------------

    def list_indexes(self) -> list[str]:
        names = {self._default} if self._default else set()
        prefix = self._prefix + INDEX_PREFIX
        for obj in self._client.list_objects(self._bucket, prefix=prefix):
            for suffix in (MANIFEST_SUFFIX, LEGACY_V3_SUFFIX):
                if obj.object_name.endswith(suffix):
                    names.add(obj.object_name[len(prefix): -len(suffix)])
        return sorted(names)

    def create_index(
        self,
        name: str,
        dim: int | None = None,
        metric: str = "cosine",
        config=None,
        search: dict | None = None,
        model: str | None = None,
    ) -> None:
        """Create an empty index. `dim` defaults to the embedder's.

        `metric` ("cosine" or "euclidean") and `config` (any JSON, returned by
        `index_info`) matter to raw-vector indexes; text indexes are cosine.
        `search` is {"mode": "exact"} (the default) or {"mode": "approximate",
        and optionally "m", "ef_construction", "ef_search"}: see
        vectorstore.vectors. It's fixed for the index's lifetime, as is a
        text index's embedding `model` (a name in vectorstore.embedding.MODELS;
        default: the default model), which is loaded here, so a model this
        server can't run fails now (ModelUnavailableError), not on first use.
        """
        self._check_name(name)
        if metric not in ("cosine", "euclidean"):
            raise ValueError("metric must be 'cosine' or 'euclidean'")
        search = dict(search or {})
        search = search_config(search.pop("mode", None), **search)
        if self._raw:
            if model is not None:
                raise ValueError("indexes of caller-given vectors have no embedding model")
            if not dim:
                raise ValueError("an index of caller-given vectors needs its dimension")
        else:
            model = model or self._default_model
            model_spec(model, self._models)
            dim = dim or self._embedding_dim(model)
        if name == self._default or self._etag(self._v3key(name)) is not None:
            raise IndexAlreadyExistsError(name)
        if not self._raw and name in self._alias_map(fresh=True):
            raise NameTakenError(f"{name!r} is an alias; pick another name for the index")
        with self._lock:
            try:
                self._create(name, dim, [], metric, config, search, model)
            except _WriteConflict:
                raise IndexAlreadyExistsError(name) from None

    def index_info(self, name: str) -> dict:
        """{"dim", "metric", "created" (unix time), "config"}; IndexNotFoundError if absent."""
        self._check_name(name)
        if name == self._default:
            with self._lock:
                self._ensure(name)  # create it on first use, like every other read
        got = self._read_manifest(name)  # just the manifest: no need to load the index
        if got is None:
            raise IndexNotFoundError(name)
        m = got[0]
        return {
            "dim": m["dim"],
            "metric": m.get("metric", "cosine"),
            "created": m.get("created", 0.0),
            "config": m.get("config", {}),
            "search": m.get("search") or search_config(),
            "model": None if m.get("raw") else m.get("model") or DEFAULT_MODEL,
        }

    def update_config(self, name: str, change) -> dict:
        """Apply `change(config) -> new config` to index `name`'s config, by
        compare-and-swap on its manifest (retrying if another writer got
        there first, with `change` applied to the newer config). Returns the
        new config. Writers and compaction CAS the manifest too, so a config
        change and a concurrent write can't overwrite each other."""
        self._check_name(name)
        mkey = self._mkey(name)
        for attempt in range(INDEX_WRITE_ATTEMPTS):
            with self._lock:
                cached = self._ensure(name, stale=attempt > 0)
                manifest = cached.manifest
                config = change(json.loads(json.dumps(manifest.get("config", {}))))  # change a copy
                new = {**manifest, "config": config}
                try:
                    etag = self._put_conditional(mkey, _encode_manifest(new), if_match=cached.etag)
                except _WriteConflict:
                    time.sleep(random.uniform(0, INDEX_WRITE_BACKOFF_CAP_S))
                    continue
                self._cache_put(name, _Cached(etag, new, cached.state, cached.applied))
                return config
        raise IndexWriteConflictError(f"index {name!r} kept changing; retry the update")

    def delete_index(self, name: str) -> None:
        """Delete a named index and its segments.

        The legacy v3 object goes first, so a concurrent reader can't
        migrate the index back from it once the manifest is gone.
        """
        self._check_name(name)
        if name == self._default:
            raise ValueError("the default index can't be deleted")
        if not self._raw:
            aliases = self._alias_map(fresh=True)
            if name in aliases:
                raise NameTakenError(f"{name!r} is an alias of {aliases[name]!r}; delete the alias, not the index")
            pointing = sorted(a for a, target in aliases.items() if target == name)
            if pointing:
                raise NameTakenError(f"aliases {', '.join(map(repr, pointing))} point to {name!r}; "
                                     "move or delete them first")
        with self._lock:
            had_v3 = self._etag(self._v3key(name)) is not None
            if had_v3:
                self._delete_object(self._v3key(name))
            got = self._read_manifest(name)
            if got is None and not had_v3:
                raise IndexNotFoundError(name)
            self._cache_drop(name)
            if got is None:
                return
            self._delete_object(self._mkey(name))
            # Only this incarnation's segments: a newer index of the same
            # name, created since, has its own prefix.
            prefix = self._segdir(name, got[0]["incarnation"])
            self._delete_quietly(
                [o.object_name for o in self._client.list_objects(self._bucket, prefix=prefix, recursive=True)]
                + [self._graph_key(name, got[0]["incarnation"])]
            )

    def reindex(
        self,
        source: str,
        target: str,
        model: str | None = None,
        search: dict | None = None,
        alias: str | None = None,
        batch_size: int = REINDEX_BATCH,
        progress=None,
    ) -> dict:
        """Copy text index `source` (or the index an alias names) into a new
        index `target`, embedding every document again: with `model` and
        `search` (see `create_index`; default: the source's). To move to a
        new model, or a new search or precision setting, without downtime.

        Writes to the source during the copy aren't lost: after the copy,
        documents added, changed or deleted since are copied again, until a
        pass finds nothing new (at most REINDEX_ROUNDS passes). Then, with
        `alias`, the alias is pointed at `target`, so clients using it move
        over at once. A source that never stops changing raises
        IndexWriteConflictError, leaving `target` a near copy and the alias
        where it was.

        `progress(copied, total)` is called after each batch. Returns
        {"source", "target", "documents", "passes", "seconds", "alias"}.
        """
        if self._raw:
            raise ValueError("only text indexes can be reindexed")
        source = self._resolve(source)
        if alias is not None:
            self._check_name(alias)
            if alias == self._default or self._read_manifest(alias) is not None:
                raise NameTakenError(f"{alias!r} is an index; an alias needs a name of its own")
        info = self.index_info(source)
        self.create_index(target, search=search if search is not None else info["search"], model=model or info["model"])
        started = time.perf_counter()
        copied: dict[str, tuple[str, dict]] = {}
        for passes in range(1, REINDEX_ROUNDS + 1):
            with self._lock:
                docs = self._ensure(source).state.docs.values()
                snapshot = {d["doc_id"]: (d["text"], d["metadata"]) for d in docs}
            todo = [d for d, v in snapshot.items() if copied.get(d) != v]
            gone = [d for d in copied if d not in snapshot]
            if not todo and not gone:
                break
            for i in range(0, len(todo), batch_size):
                part = todo[i: i + batch_size]
                self.add_documents([(d, snapshot[d][0], _copy_metadata(snapshot[d][1]),
                                     snapshot[d][1].get(EXPIRES_KEY)) for d in part], index=target)
                copied.update((d, snapshot[d]) for d in part)
                if progress is not None:
                    progress(len(copied), len(snapshot))
            if gone:
                with self._lock:
                    self._commit(target, [(None, d, None, None, None, None) for d in gone], lambda state: True)
                self._after_write(target)
                for d in gone:
                    del copied[d]
        else:
            raise IndexWriteConflictError(
                f"index {source!r} kept changing during {REINDEX_ROUNDS} passes; {target!r} is a near copy"
                + (f", and {alias!r} wasn't moved" if alias else ""))
        if alias is not None:
            self.set_alias(alias, target)
        seconds = round(time.perf_counter() - started, 3)
        logger.info("index reindexed", extra={"source": source, "target": target, "documents": len(copied),
                                              "passes": passes, "seconds": seconds, "alias": alias})
        return {"source": source, "target": target, "documents": len(copied), "passes": passes, "seconds": seconds,
                "alias": alias}

    def compact(self, index: str = DEFAULT_INDEX) -> dict:
        """Merge all of an index's segments, dropping overwritten and deleted
        records, and delete orphaned segments. Returns `index_stats` after."""
        index = self._resolve(index)
        with self._lock:
            self._ensure(index)
        self._compact_timed(index, full=True)
        return self.index_stats(index)

    def index_stats(self, index: str = DEFAULT_INDEX) -> dict:
        """{"documents", "vectors", "segments", "bytes", "search", "precision",
        "graph_ready"} (vectors: one per chunk; bytes: all segments, live or
        not; search: "exact" or "approximate"; precision: how the vectors are
        held in memory, "float32", "float16" or "int8"; graph_ready: whether
        an approximate index's graph is built, so searches use it, or still
        exact)."""
        index = self._resolve(index)
        with self._lock:
            cached = self._ensure(index)
            entries = cached.manifest["segments"]
            return {
                "documents": len(cached.state.docs),
                "vectors": cached.state.vectors.ntotal,
                "segments": len(entries),
                "bytes": sum(e["bytes"] for e in entries),
                "search": cached.state.vectors.mode,
                "precision": cached.state.vectors.kind,
                "graph_ready": getattr(cached.state.vectors, "has_graph", False),
            }

    # -- raw vectors (the S3 Vectors API) -------------------------------------
    # Keys are opaque strings (validated by the caller); metadata is stored
    # as given (the caller validates it against its own limits).

    def put_vectors(self, index: str, items) -> int:
        """Add or overwrite [(key, vector, metadata)] as one write; the last
        occurrence of a repeated key wins. Raises ValueError for a vector of
        the wrong dimension, with NaN/infinity, or all zero on a cosine index."""
        index = self._resolve(index)
        batch: dict[str, tuple[np.ndarray, dict]] = {}
        for key, vector, metadata in items:
            if not isinstance(key, str) or not key:
                raise ValueError("vector keys must be non-empty strings")
            require_unicode(key, "a vector key")
            batch[key] = (np.asarray(vector, dtype=np.float32).reshape(-1), metadata or {})
        if not batch:
            return 0
        keys = list(batch)
        dims = {v.shape[0] for v, _ in batch.values()}
        vecs = np.vstack([batch[k][0] for k in keys]) if len(dims) == 1 else None
        if vecs is not None and not np.isfinite(vecs).all():
            raise ValueError("vector data must be finite (no NaN or infinity)")
        records = [(None, k, "", batch[k][1], (vecs, i), None) for i, k in enumerate(keys)] if vecs is not None else []
        ids = [object_key_id(k) for k in keys]

        def check(state: _IndexState) -> bool:
            if vecs is None or vecs.shape[1] != state.dim:
                raise ValueError(f"vectors must have the index's dimension, {state.dim}; got {sorted(dims)}")
            if state.metric == "cosine" and not row_norms(vecs).all():
                raise ValueError("an all-zero vector has no direction; it can't be stored in a cosine index")
            for key, kid in zip(keys, ids):
                clash = _collision(state, key, kid)
                if clash is not None:
                    raise ValueError(f"key {key!r} collides with {clash!r}; use another key")
            return True

        with self._lock:
            self._commit(index, records, check)
        self._after_write(index)
        return len(keys)

    def get_vectors(self, index: str, keys) -> list[dict]:
        """[{"key", "vector", "metadata"}] for the keys that exist, in request order."""
        index = self._resolve(index)
        with self._lock:
            state = self._ensure(index).state
            out = []
            for key in keys:
                kid = state.by_id.get(key)
                if kid is not None:
                    doc = state.docs[kid]
                    out.append({"key": key, "vector": doc.get("vector"), "metadata": _copy_metadata(doc["metadata"])})
            return out

    def list_vectors(self, index: str, after: str | None, limit: int, segment: tuple[int, int] = (1, 0)):
        """Up to `limit` vectors with keys > `after`, in key order, restricted to
        those where hash(key) % segment[0] == segment[1] (for parallel
        listing). Returns (vectors, last_key_or_None_if_done)."""
        index = self._resolve(index)
        count, part = segment
        with self._lock:
            state = self._ensure(index).state
            keys = sorted(k for k in state.by_id if (after is None or k > after) and (count == 1 or state.by_id[k] % count == part))
            page = keys[:limit]
            out = [
                {"key": k, "vector": doc.get("vector"), "metadata": _copy_metadata(doc["metadata"])}
                for k in page
                for doc in (state.docs[state.by_id[k]],)
            ]
        return out, (page[-1] if len(keys) > limit else None)

    def delete_vectors(self, index: str, keys) -> None:
        """Delete these keys; ones that don't exist are ignored."""
        index = self._resolve(index)
        keys = list(dict.fromkeys(keys))
        if not keys:
            return
        with self._lock:
            self._commit(index, [(None, k, None, None, None, None) for k in keys], lambda state: any(k in state.by_id for k in keys))
        self._after_write(index)

    def query_vectors(
        self,
        index: str,
        vector,
        top_k: int,
        filter: dict | None = None,
        exact: bool = False,
        texts: list[tuple[str, str]] | None = None,
    ) -> tuple[str, list[dict]]:
        """(metric, [{"key", "distance", "metadata"}]) for the top_k closest
        vectors, closest first: exact, unless the index searches
        approximately and `exact` isn't set. Distance is 1 - cosine
        similarity for "cosine", plain Euclidean distance for "euclidean".

        With `texts` ([(metadata key, query text)]), a full-text search of
        those metadata keys (BM25, see vectorstore.fulltext): ranked by the
        BM25 scores summed, or, if `vector` is given too (it may be None),
        a hybrid search ranked by Reciprocal Rank Fusion. Each match then
        also has "scores": {"bm25": {key: score} for the keys it matched,
        and for a hybrid search "fused"}, and its "distance" only if the
        vector search found it.
        """
        index = self._resolve(index)
        q = None
        if vector is not None:
            q = np.asarray(vector, dtype=np.float32).reshape(1, -1)
            if not np.isfinite(q).all():
                raise ValueError("query vector must be finite (no NaN or infinity)")
        elif not texts:
            raise ValueError("a query needs a vector, texts, or both")
        if filter:
            validate_filter(filter)
        with self._lock:
            state = self._ensure(index).state
            if q is not None:
                if q.shape[1] != state.dim:
                    raise ValueError(f"query vector must have the index's dimension, {state.dim}; got {q.shape[1]}")
                if state.metric == "cosine":
                    if not row_norms(q).all():
                        raise ValueError("an all-zero query vector has no direction for cosine distance")
                    q = unit_rows(q)
            if texts:
                found = state.ranked(q, list(texts), top_k, filter, exact)
            else:
                found = [(doc, chunk, {"distance": d}) for d, doc, chunk in state.search(q, top_k, filter, exact)]
            out = []
            for doc, _, scores in found:
                hit = {"key": doc["doc_id"], "metadata": _copy_metadata(doc["metadata"])}
                d = scores["distance"]
                if d is not None:
                    hit["distance"] = d / 2.0 if state.metric == "cosine" else float(np.sqrt(max(d, 0.0)))
                if texts:
                    hit["scores"] = {"bm25": scores["bm25"]}
                    if scores["fused"] is not None:
                        hit["scores"]["fused"] = scores["fused"]
                out.append(hit)
            return state.metric, out

    # -- documents ------------------------------------------------------------

    def add_document(self, doc_id: str, text: str, metadata: dict | None = None, index: str = DEFAULT_INDEX,
                     expires_at: float | None = None):
        """Add a new document, or replace the text, metadata and vector of an
        existing one. `expires_at` (unix seconds; see parse_expiry) deletes
        it then."""
        self.add_documents([(doc_id, text, metadata, expires_at)], index=index)

    def add_documents(self, docs, index: str = DEFAULT_INDEX) -> int:
        """Add or replace many documents with one embed call and one index write.

        `docs` is an iterable of (doc_id, text), (doc_id, text, metadata) or
        (doc_id, text, metadata, expires_at). A document with an expiry
        (unix seconds) is gone once it passes: every worker stops returning
        it then, and compaction removes it from storage. Replacing it
        without one makes it permanent again.
        Everything is validated before anything is written, so one bad
        document rejects the whole batch. If a doc_id appears more than once,
        the last occurrence wins. Returns the number of distinct documents
        written.
        """
        index = self._resolve(index)
        batch: dict[str, tuple[str, dict]] = {}
        for doc in docs:
            doc_id, text, metadata, expires_at = (*doc, None, None, None)[:4]
            validate_doc_id(doc_id)
            if not isinstance(text, str):
                raise ValueError(f"text for {doc_id!r} must be a string")  # noqa: TRY004 -- API maps ValueError to 400
            require_unicode(text, f"text for {doc_id!r}")
            metadata = validate_metadata(metadata)
            if expires_at is not None:
                if isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)) or not (
                    0 < expires_at < 1e11
                ):
                    raise ValueError(f"expires_at for {doc_id!r} must be unix seconds")
                metadata[EXPIRES_KEY] = float(expires_at)
            batch[doc_id] = (text, metadata)
        if not batch:
            return 0
        doc_ids = list(batch)
        model = self._index_model(index)
        spans = {d: self._chunk_spans(batch[d][0], model) for d in doc_ids}
        pieces = [batch[d][0] if len(spans[d]) == 1 else batch[d][0][a:b] for d in doc_ids for a, b in spans[d]]
        vecs = self._embed_many(pieces, model)
        records, row = [], 0
        for d in doc_ids:
            chunked = [list(sp) for sp in spans[d]] if len(spans[d]) > 1 else None
            records.append((None, d, batch[d][0], batch[d][1], (vecs, row), chunked))
            row += len(spans[d])
        labels = [(d, chunk_label(d, i)) for d in doc_ids for i in range(len(spans[d]))]

        def check(state: _IndexState) -> bool:
            if state.model != model:  # deleted and re-created with another model meanwhile
                raise IndexWriteConflictError(f"index {index!r} was re-created with another model; retry the upload")
            if vecs.shape[1] != state.dim:
                raise ValueError(f"embedding dimension {vecs.shape[1]} doesn't match index {index!r} ({state.dim})")
            for doc_id, label in labels:
                clash = _collision(state, doc_id, label)
                if clash is not None:
                    raise ValueError(f"doc_id {doc_id!r} collides with {clash!r}; use another doc_id")
            return True

        with self._lock:
            self._commit(index, records, check)
        self._after_write(index)
        return len(doc_ids)

    def get_document(self, doc_id: str, index: str = DEFAULT_INDEX):
        """{"doc_id", "text", "metadata"}, or None if there's no such document."""
        index = self._resolve(index)
        with self._lock:
            state = self._ensure(index).state
            key = state.by_id.get(doc_id)
            return None if key is None else _public(state.docs[key])

    def list_documents(self, skip: int = 0, limit: int = 100, index: str = DEFAULT_INDEX):
        if skip < 0:
            raise ValueError("skip must not be negative")
        if not 0 <= limit <= MAX_PAGE_SIZE:
            raise ValueError(f"limit must be between 0 and {MAX_PAGE_SIZE}")
        index = self._resolve(index)
        with self._lock:
            state = self._ensure(index).state
            page = sorted(state.by_id)[skip: skip + limit]
            return [
                {"doc_id": d, "text_preview": doc["text"][:64], "metadata": _copy_metadata(doc["metadata"]),
                 **_expiry_out(doc["metadata"])}
                for d in page
                for doc in (state.docs[state.by_id[d]],)
            ]

    def delete_document(self, doc_id: str, index: str = DEFAULT_INDEX) -> bool:
        """Delete a document; False if it wasn't there.

        True once *any* attempt found the document: from then on its removal
        is guaranteed. (If another process deleted it concurrently, both
        report True, as idempotent deletes do.)
        """
        index = self._resolve(index)
        found = False

        def check(state: _IndexState) -> bool:
            nonlocal found
            present = doc_id in state.by_id
            found = found or present
            return present

        with self._lock:
            self._commit(index, [(None, doc_id, None, None, None, None)], check)
        self._after_write(index)
        return found

    def update_metadata(
        self, doc_id: str, metadata: dict, index: str = DEFAULT_INDEX, merge: bool = False
    ) -> dict | None:
        """Replace a document's metadata, keeping its text and vectors: nothing
        is embedded again. With `merge`, `metadata` is merged into the current
        metadata instead, and a key set to None removes it (JSON merge patch).
        Returns the new metadata, or None if there's no such document.

        Atomic like any write: if another writer changes the document between
        reading and committing, the update is redone on top of its version,
        so a merge never loses a concurrent change to other keys.
        """
        index = self._resolve(index)
        validate_doc_id(doc_id)
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be a JSON object")  # noqa: TRY004 -- API maps ValueError to 400
        if not merge:
            new_metadata = validate_metadata(metadata)
        for _ in range(INDEX_WRITE_ATTEMPTS):
            with self._lock:
                state = self._ensure(index).state
                key = state.by_id.get(doc_id)
                if key is None:
                    return None
                doc = state.docs[key]
                seen = (doc["text"], doc["metadata"], doc.get("spans"))
                if merge:
                    patched = _copy_metadata(doc["metadata"])
                    for k, v in metadata.items():
                        if v is None:
                            patched.pop(k, None)
                        else:
                            patched[k] = v
                    new_metadata = validate_metadata(patched)
                expiry = doc["metadata"].get(EXPIRES_KEY)  # kept: it isn't metadata to callers
                if expiry is not None:
                    new_metadata = {**new_metadata, EXPIRES_KEY: expiry}
                model = state.model
                vectors = None
                if state.raw:
                    vectors = doc["vector"].reshape(1, -1)  # the vector as given, not its unit-length copy
                elif state.vectors.lossless:
                    vectors = state.vectors.get(np.array([key, *doc.get("labels", ())], dtype=np.int64))
            if vectors is None:
                # Held compressed: what's in memory isn't the vector as stored,
                # and writing it back would lose precision for good. Embed the
                # text again instead (outside the lock; `check` sees to it
                # that the document hasn't changed meanwhile).
                text, spans = seen[0], seen[2] or [(0, len(seen[0]))]
                vectors = self._embed_many([text[a:b] for a, b in spans], model)
            record = (None, doc_id, seen[0], new_metadata, (vectors, 0), seen[2])

            def check(state: _IndexState, seen=seen, model=model) -> bool:
                current = state.docs.get(state.by_id.get(doc_id, -1))
                if current is None or (current["text"], current["metadata"], current.get("spans")) != seen:
                    raise _DocumentChanged
                if state.model != model:
                    raise _DocumentChanged  # the index was re-created meanwhile
                return True

            with self._lock:
                try:
                    self._commit(index, [record], check)
                except _DocumentChanged:
                    continue  # read it again and redo the update on the new version
            self._after_write(index)
            return _copy_metadata(new_metadata)
        raise IndexWriteConflictError(f"document {doc_id!r} kept changing; retry the update")

    def delete_where(self, filter: dict, index: str = DEFAULT_INDEX) -> int:
        """Delete every document whose metadata matches `filter`, as one
        write. Returns how many were deleted. A document changed by another
        writer meanwhile is deleted only if its new version still matches.
        An empty filter is refused: delete the index instead."""
        index = self._resolve(index)
        if not filter:
            raise ValueError("delete by filter needs a non-empty filter (to delete everything, delete the index)")
        validate_filter(filter)
        for _ in range(INDEX_WRITE_ATTEMPTS):
            with self._lock:
                state = self._ensure(index).state
                keys = state.matching(filter)
                doc_ids = [state.docs[k]["doc_id"] for k in keys]
                if not doc_ids:
                    return 0
                expected = set(keys)

                def check(state: _IndexState, expected=expected) -> bool:
                    if state.matching(filter) != expected:
                        raise _DocumentChanged
                    return True

                try:
                    self._commit(index, [(None, d, None, None, None, None) for d in doc_ids], check)
                except _DocumentChanged:
                    continue
            self._after_write(index)
            return len(doc_ids)
        raise IndexWriteConflictError("the matching documents kept changing; retry the delete")

    def search(self, query: str | None, top_k: int = 5, index: str = DEFAULT_INDEX, **options) -> list[str]:
        """doc_ids of the top_k best matching documents, best first (see
        `search_with_scores` for the options)."""
        return [r["doc_id"] for r in self.search_with_scores(query, top_k, index=index, **options)]

    def search_with_scores(
        self,
        query: str | None,
        top_k: int = 5,
        index: str = DEFAULT_INDEX,
        filter: dict | None = None,
        passages: bool = False,
        exact: bool = False,
        mode: str = "vector",
        rerank: bool | str = False,
        min_score: float | None = None,
        offset: int = 0,
        like: str | None = None,
        group_by: str | None = None,
        group_size: int = 1,
        diversify: bool | float = False,
    ) -> list[dict]:
        """Top_k matches as [{"doc_id", "score", "metadata"}], best first.

        `offset` skips that many of the best matches first, for paging
        (offset + top_k at most MAX_TOP_K). `min_score` drops matches
        scoring below it (on the final score: after re-ranking, the
        reranker's), so fewer than top_k can come back.

        `mode` is how documents are matched:

        - "vector" (the default): by meaning, comparing the query's
          embedding with the documents'. `score` is cosine similarity (-1..1,
          higher is closer): vectors are unit-normalised, so it is 1 - d/2
          from FAISS's squared L2 distance d. On an exact index (the
          default) these are the true top_k; on an approximate one, almost
          always the same, unless `exact` asks for a full comparison (see
          vectorstore.vectors).
        - "keyword": by the query's words, ranked by BM25 (see
          vectorstore.fulltext). `score` is the BM25 score (0 and up).
          Documents sharing no word with the query don't match.
        - "hybrid": both, fused by Reciprocal Rank Fusion. `score` is the
          fused score, and "scores" has the parts: "vector" (cosine
          similarity) if the vector search found the document, "keyword"
          (BM25) if it shares words with the query.

        `like` (a doc_id) searches for documents like that one, by its
        stored vector (a chunked document's: the mean of its chunks'), with
        no embedding; it isn't among the results. With a `query` too, the
        vector searched with is their sum (normalised): like this document,
        about that. `query` may be None only with `like`, in vector mode.

        `rerank` (True, or a reranker's name; see vectorstore.rerank)
        re-orders the best S3VAH_RERANK_CANDIDATES matches (default 50; or top_k, if more)
        with a cross-encoder, reading the query and each match's passage
        together. `score` is then its relevance (0..1), and "scores" also
        has the score the match was found with, under the mode's name
        ("vector", "keyword" or "fused"), and "rerank".

        `group_by` (a metadata key) keeps at most `group_size` matches
        (default 1) per value of that key, the best ones: say, one chunk per
        source file. Documents without the key are each a group of their
        own. Up to GROUP_SCAN_LIMIT of the best matches are looked at, so
        fewer than top_k can come back.

        `diversify` (True, or a weight from 0 to 1; True is
        DEFAULT_DIVERSITY) re-orders the matches with Maximal Marginal
        Relevance: each next result is the one best balancing its score
        against how similar its vector is to the results before it, so
        near-duplicates sink. It picks among at least DIVERSIFY_CANDIDATES
        of the best matches, and doesn't change the scores, so the results
        aren't sorted by score. Runs after grouping and re-ranking.

        `filter` (see vectorstore.filters) restricts the search to documents
        whose metadata matches. A long document is split into chunks, and
        scores as its closest chunk; with `passages`, each match also has
        "passage" (that chunk's text, or the whole text of an unchunked
        document) and "span" ([start, end), its characters in the text). A
        keyword match's passage is the chunk with most of the query's words.
        """
        if not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}")
        index = self._resolve(index)
        if filter:
            validate_filter(filter)
        return self.search_many([{"query": query, "top_k": top_k, "filter": filter, "passages": passages,
                                   "exact": exact, "mode": mode, "rerank": rerank, "min_score": min_score,
                                   "offset": offset, "like": like, "group_by": group_by, "group_size": group_size,
                                   "diversify": diversify}], index=index)[0]

    def search_many(self, queries: list[dict], index: str = DEFAULT_INDEX) -> list[list[dict]]:
        """Several searches of one index at once: each of `queries` is
        {"query", and optionally "top_k", "filter", "passages", "exact",
        "mode", "rerank", "min_score", "offset", "like", "group_by",
        "group_size", "diversify"}, as `search_with_scores` takes them.
        Returns each one's results, in order. Faster than one by one: the
        queries are embedded in one call. Everything is validated first, so
        one bad query fails them all."""
        index = self._resolve(index)
        if not 1 <= len(queries) <= MAX_BATCH_QUERIES:
            raise ValueError(f"a batch takes 1 to {MAX_BATCH_QUERIES} queries")
        reqs = [_search_request(i, q) for i, q in enumerate(queries)]
        embedded = [i for i, r in enumerate(reqs) if r["mode"] != "keyword" and r["text"] is not None]
        model = self._index_model(index)

        def embed(model):
            vecs = self._embed_many([reqs[i]["text"] for i in embedded], model, queries=True) if embedded else None
            return {i: vecs[n] for n, i in enumerate(embedded)}

        vectors = embed(model)
        with self._lock:
            state = self._ensure(index).state
        if embedded and state.model != model:  # re-created with another model since: embed again, once
            model = state.model
            vectors = embed(model)
        with self._lock:
            state = self._ensure(index).state
            if embedded and state.model != model:
                raise IndexWriteConflictError(f"index {index!r} keeps being re-created; retry the search")
            out = [self._candidates(state, r, vectors.get(i)) for i, r in enumerate(reqs)]
        # Re-ranking reads every candidate with the query: tens of
        # milliseconds, so outside the lock.
        for r, hits in zip(reqs, out):
            wanted = r["offset"] + r["top_k"]
            if r["rerank"]:
                hits[:] = self._rerank(r["rerank"], r["text"], hits, r["mode"],
                                       len(hits) if r["diversity"] else wanted)
            if r["diversity"]:
                hits[:] = _diversified(hits, wanted, r["diversity"])
            del hits[: r["offset"]]
            del hits[r["top_k"]:]
            if r["min_score"] is not None:
                hits[:] = [h for h in hits if h["score"] >= r["min_score"]]
            for hit in hits:
                hit.pop("_vector", None)
                if r["rerank"] and not r["passages"]:
                    del hit["passage"], hit["span"]
        return out

    def _candidates(self, state: "_IndexState", r: dict, qv: np.ndarray | None) -> list[dict]:
        """One validated search request's matches (see `search_many`), best
        first: as many as re-ranking, grouping and diversifying need, grouped
        already. Under the lock."""
        mode = r["mode"]
        if r["like"] is not None:
            lv = state.like_vector(r["like"])
            if qv is not None:
                both = qv + lv
                norm = float(np.linalg.norm(both))
                lv = (both / norm).astype(np.float32) if norm else lv
            qv = lv
        need = r["offset"] + r["top_k"]
        if r["diversity"]:
            need = min(max(need, 3 * need, DIVERSIFY_CANDIDATES), max(need, DIVERSIFY_MAX_CANDIDATES))
        if r["rerank"]:
            need = max(need, self._rerank_candidates)
        extra = 1 if r["like"] is not None else 0  # the like document itself, left out

        def find(k: int) -> tuple[list, bool]:
            if mode == "vector":
                found = [(doc, chunk, {"distance": d}) for d, doc, chunk in
                         state.search(qv[None, :], k + extra, r["filter"], r["exact"])]
            else:
                found = state.ranked(qv[None, :] if mode == "hybrid" else None, [(None, r["text"])], k + extra,
                                     r["filter"], r["exact"])
            exhausted = len(found) < k + extra
            if extra:
                found = [f for f in found if f[0]["doc_id"] != r["like"]][:k]
            return found, exhausted

        if r["group_by"] is None:
            found, _ = find(need)
        else:
            k = min(4 * need, GROUP_SCAN_LIMIT)
            while True:
                found, exhausted = find(k)
                found = _grouped(found, r["group_by"], r["group_size"])
                if len(found) >= need or exhausted or k >= GROUP_SCAN_LIMIT:
                    break
                k = min(2 * k, GROUP_SCAN_LIMIT)
            del found[need:]
        vecs = state.chunk_vectors([(doc, chunk) for doc, chunk, _ in found]) if r["diversity"] else None
        hits = []
        for n, (doc, chunk, scores) in enumerate(found):
            hit = {"doc_id": doc["doc_id"], "score": _text_score(mode, scores),
                   "metadata": _copy_metadata(doc["metadata"])}
            if mode == "hybrid":
                hit["scores"] = {}
                if scores["distance"] is not None:
                    hit["scores"]["vector"] = float(1.0 - scores["distance"] / 2.0)
                if scores["text"] is not None:
                    hit["scores"]["keyword"] = float(scores["text"])
            if r["passages"] or r["rerank"]:
                start, end = doc["spans"][chunk] if "spans" in doc else (0, len(doc["text"]))
                hit["passage"] = doc["text"][start:end]
                hit["span"] = [start, end]
            if vecs is not None:
                hit["_vector"] = vecs[n]
            hits.append(hit)
        return hits

    def _rerank(self, name: str, query: str, hits: list[dict], mode: str, top_k: int) -> list[dict]:
        if not hits:
            return hits
        reranker = self._reranker(name)
        started = time.perf_counter()
        relevance = reranker.score(query, [h["passage"] for h in hits])
        metrics.rerank_duration.labels(name).observe(time.perf_counter() - started)
        found_by = {"vector": "vector", "keyword": "keyword", "hybrid": "fused"}[mode]
        for hit, rel in zip(hits, relevance.tolist()):
            hit["scores"] = {**hit.get("scores", {}), found_by: hit["score"], "rerank": rel}
            hit["score"] = rel
        order = sorted(range(len(hits)), key=lambda j: -hits[j]["score"])  # stable: ties keep the search's order
        return [hits[j] for j in order[:top_k]]

    def facets(self, fields: list[str], index: str = DEFAULT_INDEX, filter: dict | None = None,
               limit: int = 10) -> dict:
        """The most common values of each metadata field in `fields`, among
        the documents matching `filter` (default: all): {"documents": how
        many matched, "facets": {field: [{"value", "count"}], most documents
        first}}. A list counts each of its elements; `limit` values per
        field (1 to MAX_FACET_VALUES)."""
        if not isinstance(fields, list) or not 1 <= len(fields) <= MAX_FACET_FIELDS:
            raise ValueError(f"fields must be a list of 1 to {MAX_FACET_FIELDS} metadata keys")
        for f in fields:
            if not isinstance(f, str) or not f or f.startswith("$"):
                raise ValueError(f"field {f!r} isn't a metadata key")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_FACET_VALUES:
            raise ValueError(f"limit must be between 1 and {MAX_FACET_VALUES}")
        if filter:
            validate_filter(filter)
        index = self._resolve(index)
        with self._lock:
            state = self._ensure(index).state
            allowed = state.matching(filter) if filter else None
            fi = state.filter_index()
            counts = {f: fi.counts(f, allowed, limit) for f in dict.fromkeys(fields)}
            state._count_filter_bytes()
            return {
                "documents": len(state.docs) if allowed is None else len(allowed),
                "facets": {f: [{"value": v, "count": n} for v, n in c] for f, c in counts.items()},
            }

    def count_documents(self, index: str = DEFAULT_INDEX) -> int:
        index = self._resolve(index)
        with self._lock:
            return len(self._ensure(index).state.docs)

    def models(self) -> dict:
        """{name: spec} of the embedding models text indexes can be created
        with: vectorstore.embedding.ModelSpec, or RemoteModelSpec for a remote one."""
        return dict(self._models)

    @property
    def default_model(self) -> str:
        """The model new text indexes use when created without one."""
        return self._default_model

    def embedding_model_name(self, index: str = DEFAULT_INDEX) -> str:
        """The embedding model text index `index` was created with."""
        index = self._resolve(index)
        return self._index_model(index)


_gc_pause_lock = threading.Lock()
_gc_pauses = 0


@contextlib.contextmanager
def _gc_paused():
    """Pause the cyclic GC while building a large index in memory.

    A rebuild allocates a few objects per document (records, dicts) and no
    reference cycles; without this the collector repeatedly walks them all,
    which made loading a 50k-doc index ~40% slower. Counted, so concurrent
    rebuilds don't re-enable it early, and only re-enabled if it was on.
    """
    global _gc_pauses
    with _gc_pause_lock:
        if _gc_pauses == 0:
            _gc_paused.was_enabled = gc.isenabled()
            gc.disable()
        _gc_pauses += 1
    try:
        yield
    finally:
        with _gc_pause_lock:
            _gc_pauses -= 1
            if _gc_pauses == 0 and _gc_paused.was_enabled:
                gc.enable()


def _find_run(keys: list[str], run: list[str]) -> int | None:
    """Position of `run` as a contiguous slice of `keys`, or None."""
    if not run or run[0] not in keys:
        return None
    pos = keys.index(run[0])
    return pos if keys[pos: pos + len(run)] == run else None


def _split_parts(records: list[tuple], dim: int) -> list[bytes]:
    """Encode records as segments of at most ~MAX_SEGMENT_BYTES each."""
    parts, current, size = [], [], 0
    for rec in records:
        rec_size = len(rec[1]) + len(rec[2] or "") + len(json.dumps(rec[3])) + (4 * dim + 16) * _vector_count(rec) + 16
        if current and size + rec_size > MAX_SEGMENT_BYTES:
            parts.append(_encode_segment(dim, current))
            current, size = [], 0
        current.append(rec)
        size += rec_size
    if current or not parts:
        parts.append(_encode_segment(dim, current))
    return parts


@_corrupt_on_error("v3 index")
def _decode_v3(blob: bytes, key: str) -> tuple[int, list[tuple]]:
    """(dim, records) from a v3 single-object index."""
    if not blob.startswith(LEGACY_V3_MAGIC):
        raise ValueError(f"{key} is not a recognised index blob")
    pos = len(LEGACY_V3_MAGIC)
    (header_len,) = struct.unpack_from(">Q", blob, pos)
    pos += 8
    header = json.loads(blob[pos: pos + header_len])
    index = faiss.deserialize_index(np.frombuffer(blob, dtype=np.uint8, offset=pos + header_len))
    if index.ntotal != len(header["docs"]):
        raise ValueError(f"{key} is corrupt: {index.ntotal} vectors but {len(header['docs'])} documents")
    dim = header["dim"]
    if not header["docs"]:
        return dim, []
    vectors = index.index.reconstruct_n(0, index.ntotal)
    row = {int(k): i for i, k in enumerate(faiss.vector_to_array(index.id_map))}
    return dim, [(None, d, t, m, (vectors, row[int(k)]), None) for k, d, t, m in header["docs"]]


def _collision(state: "_IndexState", doc_id: str, label: int) -> str | None:
    """The other document already using FAISS id `label`, if any (see
    `object_key_id`): writing `doc_id` would silently overwrite it."""
    doc = state.docs.get(label)
    if doc is None and label in state.owner:
        doc = state.docs[state.owner[label][0]]
    return None if doc is None or doc["doc_id"] == doc_id else doc["doc_id"]


def _search_request(i: int, q: dict) -> dict:
    """Search request `q` (the i-th of a batch; see VectorStore.search_many),
    validated, with every option filled in."""
    text, top_k, mode, like = q.get("query"), q.get("top_k", 5), q.get("mode") or "vector", q.get("like")
    if text is not None:
        if not isinstance(text, str):
            raise ValueError(f"query {i}: query must be a string")
        require_unicode(text, f"query {i}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}")
    if mode not in SEARCH_MODES:
        raise ValueError(f"query {i}: mode must be one of {list(SEARCH_MODES)}")
    if like is not None:
        if not isinstance(like, str) or not like:
            raise ValueError(f"query {i}: like must be a doc_id")
        if mode == "keyword":
            raise ValueError(f"query {i}: like searches by vector: use mode vector or hybrid")
    if text is None and (like is None or mode != "vector"):
        raise ValueError(f"query {i}: give a query" + (" (hybrid needs one, also with like)" if like else ", or like"))
    if q.get("filter"):
        validate_filter(q["filter"])
    rerank = q.get("rerank") or None
    if rerank is True:
        rerank = DEFAULT_RERANKER
    elif rerank is not None:
        if not isinstance(rerank, str):
            raise ValueError(f"query {i}: rerank must be true, false or a reranker's name")
        reranker_spec(rerank)
    if rerank is not None and text is None:
        raise ValueError(f"query {i}: rerank reads the query with each match: give a query")
    offset, min_score = q.get("offset") or 0, q.get("min_score")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError(f"query {i}: offset must be a whole number, 0 or more")
    if offset + top_k > MAX_TOP_K:
        raise ValueError(f"query {i}: offset + top_k must be at most {MAX_TOP_K}")
    if min_score is not None and (isinstance(min_score, bool) or not isinstance(min_score, (int, float))
                                  or not math.isfinite(min_score)):
        raise ValueError(f"query {i}: min_score must be a number")
    group_by, group_size = q.get("group_by") or None, q.get("group_size", 1)
    if group_by is not None and (not isinstance(group_by, str) or group_by.startswith("$")):
        raise ValueError(f"query {i}: group_by must be a metadata key")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or not 1 <= group_size <= MAX_GROUP_SIZE:
        raise ValueError(f"query {i}: group_size must be between 1 and {MAX_GROUP_SIZE}")
    diversify = q.get("diversify") or 0.0
    if diversify is True:
        diversify = DEFAULT_DIVERSITY
    elif isinstance(diversify, bool) or not isinstance(diversify, (int, float)) or not 0 <= diversify <= 1:
        raise ValueError(f"query {i}: diversify must be true, false or a weight from 0 to 1")
    return {"text": text, "top_k": top_k, "filter": q.get("filter") or None, "passages": bool(q.get("passages")),
            "exact": bool(q.get("exact")), "mode": mode, "rerank": rerank, "offset": offset, "min_score": min_score,
            "like": like, "group_by": group_by, "group_size": group_size, "diversity": float(diversify)}


def _group_key(metadata: dict, field: str, doc_id: str):
    """What `group_by` groups a document by: its value of `field`, or, without one, the document itself."""
    if field not in metadata:
        return ("doc", doc_id)
    return ("value", json.dumps(metadata[field], sort_keys=True))  # 1 and true apart; lists hashable


def _grouped(found: list[tuple], field: str, size: int) -> list[tuple]:
    """`found` [(doc, chunk, scores)], best first, keeping the best `size` of each group (see `_group_key`)."""
    counts: dict = {}
    out = []
    for item in found:
        doc = item[0]
        key = _group_key(doc["metadata"], field, doc["doc_id"])
        n = counts.get(key, 0)
        if n < size:
            counts[key] = n + 1
            out.append(item)
    return out


def _diversified(hits: list[dict], n: int, diversity: float) -> list[dict]:
    """The best `n` of `hits` (best first, each with its stored "_vector") by
    Maximal Marginal Relevance: each pick maximises (1 - diversity) x its
    score (scaled, see below) - diversity x its highest cosine
    similarity to the picks before it. Scores are divided by the largest
    (absolute) one: a cosine similarity or reranker score stays about what
    it is, comparable with the similarities, and BM25 and fused scores come
    to the same scale."""
    if len(hits) <= 1 or diversity == 0:
        return hits[:n]
    scores = np.array([h["score"] for h in hits], dtype=np.float64)
    top = float(np.abs(scores).max())
    relevance = scores / top if top > 0 else np.ones_like(scores)
    vecs = unit_rows(np.stack([h["_vector"] for h in hits]).astype(np.float32)).astype(np.float64)
    closest = np.full(len(hits), -1.0)  # each candidate's highest similarity to a pick so far
    picked = np.zeros(len(hits), dtype=bool)
    order = []
    for _ in range(min(n, len(hits))):
        value = np.where(picked, -np.inf, (1 - diversity) * relevance - diversity * closest)
        j = int(np.argmax(value))  # the first of equals: ties keep the search's order
        picked[j] = True
        order.append(j)
        closest = np.maximum(closest, vecs @ vecs[j])
    return [hits[j] for j in order]


def _text_score(mode: str, scores: dict) -> float:
    """A text API match's "score": cosine similarity, BM25, or the fused score."""
    if mode == "vector":
        return float(1.0 - scores["distance"] / 2.0)
    return float(scores["text"] if mode == "keyword" else scores["fused"])


def _field_text(text: str, metadata: dict, field: str | None) -> str:
    """A document's text in a full-text field: its text (None), or a metadata key's."""
    return text if field is None else metadata_text(metadata.get(field))


def _best_chunk(doc: dict, terms: list[str]) -> int:
    """The chunk of `doc` holding most of the query's distinct `terms` (the first, on a tie)."""
    spans = doc.get("spans")
    if not spans or not terms:
        return 0
    wanted = set(terms)
    counts = [len(wanted.intersection(analyze(doc["text"][a:b]))) for a, b in spans]
    return counts.index(max(counts))


def _copy_metadata(metadata: dict) -> dict:
    # Values are scalars or lists of scalars, so copying the lists makes
    # this a full copy: callers can't reach into the cached state. A
    # document's expiry isn't part of its metadata to callers.
    return {k: list(v) if isinstance(v, list) else v for k, v in metadata.items() if k != EXPIRES_KEY}


def _expiry_out(metadata: dict) -> dict:
    """{"expires_at": ISO 8601 UTC} for a document that expires, else {}."""
    at = metadata.get(EXPIRES_KEY)
    if at is None:
        return {}
    return {"expires_at": datetime.fromtimestamp(at, UTC).isoformat(timespec="seconds").replace("+00:00", "Z")}


def parse_expiry(expires_at=None, ttl_seconds=None, now: float | None = None) -> float | None:
    """A document's expiry as unix seconds, from `expires_at` (unix seconds,
    or an ISO 8601 time; without a zone, UTC) or `ttl_seconds` from now.
    ValueError for both, a time not in the future, or a malformed one."""
    if expires_at is None and ttl_seconds is None:
        return None
    if expires_at is not None and ttl_seconds is not None:
        raise ValueError("give expires_at or ttl_seconds, not both")
    now = time.time() if now is None else now
    if ttl_seconds is not None:
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be a positive number")
        return now + float(ttl_seconds)
    if isinstance(expires_at, str):
        try:
            when = datetime.fromisoformat(expires_at)
        except ValueError:
            raise ValueError(f"expires_at {expires_at!r} isn't an ISO 8601 time") from None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        at = when.timestamp()
    elif isinstance(expires_at, (int, float)) and not isinstance(expires_at, bool):
        at = float(expires_at)
    else:
        raise ValueError("expires_at must be unix seconds or an ISO 8601 time")  # noqa: TRY004 -- a 400
    if not at > now:
        raise ValueError("expires_at must be in the future")
    return at


def _public(doc: dict) -> dict:
    return {"doc_id": doc["doc_id"], "text": doc["text"], "metadata": _copy_metadata(doc["metadata"]),
            **_expiry_out(doc["metadata"])}


def _normalize_etag(etag: str | None) -> str:
    return (etag or "").strip('"')


def _require_etag(etag: str | None, key: str) -> str:
    # Index writes are conditional on the ETag a read returned. Without one
    # every write would be sent as `If-Match: ""` and fail forever, so fail
    # loudly here instead.
    normalized = _normalize_etag(etag)
    if not normalized:
        raise RuntimeError(f"object store returned no ETag for {key!r}")
    return normalized


def _chunk_overlap_from_env() -> int | None:
    """S3VAH_CHUNK_OVERLAP: tokens shared by consecutive chunks, or "off"."""
    raw = os.environ.get("S3VAH_CHUNK_OVERLAP", "").strip().lower()
    if not raw:
        return DEFAULT_CHUNK_OVERLAP
    if raw in ("off", "false", "none"):
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"S3VAH_CHUNK_OVERLAP must be a number of tokens or 'off', not {raw!r}") from None
    if value < 0:
        raise ValueError("S3VAH_CHUNK_OVERLAP must not be negative")
    return value


def _cache_budget_from_env() -> int | None:
    """S3VAH_CACHE_MB: memory for loaded indexes per process, in MiB; unset: no limit."""
    raw = os.environ.get("S3VAH_CACHE_MB", "").strip()
    if not raw:
        return None
    try:
        mb = float(raw)
    except ValueError:
        raise ValueError(f"S3VAH_CACHE_MB must be a number of MiB, not {raw!r}") from None
    if mb < 0:
        raise ValueError("S3VAH_CACHE_MB must not be negative")
    return int(mb * 1024 * 1024)


def client_from_env() -> Minio:
    """A MinIO client for MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY and MINIO_SECURE."""
    return Minio(
        os.environ["MINIO_ENDPOINT"],
        access_key=os.environ["MINIO_ACCESS_KEY"],
        secret_key=os.environ["MINIO_SECRET_KEY"],
        secure=os.environ.get("MINIO_SECURE", "false").lower() == "true",
    )


_store: VectorStore | None = None
_store_init_lock = threading.Lock()


def graph_save_from_env() -> bool:
    """S3VAH_GRAPH_SAVE: save approximate indexes' graphs (default: on)."""
    raw = os.environ.get("S3VAH_GRAPH_SAVE", "").strip().lower()
    if raw in ("", "on", "true", "1"):
        return True
    if raw in ("off", "false", "0"):
        return False
    raise ValueError(f"S3VAH_GRAPH_SAVE must be on or off, not {raw!r}")


def get_store() -> VectorStore:
    """Lazily build the process-wide VectorStore from env vars.

    Deferred to first use (rather than constructed at import time) so
    importing this module never requires a live MinIO connection or a
    model download -- both the app and tests can import it freely and only
    pay that cost when a store is actually needed.
    """
    global _store
    if _store is None:
        with _store_init_lock:
            if _store is None:
                client = client_from_env()
                # FAISS's OpenMP pool and ONNX Runtime's threads otherwise
                # contend for cores: a 0.05 ms search over 1,000 docs took
                # ~18 ms. A single-query flat search runs on one thread anyway.
                faiss.omp_set_num_threads(1)
                models = available_models()
                default_model = default_model_from_env(models)
                _store = VectorStore(
                    client,
                    # Loaded now, so the first request doesn't wait for it.
                    load_embedder(models[default_model]),
                    models=models,
                    default_model=default_model,
                    chunk_overlap=_chunk_overlap_from_env(),
                    cache=IndexCache(_cache_budget_from_env()),
                    graph_build=os.environ.get("S3VAH_GRAPH_BUILD", "").strip() or "background",
                )
    return _store
