"""Indexes holding their vectors compressed (precision float16 or int8):
recall, the switch to int8 once its ranges can be learnt, compressed graphs
and their saved form, memory estimates, and stored vectors never losing
precision (fake store, no MinIO)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main
from tests.fakes import FakeEmbedder, FakeMinioClient
from vectorstore import core
from vectorstore import vectors as vs
from vectorstore.core import GRAPH_PREFIX, VectorStore
from vectorstore.s3vectors import S3VectorsService

DIM = 32


def clustered(n, dim=DIM, seed=0, centers=30):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(centers, dim))
    x = c[rng.integers(0, centers, n)] + 0.5 * rng.normal(size=(n, dim))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def _recall(store, data, queries, k=10):
    exact = vs.FlatVectors(DIM)
    labels = np.arange(len(data), dtype=np.int64)
    exact.add(data, labels)
    total = 0
    for q in queries:
        want = set(exact.search(q[None, :], k)[1])
        total += len(want & set(store.search(q[None, :], k)[1]))
    return total / (k * len(queries))


@pytest.mark.parametrize(("precision", "least"), [("float16", 0.99), ("int8", 0.93)])
def test_compressed_exact_search_keeps_recall(precision, least):
    data, queries = clustered(4000), clustered(50, seed=1)
    flat = vs.FlatVectors(DIM, precision)
    flat.add(data, np.arange(len(data), dtype=np.int64))
    assert _recall(flat, data, queries) >= least
    assert flat.bytes_per_vector == {"float16": 2, "int8": 1}[precision] * DIM
    assert not flat.lossless


def test_int8_holds_float32_until_it_can_learn_its_ranges(monkeypatch):
    monkeypatch.setattr(vs, "INT8_TRAIN_VECTORS", 100)
    data = clustered(150)
    flat = vs.FlatVectors(DIM, "int8")
    flat.add(data[:99], np.arange(99, dtype=np.int64))
    assert flat._untrained and np.array_equal(flat.get(np.array([5])), data[5:6])  # still exact
    flat.add(data[99:], np.arange(99, 150, dtype=np.int64))
    assert not flat._untrained and flat.ntotal == 150
    assert np.abs(flat.get(np.array([5])) - data[5:6]).max() < 0.05  # now int8: close, not exact
    flat.remove(np.array([5, 6]))
    assert 5 not in flat.search(data[5:6], 3)[1]
    # Filtered search, both ways (gathering a few, and scanning with a selector).
    assert flat.search(data[10:11], 1, allowed={10, 11})[1] == [10]
    assert flat.search(data[10:11], 1, allowed=set(range(7, 150)))[1] == [10]


def test_bad_precisions_are_refused():
    with pytest.raises(ValueError, match="precision"):
        vs.search_config("exact", precision="int4")
    assert vs.search_config("exact", precision="float32") == {"mode": "exact"}  # the default isn't recorded
    assert vs.search_config("approximate", precision="int8")["precision"] == "int8"
    with pytest.raises(ValueError, match="precision"):
        vs.FlatVectors(DIM, "bf16")


@pytest.fixture
def small_graphs(monkeypatch):
    monkeypatch.setattr(vs, "MIN_GRAPH_VECTORS", 200)
    monkeypatch.setattr(vs, "INT8_TRAIN_VECTORS", 200)


@pytest.mark.parametrize("precision", ["float16", "int8"])
def test_compressed_graphs_build_compact_and_keep_recall(small_graphs, precision):
    data, queries = clustered(3000), clustered(40, seed=2)
    hnsw = vs.HnswVectors(DIM, precision=precision)
    labels = np.arange(len(data), dtype=np.int64)
    hnsw.add(data, labels)
    assert hnsw.has_graph and isinstance(hnsw._flat, vs.faiss.IndexScalarQuantizer)
    assert _recall(hnsw, data, queries) >= 0.9
    hnsw.remove(labels[:1500])  # past MAX_DEAD_FRACTION: compacted, rebuilt, still compressed
    assert hnsw._dead == 0 and hnsw.has_graph and isinstance(hnsw._flat, vs.faiss.IndexScalarQuantizer)
    found = hnsw.search(data[2000:2001], 5)[1]
    assert found[0] == 2000 and not set(found) & set(range(1500))
    assert hnsw.search(data[2000:2001], 5, exact=True)[1][0] == 2000


def _store(client, precision, **kwargs):
    kwargs.setdefault("graph_build", "inline")
    store = VectorStore(client, None, compaction="off", default_index=None, raw_vectors=True, **kwargs)
    if "idx" not in store.list_indexes():
        store.create_index("idx", DIM, "euclidean", search={"mode": "approximate", "precision": precision})
    return store


@pytest.mark.parametrize("precision", ["float16", "int8"])
def test_compressed_graphs_are_saved_smaller_and_reused(small_graphs, precision):
    data = clustered(2000)
    sizes = {}
    for p in ("float32", precision):
        client = FakeMinioClient()
        writer = _store(client, p)
        writer.put_vectors("idx", [(f"k{i}", data[i], {}) for i in range(len(data))])
        [key] = [k for k in client.objects[core.BUCKET] if k.startswith(GRAPH_PREFIX)]
        sizes[p] = len(client.objects[core.BUCKET][key])
    reader = _store(client, precision)
    hits = reader.query_vectors("idx", data[42], 3)[1]
    with reader._lock:
        state = reader._ensure("idx").state
    assert state.vectors.graph_builds == 0 and state.vectors.kind == precision  # started from the saved graph
    assert hits[0]["key"] == "k42"
    # At 32 dimensions the graph's links outweigh its vectors: compare the bytes the vectors saved.
    saved = len(data) * DIM * (4 - vs.bytes_per_vector(1, precision))
    assert sizes["float32"] - sizes[precision] >= 0.9 * saved
    # A saved graph of another precision doesn't fit.
    blob = client.objects[core.BUCKET][key]
    incarnation = key.rsplit("/", 1)[1].removesuffix(".hnsw")
    other = "float32" if precision == "int8" else "int8"
    with pytest.raises(ValueError, match="precision"):
        vs.decode_graph(blob, DIM, 32, 64, incarnation, other)


def test_a_changed_vector_isnt_reused_from_a_compressed_saved_graph(small_graphs):
    data = clustered(2000)
    client = FakeMinioClient()
    _store(client, "int8").put_vectors("idx", [(f"k{i}", data[i], {}) for i in range(len(data))])
    moved = -data[0]
    _store(client, "int8", graph_save=False).put_vectors("idx", [("k0", moved, {})])
    reader = _store(client, "int8")
    assert reader.query_vectors("idx", moved, 1)[1][0]["key"] == "k0"
    with reader._lock:
        stats = reader._ensure("idx").state.vectors
    assert stats.graph_builds == 0 and stats._dead >= 1  # k0's old node wasn't reused


def test_text_indexes_take_a_precision_and_memory_follows():
    sizes = {}
    for precision in ("float32", "float16", "int8"):
        store = VectorStore(FakeMinioClient(), FakeEmbedder(), compaction="off")
        store.create_index("t", search={"mode": "exact", "precision": precision})
        store.add_documents([(f"d{i}", f"text {i}") for i in range(1500)], index="t")
        assert store.index_info("t")["search"].get("precision", "float32") == precision
        assert store.index_stats("t")["precision"] == precision
        assert store.search("text 7", index="t", top_k=1) == ["d7"]
        sizes[precision] = store.cache_stats()["bytes"]
    assert sizes["int8"] < sizes["float16"] < sizes["float32"]


def _segment_vectors(client, dim):
    """{doc_id: vector} as the segments hold them, latest record winning."""
    out = {}
    for key, blob in client.objects[core.BUCKET].items():
        if key.endswith(".seg"):
            for rec in core._decode_segment(blob, key, dim, 0):
                if rec[4] is not None:
                    out[rec[1], rec[0]] = rec[4][0][rec[4][1]]
    latest = {}
    for (doc_id, seq), vec in sorted(out.items(), key=lambda kv: kv[0][1]):
        latest[doc_id] = vec
    return latest


def test_metadata_updates_on_a_compressed_index_never_store_compressed_vectors(monkeypatch):
    monkeypatch.setattr(vs, "INT8_TRAIN_VECTORS", 10)
    client = FakeMinioClient()
    embedder = FakeEmbedder()
    store = VectorStore(client, embedder, compaction="off")
    store.create_index("t", search={"precision": "int8"})
    store.add_documents([(f"d{i}", f"text {i}") for i in range(20)], index="t")
    calls = []
    real = store._embed_many
    monkeypatch.setattr(store, "_embed_many", lambda texts, *a, **kw: calls.append(texts) or real(texts, *a, **kw))
    assert store.update_metadata("d3", {"tag": "x"}, index="t") == {"tag": "x"}
    assert calls == [["text 3"]]  # embedded again, not read back from int8
    stored = _segment_vectors(client, embedder.dim)["d3"]
    assert np.array_equal(stored, embedder.encode(["text 3"])[0])  # exactly the model's vector
    assert store.search("text 3", index="t", filter={"tag": "x"}) == ["d3"]


def test_the_http_api_and_cli_take_a_precision(monkeypatch, capsys):
    store = VectorStore(FakeMinioClient(), FakeEmbedder(), compaction="off")
    monkeypatch.setattr(api.main, "get_store", lambda: store)
    client = TestClient(api.main.app)
    assert client.post("/indexes", json={"name": "small", "precision": "float16"}).status_code == 201
    assert client.get("/indexes/small/status").json()["precision"] == "float16"
    assert client.get("/status").json()["precision"] == "float32"
    assert client.post("/indexes", json={"name": "bad", "precision": "int4"}).status_code == 422
    r = client.post("/indexes", json={"name": "ann8", "search": "approximate", "precision": "int8", "m": 16})
    assert r.status_code == 201 and store.index_info("ann8")["search"]["precision"] == "int8"

    from s3_vectors_at_home import cli

    monkeypatch.setattr(cli, "get_store", lambda: store)
    monkeypatch.setattr("sys.argv", ["s3-vectors-cli", "indexes", "create", "cli8", "--precision", "int8"])
    cli.main()
    assert store.index_stats("cli8")["precision"] == "int8"
    monkeypatch.setattr("sys.argv", ["s3-vectors-cli", "status", "--index", "cli8"])
    cli.main()
    assert "Precision: int8" in capsys.readouterr().out


def test_s3_vectors_indexes_take_a_precision_and_return_exact_data(monkeypatch):
    monkeypatch.setenv("S3VAH_S3VECTORS_PRECISION", "int8")
    monkeypatch.setattr(vs, "INT8_TRAIN_VECTORS", 10)
    svc = S3VectorsService(FakeMinioClient(), compaction="inline")
    svc.create_vector_bucket({"vectorBucketName": "bkt8"})
    t = {"vectorBucketName": "bkt8", "indexName": "idx"}
    svc.create_index({**t, "dataType": "float32", "dimension": DIM, "distanceMetric": "euclidean"})
    data = clustered(50)
    svc.put_vectors({**t, "vectors": [{"key": f"k{i}", "data": {"float32": data[i].tolist()}} for i in range(50)]})
    got = svc.get_vectors({**t, "keys": ["k7"], "returnData": True})["vectors"][0]["data"]["float32"]
    assert got == data[7].tolist()  # returned exactly, though searched as int8
    hits = svc.query_vectors({**t, "topK": 1, "queryVector": {"float32": data[7].tolist()}, "returnDistance": True})
    assert hits["vectors"][0]["key"] == "k7" and hits["vectors"][0]["distance"] < 0.1
    monkeypatch.setenv("S3VAH_S3VECTORS_PRECISION", "int4")
    with pytest.raises(ValueError, match="precision"):
        S3VectorsService(FakeMinioClient(), compaction="inline")
