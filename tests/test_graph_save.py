"""Saved HNSW graphs: workers start from the saved graph instead of rebuilding
it, and a saved graph never makes a search see a vector that isn't current."""

import numpy as np
import pytest
from prometheus_client import REGISTRY

from tests.fakes import FakeMinioClient
from vectorstore import core, vectors
from vectorstore.core import GRAPH_PREFIX, VectorStore

DIM = 16
N = 600


@pytest.fixture(autouse=True)
def small_graphs(monkeypatch):
    monkeypatch.setattr(vectors, "MIN_GRAPH_VECTORS", 100)


def _store(client, **kwargs):
    kwargs.setdefault("graph_build", "inline")
    return VectorStore(client, None, compaction="off", default_index=None, raw_vectors=True, **kwargs)


def _vectors(n, seed=0):
    return np.random.default_rng(seed).normal(size=(n, DIM)).astype(np.float32)


def _fill(store, name="idx", n=N, seed=0):
    if name not in store.list_indexes():
        store.create_index(name, DIM, "euclidean", search={"mode": "approximate"})
    data = _vectors(n, seed)
    store.put_vectors(name, [(f"k{i}", data[i], {"i": i}) for i in range(n)])
    return data


def _state_vectors(store, name="idx"):
    with store._lock:
        return store._ensure(name).state.vectors


def _graph_objects(client):
    return [k for k in client.objects[core.BUCKET] if k.startswith(GRAPH_PREFIX)]


def _value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def _brute_force(data_by_key, q, k):
    keys = list(data_by_key)
    d = np.array([float(((data_by_key[key] - q) ** 2).sum()) for key in keys])
    order = np.argsort(d, kind="stable")[:k]
    return [keys[i] for i in order], np.sqrt(d[order])


def test_a_built_graph_is_saved_and_the_next_process_uses_it():
    client = FakeMinioClient()
    first = _store(client)
    data = _fill(first)
    assert _state_vectors(first).graph_builds == 1
    assert len(_graph_objects(client)) == 1
    used = _value("s3vah_graph_loads_total", result="used")
    second = _store(client)
    q = data[7] + 0.01
    _, hits = second.query_vectors("idx", q, 5)
    loaded = _state_vectors(second)
    assert loaded.has_graph and loaded.graph_builds == 0  # started from the saved graph
    assert _value("s3vah_graph_loads_total", result="used") == used + 1
    assert hits[0]["key"] == "k7"
    assert [h["key"] for h in hits] == [h["key"] for h in first.query_vectors("idx", q, 5)[1]]


def test_changes_since_the_save_are_never_missed_or_served_stale():
    """Replaced, deleted and new vectors after the save: every search on the
    restarted process agrees with brute force over the current vectors."""
    client = FakeMinioClient()
    writer = _store(client)
    data = _fill(writer)
    rng = np.random.default_rng(1)
    current = {f"k{i}": data[i] for i in range(N)}
    replaced = {f"k{i}": rng.normal(size=DIM).astype(np.float32) * 3 for i in range(60)}
    writer.put_vectors("idx", [(k, v, {}) for k, v in replaced.items()])  # same keys, new vectors
    current.update(replaced)
    writer.delete_vectors("idx", [f"k{i}" for i in range(60, 90)])
    for i in range(60, 90):
        del current[f"k{i}"]
    added = {f"new{i}": rng.normal(size=DIM).astype(np.float32) for i in range(40)}
    writer.put_vectors("idx", [(k, v, {}) for k, v in added.items()])
    current.update(added)
    # A new process: the saved graph is from before every one of those changes.
    reader = _store(client)
    for j in range(40):
        q = (list(current.values())[j * 7] + rng.normal(size=DIM) * 0.05).astype(np.float32)
        _, hits = reader.query_vectors("idx", q, 3)
        want_keys, want_d = _brute_force(current, q, 3)
        assert [h["key"] for h in hits] == want_keys
        assert [h["distance"] for h in hits] == pytest.approx(want_d.tolist(), rel=1e-4)
    loaded = _state_vectors(reader)
    assert loaded.graph_builds == 0 and loaded.ntotal == len(current)
    # The old vector of a replaced key is gone: a query at it doesn't find that key there.
    _, hits = reader.query_vectors("idx", data[3], 1)
    assert hits[0]["key"] != "k3" or hits[0]["distance"] == pytest.approx(
        float(np.sqrt(((current["k3"] - data[3]) ** 2).sum())), rel=1e-4)


def test_a_graph_too_far_behind_is_not_used():
    client = FakeMinioClient()
    _fill(_store(client))
    _fill(_store(client, graph_save=False), seed=5, n=N)  # every vector changed since the save
    stale = _value("s3vah_graph_loads_total", result="stale")
    reader = _store(client)
    reader.query_vectors("idx", _vectors(1, 9)[0], 1)
    assert _value("s3vah_graph_loads_total", result="stale") == stale + 1
    assert _state_vectors(reader).graph_builds == 1  # built afresh


def test_a_damaged_saved_graph_is_ignored(caplog):
    client = FakeMinioClient()
    data = _fill(_store(client))
    [key] = _graph_objects(client)
    client.objects[core.BUCKET][key] = client.objects[core.BUCKET][key][:5000]
    damaged = _value("s3vah_graph_loads_total", result="damaged")
    reader = _store(client)
    assert reader.query_vectors("idx", data[11], 1)[1][0]["key"] == "k11"
    assert _value("s3vah_graph_loads_total", result="damaged") == damaged + 1
    assert _state_vectors(reader).graph_builds == 1
    assert "unusable" in caplog.text


def test_growth_saves_the_graph_again():
    client = FakeMinioClient()
    store = _store(client)
    _fill(store)
    saved = _value("s3vah_graph_saves_total", result="saved")
    _fill(store, n=50, seed=3)  # small growth: no new save
    assert _value("s3vah_graph_saves_total", result="saved") == saved
    rng = np.random.default_rng(4)
    store.put_vectors("idx", [(f"more{i}", rng.normal(size=DIM).astype(np.float32), {}) for i in range(200)])
    assert _value("s3vah_graph_saves_total", result="saved") == saved + 1
    # The new save covers the growth: a fresh process links nothing in.
    reader = _store(client)
    reader.query_vectors("idx", rng.normal(size=DIM).astype(np.float32), 1)
    assert _state_vectors(reader).ntotal == N + 200


def test_deleting_the_index_deletes_its_graph_and_a_new_one_starts_clean():
    client = FakeMinioClient()
    store = _store(client)
    _fill(store)
    assert _graph_objects(client)
    store.delete_index("idx")
    assert _graph_objects(client) == []
    data = _fill(store, seed=8)
    reader = _store(client)
    assert reader.query_vectors("idx", data[2], 1)[1][0]["key"] == "k2"


def test_a_graph_from_another_incarnation_or_with_other_settings_is_refused():
    client = FakeMinioClient()
    store = _store(client)
    _fill(store)
    [key] = _graph_objects(client)
    blob = client.objects[core.BUCKET][key]
    incarnation = key.rsplit("/", 1)[1].removesuffix(".hnsw")
    graph, labels, alive = vectors.decode_graph(blob, DIM, 32, 64, incarnation)
    assert graph.ntotal == len(labels) == len(alive) == N
    for args in [(DIM, 32, 64, "other"), (DIM, 16, 64, incarnation), (DIM, 32, 128, incarnation),
                 (DIM + 1, 32, 64, incarnation)]:
        with pytest.raises(ValueError, match="doesn't fit"):
            vectors.decode_graph(blob, *args)
    with pytest.raises(ValueError, match="not a saved graph"):
        vectors.decode_graph(b"junk" * 10, DIM, 32, 64, incarnation)


def test_saving_can_be_turned_off_and_never_happens_without_graph_builds():
    client = FakeMinioClient()
    _fill(_store(client, graph_save=False))
    assert _graph_objects(client) == []
    other = FakeMinioClient()
    _fill(_store(other, graph_build="off"))
    assert _graph_objects(other) == []


def test_background_builds_save_off_the_lock():
    client = FakeMinioClient()
    store = _store(client, graph_build="background")
    data = _fill(store)
    store._graph_builder.submit(lambda: None).result()  # the build, then its upload
    store._graph_builder.submit(lambda: None).result()
    assert len(_graph_objects(client)) == 1
    reader = _store(client, graph_build="background")
    assert reader.query_vectors("idx", data[5], 1)[1][0]["key"] == "k5"
    assert _state_vectors(reader).has_graph  # at once: nothing to build


def test_text_indexes_save_their_graphs_too():
    from tests.fakes import FakeEmbedder

    client = FakeMinioClient()
    store = VectorStore(client, FakeEmbedder(), compaction="off", graph_build="inline")
    store.create_index("t", search={"mode": "approximate"})
    store.add_documents([(f"d{i}", f"text number {i}") for i in range(300)], index="t")
    assert len(_graph_objects(client)) == 1
    reader = VectorStore(client, FakeEmbedder(), compaction="off", graph_build="inline")
    assert reader.search("text number 42", top_k=1, index="t") == ["d42"]
    assert _state_vectors(reader, "t").graph_builds == 0


@pytest.mark.parametrize("size", [1, 7, 4096, -1])
def test_parts_reader_streams_the_concatenation(size):
    parts = [b"abc", np.arange(10, dtype=np.int64).data, b"", b"xyz" * 1000]
    want = b"".join(bytes(memoryview(p).cast("B")) for p in parts)
    reader = core._PartsReader(parts)
    assert reader.length == len(want)
    got = []
    while chunk := reader.read(size):
        got.append(chunk)
    assert b"".join(got) == want
