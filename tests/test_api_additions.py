"""Metadata-only updates, delete by filter, batch search and per-index models (fakes, no MinIO)."""

import pytest

from tests.fakes import FakeEmbedder, FakeMinioClient
from vectorstore import core
from vectorstore.core import IndexWriteConflictError, VectorStore
from vectorstore.embedding import DEFAULT_MODEL

MULTI = "paraphrase-multilingual-MiniLM-L12-v2"


class Embedder12(FakeEmbedder):
    """Stands in for another model: different dimension, different vectors."""

    dim = 12
    name = MULTI


def _factory(loaded):
    def load(name):
        loaded.append(name)
        return Embedder12(window=4) if name == MULTI else FakeEmbedder(window=4)

    return load


@pytest.fixture
def store():
    return VectorStore(FakeMinioClient(), FakeEmbedder(window=4), compaction="inline", embedder_factory=_factory([]))


# -- metadata-only updates ----------------------------------------------------------


class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        super().__init__(window=4)
        self.calls = 0

    def encode(self, texts, normalize_embeddings=True):
        self.calls += 1
        return super().encode(texts, normalize_embeddings)


def test_update_metadata_keeps_text_and_vectors_and_embeds_nothing():
    embedder = CountingEmbedder()
    store = VectorStore(FakeMinioClient(), embedder, compaction="inline")
    long_text = " ".join(f"w{i}" for i in range(12))  # chunked: several vectors
    store.add_documents([("doc", long_text, {"lang": "en", "n": 1}), ("other", "something else", {})])
    before = store.search_with_scores("w4 w5 w6 w7", top_k=1, passages=True)
    vectors_before = store.index_stats()["vectors"]
    calls = embedder.calls
    assert store.update_metadata("doc", {"lang": "de"}) == {"lang": "de"}
    assert embedder.calls == calls  # nothing re-embedded
    assert store.get_document("doc") == {"doc_id": "doc", "text": long_text, "metadata": {"lang": "de"}}
    after = store.search_with_scores("w4 w5 w6 w7", top_k=1, passages=True)
    assert [(h["doc_id"], h["score"], h["passage"]) for h in after] == [(h["doc_id"], h["score"], h["passage"]) for h in before]
    assert store.search("w4 w5 w6 w7", top_k=5, filter={"lang": "de"}) == ["doc"]
    assert store.index_stats()["vectors"] == vectors_before > 2  # the same chunk vectors, not one re-embedded


def test_merge_updates_keys_and_null_removes_one(store):
    store.add_document("doc", "text", {"a": 1, "b": 2})
    assert store.update_metadata("doc", {"b": None, "c": [1, 2]}, merge=True) == {"a": 1, "c": [1, 2]}
    assert store.get_document("doc")["metadata"] == {"a": 1, "c": [1, 2]}


def test_update_metadata_survives_a_reload_and_compaction():
    client = FakeMinioClient()
    store = VectorStore(client, FakeEmbedder(window=4), compaction="inline")
    store.add_documents([("doc", " ".join(f"w{i}" for i in range(12)), {"v": 1})])
    store.update_metadata("doc", {"v": 2})
    store.compact()
    fresh = VectorStore(client, FakeEmbedder(window=4), compaction="off")
    assert fresh.get_document("doc")["metadata"] == {"v": 2}
    assert fresh.search_with_scores("w8 w9 w10 w11", top_k=1, passages=True)[0]["passage"] == "w8 w9 w10 w11"


def test_update_metadata_of_a_missing_document_or_with_bad_metadata(store):
    assert store.update_metadata("nope", {"a": 1}) is None
    store.add_document("doc", "text", {"a": 1})
    with pytest.raises(ValueError, match="metadata"):
        store.update_metadata("doc", {"a": {"nested": 1}})
    with pytest.raises(ValueError, match="metadata"):
        store.update_metadata("doc", {"a": None})  # null only means "remove" when merging
    assert store.get_document("doc")["metadata"] == {"a": 1}


def test_a_concurrent_change_is_merged_on_top_of_not_overwritten():
    """Another writer changes the document between our read and our commit:
    the update is redone on the new version, so its change survives."""
    client = FakeMinioClient()
    ours = VectorStore(client, FakeEmbedder(), compaction="off")
    theirs = VectorStore(client, FakeEmbedder(), compaction="off")
    ours.add_document("doc", "text", {"a": 1})
    real_commit = ours._commit
    raced = []

    def commit(name, records, needed):
        if not raced:
            raced.append(1)
            theirs.update_metadata("doc", {"b": 2}, merge=True)  # lands first
        return real_commit(name, records, needed)

    ours._commit = commit
    assert ours.update_metadata("doc", {"c": 3}, merge=True) == {"a": 1, "b": 2, "c": 3}
    assert theirs.get_document("doc")["metadata"] == {"a": 1, "b": 2, "c": 3}


def test_a_raw_cosine_index_keeps_the_vector_as_given():
    store = VectorStore(FakeMinioClient(), None, compaction="inline", default_index=None, raw_vectors=True)
    store.create_index("raw", 3, "cosine")
    store.put_vectors("raw", [("k", [3.0, 0.0, 4.0], {"a": 1})])
    store.update_metadata("k", {"a": 2}, index="raw")
    [got] = store.get_vectors("raw", ["k"])
    assert got["vector"].tolist() == [3.0, 0.0, 4.0] and got["metadata"] == {"a": 2}


# -- delete by filter ----------------------------------------------------------------


def test_delete_where_removes_exactly_the_matching_documents(store):
    texts = {i: " ".join(f"t{i}x{j}" for j in range(i % 9)) or "x" for i in range(20)}  # some chunked
    store.add_documents([(f"d{i}", texts[i], {"n": i, "even": i % 2 == 0}) for i in range(20)])
    assert store.delete_where({"even": True, "n": {"$gte": 10}}) == 5
    left = sorted(int(d["doc_id"][1:]) for d in store.list_documents())
    assert left == [i for i in range(20) if not (i % 2 == 0 and i >= 10)]
    # Every chunk vector of the deleted documents is gone, and only those.
    assert store.index_stats()["vectors"] == sum(len(store._chunk_spans(texts[i])) for i in left)
    assert store.delete_where({"n": 999}) == 0


def test_delete_where_refuses_an_empty_filter(store):
    store.add_document("doc", "text")
    with pytest.raises(ValueError, match="non-empty filter"):
        store.delete_where({})
    with pytest.raises(ValueError, match="unknown operator"):
        store.delete_where({"a": {"$regex": "."}})
    assert store.count_documents() == 1


def test_delete_where_spares_a_document_that_stopped_matching_meanwhile():
    client = FakeMinioClient()
    ours = VectorStore(client, FakeEmbedder(), compaction="off")
    theirs = VectorStore(client, FakeEmbedder(), compaction="off")
    ours.add_documents([("a", "x", {"tag": "old"}), ("b", "y", {"tag": "old"})])
    real_commit = ours._commit
    raced = []

    def commit(name, records, needed):
        if not raced:
            raced.append(1)
            theirs.update_metadata("b", {"tag": "new"})  # b no longer matches
        return real_commit(name, records, needed)

    ours._commit = commit
    assert ours.delete_where({"tag": "old"}) == 1
    assert [d["doc_id"] for d in theirs.list_documents()] == ["b"]


# -- batch search --------------------------------------------------------------------


def test_search_many_answers_each_query_as_a_single_search_would(store):
    store.add_documents([(f"d{i}", f"text {i}", {"n": i}) for i in range(10)])
    queries = [
        {"query": "text 3", "top_k": 2},
        {"query": "text 7", "top_k": 3, "filter": {"n": {"$gte": 5}}},
        {"query": "text 1", "passages": True},
    ]
    batch = store.search_many(queries)
    assert batch == [store.search_with_scores(q["query"], q.get("top_k", 5), filter=q.get("filter"),
                                              passages=q.get("passages", False)) for q in queries]
    assert batch[0][0]["doc_id"] == "d3" and batch[1][0]["doc_id"] == "d7"


def test_search_many_embeds_all_queries_in_one_call():
    embedder = CountingEmbedder()
    store = VectorStore(FakeMinioClient(), embedder, compaction="inline")
    store.add_document("d", "text")
    calls = embedder.calls
    store.search_many([{"query": f"q{i}"} for i in range(30)])
    assert embedder.calls == calls + 1


@pytest.mark.parametrize(
    ("queries", "message"),
    [([], "1 to 100"), ([{"query": "q"}] * 101, "1 to 100"), ([{"query": 5}], "query 0"),
     ([{"query": "q", "top_k": 0}], "top_k"), ([{"query": "q", "filter": {"a": {"$bad": 1}}}], "unknown operator")],
)
def test_search_many_validates_every_query_first(store, queries, message):
    with pytest.raises(ValueError, match=message):
        store.search_many(queries)


# -- per-index embedding models ------------------------------------------------------


def test_an_index_created_with_another_model_uses_it_for_documents_and_queries():
    loaded = []
    client = FakeMinioClient()
    store = VectorStore(client, FakeEmbedder(window=4), compaction="inline", embedder_factory=_factory(loaded))
    store.create_index("multi", model=MULTI)
    assert loaded == [MULTI]
    assert store.index_info("multi")["dim"] == 12 and store.index_info("multi")["model"] == MULTI
    store.add_documents([("hola", "hola mundo", {}), ("adios", "adios amigos", {})], index="multi")
    assert store.search("hola mundo", top_k=1, index="multi") == ["hola"]
    assert store.embedding_model_name("multi") == MULTI
    assert store.embedding_model_name() == DEFAULT_MODEL
    assert store.index_info("default")["model"] == DEFAULT_MODEL
    # Another process loads the model from the manifest when it first uses the index.
    other_loaded = []
    other = VectorStore(client, FakeEmbedder(), compaction="off", embedder_factory=_factory(other_loaded))
    assert other.search("adios amigos", top_k=1, index="multi") == ["adios"]
    assert other_loaded == [MULTI]


def test_unknown_or_raw_index_models_are_refused(store):
    with pytest.raises(ValueError, match="unknown embedding model"):
        store.create_index("x", model="gpt-embed-9000")
    raw = VectorStore(FakeMinioClient(), None, compaction="off", default_index=None, raw_vectors=True)
    with pytest.raises(ValueError, match="no embedding model"):
        raw.create_index("r", 3, model=MULTI)
    with pytest.raises(core.IndexNotFoundError):
        raw.index_info("r")  # nothing was created
    raw.create_index("r", 3)
    assert raw.index_info("r")["model"] is None


def test_older_manifests_use_the_default_model(store):
    manifest = core._new_manifest(8, "inc")
    assert "model" not in manifest
    assert store._new_state(manifest).model == DEFAULT_MODEL


def test_a_write_racing_a_re_creation_with_another_model_is_refused():
    client = FakeMinioClient()
    store = VectorStore(client, FakeEmbedder(), compaction="off", embedder_factory=_factory([]))
    other = VectorStore(client, FakeEmbedder(), compaction="off", embedder_factory=_factory([]))
    store.create_index("x")
    store.add_document("seed", "seed", index="x")  # the cache now says: default model
    other.delete_index("x")
    other.create_index("x", model=MULTI)
    with pytest.raises(IndexWriteConflictError, match="another model"):
        store.add_document("late", "late", index="x")
    # A search instead embeds again with the index's new model.
    other.add_document("hola", "hola", index="x")
    assert store.search("hola", top_k=1, index="x") == ["hola"]
