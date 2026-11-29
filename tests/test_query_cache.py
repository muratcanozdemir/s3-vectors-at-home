"""The query embedding cache (fake store, no MinIO)."""

import numpy as np
import pytest
from prometheus_client import REGISTRY

from tests.fakes import FakeEmbedder, FakeMinioClient
from vectorstore import core
from vectorstore.core import QueryCache, VectorStore


class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        super().__init__()
        self.calls = []

    def encode(self, texts, normalize_embeddings=True):
        self.calls.append(list(texts))
        return super().encode(texts, normalize_embeddings)


def _store(**kw):
    embedder = CountingEmbedder()
    store = VectorStore(FakeMinioClient(), embedder, compaction="off", **kw)
    store.add_documents([(f"d{i}", f"doc {i}") for i in range(5)])
    embedder.calls.clear()
    return store, embedder


def _hits(result):
    return REGISTRY.get_sample_value("s3vah_query_cache_total", {"result": result}) or 0


def test_a_query_searched_again_isnt_embedded_again():
    store, embedder = _store()
    first = store.search_with_scores("doc 3", top_k=3)
    hits = _hits("hit")
    assert store.search_with_scores("doc 3", top_k=3) == first
    assert store.search("doc 3", top_k=2, offset=1) == [r["doc_id"] for r in first[1:3]]  # the next page
    assert embedder.calls == [["doc 3"]]
    assert _hits("hit") == hits + 2


def test_a_batch_embeds_only_what_isnt_cached_once():
    store, embedder = _store()
    store.search("a", top_k=1)
    out = store.search_many([{"query": q, "top_k": 1} for q in ["a", "b", "b", "c", "a"]])
    assert embedder.calls == [["a"], ["b", "c"]]
    assert out[1] == out[2] and out[0] == out[4]


def test_documents_and_keyword_searches_dont_use_it():
    store, embedder = _store()
    store.add_documents([("x", "doc 1")])  # the same text as a query later: embedded as a document
    store.search("doc 1", mode="keyword")
    assert embedder.calls == [["doc 1"]]
    store.search("doc 1")
    store.search("doc 1")
    assert embedder.calls == [["doc 1"], ["doc 1"]]


def test_cached_vectors_are_per_model():
    store, embedder = _store(models={**core.MODELS, "other": core.MODELS[core.DEFAULT_MODEL]},
                             embedder_factory=lambda name: embedder)
    store.create_index("o", model="other")
    store.add_documents([("y", "doc 9")], index="o")
    embedder.calls.clear()
    store.search("q")
    store.search("q", index="o")
    assert embedder.calls == [["q"], ["q"]]


def test_least_recently_used_queries_make_room():
    cache = QueryCache(entries=2)
    v = np.ones(3, dtype=np.float32)
    cache.put("m", "a", v)
    cache.put("m", "b", v)
    assert cache.get("m", "a") is not None  # now the most recent
    cache.put("m", "c", v)
    assert cache.get("m", "b") is None and cache.get("m", "a") is not None and len(cache) == 2
    v[0] = 5
    assert cache.get("m", "a")[0] == 1  # a copy
    with pytest.raises(ValueError):
        cache.get("m", "a")[0] = 2  # read-only


def test_zero_entries_turns_it_off():
    store, embedder = _store(query_cache=0)
    store.search("q")
    store.search("q")
    assert embedder.calls == [["q"], ["q"]]


@pytest.mark.parametrize(("raw", "want"), [("", 1024), ("off", 0), ("0", 0), ("50000", 50000), (" OFF ", 0)])
def test_the_setting(monkeypatch, raw, want):
    monkeypatch.setenv("S3VAH_QUERY_CACHE", raw)
    assert core.query_cache_from_env() == want


@pytest.mark.parametrize("raw", ["lots", "-1", "1000001"])
def test_a_bad_setting_is_refused(monkeypatch, raw):
    monkeypatch.setenv("S3VAH_QUERY_CACHE", raw)
    with pytest.raises(ValueError, match="S3VAH_QUERY_CACHE"):
        core.query_cache_from_env()
