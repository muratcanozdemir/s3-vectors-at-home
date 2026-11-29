"""The ONNX reranker must reproduce sentence-transformers' CrossEncoder
scores for the pinned model (tests/data/rerank_reference.npz, made by
scripts/make_rerank_fixture.py), including truncation of pairs past its
512-token window. Downloads the pinned ONNX model on first run (~90 MB)."""

import json
import pathlib

import numpy as np

from vectorstore.rerank import DEFAULT_RERANKER, RERANKERS, OnnxReranker

REFERENCE = pathlib.Path(__file__).parent / "data" / "rerank_reference.npz"


def test_the_reranker_matches_sentence_transformers():
    data = np.load(REFERENCE)
    pairs, expected, meta = json.loads(str(data["pairs"])), data["logits"], json.loads(str(data["meta"]))
    spec = RERANKERS[DEFAULT_RERANKER]
    assert (meta["model_id"], meta["model_revision"]) == (spec.model_id, spec.revision)
    reranker = OnnxReranker.from_hub()
    got = np.array([reranker.logits(q, [p])[0] for q, p in pairs])
    np.testing.assert_allclose(got, expected, atol=2e-3)
    # Batched, in any order, the same.
    query = pairs[2][0]
    passages = [p for q, p in pairs if q == query]
    batched = reranker.logits(query, passages[::-1])[::-1]
    np.testing.assert_allclose(batched, [e for (q, _), e in zip(pairs, expected) if q == query], atol=2e-3)
    scores = reranker.score(query, passages)
    assert ((scores > 0) & (scores < 1)).all() and scores[0] > 0.9 > scores[1]


# -- re-ranking searches (a fake reranker; no model) ------------------------------------------------

import pytest
from fastapi.testclient import TestClient

import api.main
from tests.fakes import FakeEmbedder, FakeMinioClient
from vectorstore.core import VectorStore
from vectorstore.embedding import ModelUnavailableError


class FakeReranker:
    """Relevance = the share of the query's words the passage contains.
    Records what it was asked, and checks it's called outside the store's lock."""

    def __init__(self, store_ref):
        self.calls = []
        self._store_ref = store_ref

    def score(self, query, passages):
        assert not self._store_ref[0]._lock.locked(), "re-ranking ran under the index lock"
        self.calls.append((query, list(passages)))
        words = set(query.lower().split())
        return np.array([len(words & set(p.lower().split())) / max(1, len(words)) for p in passages])


@pytest.fixture
def store():
    ref = []
    reranker = FakeReranker(ref)
    s = VectorStore(FakeMinioClient(), FakeEmbedder(window=4), compaction="off",
                    reranker_factory=lambda name: reranker)
    ref.append(s)
    s.reranker = reranker
    s.add_documents([(f"d{i}", f"filler text number {i}") for i in range(60)])
    s.add_documents([("hit", "the quick brown fox"), ("long", "alpha beta gamma delta quick brown fox jumps")])
    return s


def test_rerank_reorders_the_candidates(store):
    hits = store.search_with_scores("quick brown fox", top_k=2, rerank=True)
    assert [h["doc_id"] for h in hits] == ["hit", "long"]
    assert hits[0]["score"] == hits[0]["scores"]["rerank"] == 1.0
    assert set(hits[0]["scores"]) == {"vector", "rerank"} and "passage" not in hits[0]
    [(query, passages)] = store.reranker.calls
    assert query == "quick brown fox" and len(passages) == 50  # top_k 2, but the best 50 re-ranked
    long_text = "alpha beta gamma delta quick brown fox jumps"
    chunks = {"alpha beta gamma delta", "gamma delta quick brown", "quick brown fox jumps"}
    assert long_text not in passages and chunks & set(passages)  # the long document's closest chunk, not all of it


def test_rerank_keeps_passages_when_asked_and_works_in_every_mode(store):
    [hit] = store.search_with_scores("quick brown fox", top_k=1, rerank=True, passages=True)
    assert hit["passage"] == "the quick brown fox" and hit["span"] == [0, 19]
    [kw] = store.search_with_scores("fox", top_k=1, mode="keyword", rerank=True)
    assert set(kw["scores"]) == {"keyword", "rerank"}
    [hy] = store.search_with_scores("fox", top_k=1, mode="hybrid", rerank=True)
    assert {"fused", "rerank"} <= set(hy["scores"])
    assert store.search("fox", top_k=3) != [] and store.reranker.calls[-1][0] == "fox"


def test_rerank_in_batches_and_bad_names(store):
    results = store.search_many([{"query": "quick brown fox", "top_k": 1, "rerank": True},
                                 {"query": "quick brown fox", "top_k": 1}])
    assert results[0][0]["doc_id"] == "hit" and "scores" not in results[1][0]
    assert len(store.reranker.calls) == 1
    with pytest.raises(ValueError, match="unknown reranker"):
        store.search("x", rerank="no-such-reranker")
    with pytest.raises(ValueError, match="rerank must be"):
        store.search_many([{"query": "x", "rerank": 3}])


def test_rerank_over_the_http_api(store, monkeypatch):
    monkeypatch.setattr(api.main, "get_store", lambda: store)
    client = TestClient(api.main.app)
    r = client.post("/search", json={"query": "quick brown fox", "top_k": 1, "rerank": True})
    assert r.status_code == 200 and r.json()["matches"] == ["hit"]
    r = client.post("/search", json={"query": "x", "rerank": "nope"})
    assert r.status_code == 400 and "unknown reranker" in r.json()["detail"]
    assert client.get("/models").json()["rerankers"][0]["name"] == "ms-marco-MiniLM-L6-v2"


def test_an_unavailable_reranker_is_a_503(monkeypatch):
    def missing(name):
        raise ModelUnavailableError(f"reranker {name!r} isn't downloaded")

    s = VectorStore(FakeMinioClient(), FakeEmbedder(), compaction="off", reranker_factory=missing)
    s.add_document("a", "text")
    monkeypatch.setattr(api.main, "get_store", lambda: s)
    r = TestClient(api.main.app).post("/search", json={"query": "text", "rerank": True})
    assert r.status_code == 503 and "isn't downloaded" in r.json()["detail"]
