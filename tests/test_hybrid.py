"""Full-text (BM25) and hybrid (RRF) search: the analyzer, BM25 against a
brute-force reference, keeping the text index current through writes, the
text API's search modes, and S3 Vectors' queryTexts (fake store, no MinIO)."""

import math
import random
from collections import Counter

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import api.main
from tests.fakes import FakeEmbedder, FakeMinioClient
from vectorstore import fulltext
from vectorstore.core import VectorStore
from vectorstore.fulltext import TextIndex, analyze, fuse
from vectorstore.s3vectors import S3VectorsError, S3VectorsService

# -- the analyzer and BM25 ------------------------------------------------------------


@pytest.mark.parametrize(("text", "terms"), [
    ("Graph Neural-Networks, 2024!", ["graph", "neural", "networks", "2024"]),
    ("snake_case and CamelCase", ["snake", "case", "and", "camelcase"]),
    ("Ｆｕｌｌｗｉｄｔｈ ＡＢＣ", ["fullwidth", "abc"]),  # NFKC
    ("Straße STRASSE", ["strasse", "strasse"]),  # case folding
    ("café naïve", ["café", "naïve"]),
    ("東京都に住む", ["東京", "京都", "都に", "に住", "住む"]),  # CJK: overlapping pairs
    ("AI研究 lab", ["ai", "研究", "lab"]),
    ("한국어 검색", ["한국", "국어", "검색"]),
    ("字", ["字"]),
    ("   ...  ", []),
    ("", []),
])
def test_the_analyzer(text, terms):
    assert analyze(text) == terms


def test_long_tokens_are_cut():
    assert analyze("x" * 500) == ["x" * fulltext.MAX_TOKEN_CHARS]


def _reference_bm25(docs: dict[int, str], query: str) -> dict[int, float]:
    """BM25 straight from its definition, over every document."""
    analysed = {d: analyze(t) for d, t in docs.items()}
    analysed = {d: t for d, t in analysed.items() if t}
    n = len(analysed)
    avg = sum(len(t) for t in analysed.values()) / n
    out = {}
    for d, terms in analysed.items():
        counts = Counter(terms)
        score = 0.0
        for term in dict.fromkeys(analyze(query)):
            df = sum(1 for t in analysed.values() if term in t)
            if not counts[term]:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            tf = counts[term]
            score += idf * tf * (1.2 + 1) / (tf + 1.2 * (1 - 0.75 + 0.75 * len(terms) / avg))
        if score:
            out[d] = score
    return out


def test_bm25_matches_its_definition_through_adds_and_removes():
    rng = random.Random(3)
    words = [f"w{i}" for i in range(40)]
    docs: dict[int, str] = {}
    index = TextIndex()
    for step in range(600):
        doc = rng.randrange(80)
        if doc in docs:
            index.remove(doc, docs.pop(doc))
        if rng.random() < 0.8:
            docs[doc] = " ".join(rng.choices(words, k=rng.randint(0, 30)))
            index.add(doc, docs[doc])
        if step % 50 == 0 and docs:
            query = " ".join(rng.choices(words, k=3))
            want = _reference_bm25(docs, query)
            got = index.scores(analyze(query))
            assert got.keys() == want.keys()
            for d in want:
                assert got[d] == pytest.approx(want[d], rel=1e-9)
            allowed = set(rng.sample(sorted(docs), k=min(10, len(docs))))
            assert index.scores(analyze(query), allowed) == {d: s for d, s in got.items() if d in allowed}
    assert index.entries == sum(len(set(analyze(t))) for t in docs.values())


def test_rrf_fuses_by_rank():
    fused = fuse([[1, 2, 3], [3, 1]], 3)
    assert [d for _, d in fused] == [1, 3, 2]
    assert fused[0][0] == pytest.approx(1 / 61 + 1 / 62)
    assert fuse([[], []], 5) == []


# -- the text API -------------------------------------------------------------------------


DOCS = [
    ("cat", "The cat sat on the mat", {"kind": "pet"}),
    ("dog", "A dog barked at the mailman", {"kind": "pet"}),
    ("rocket", "Rocket engines burn liquid oxygen and kerosene", {"kind": "space"}),
    ("moon", "The moon landing used a rocket", {"kind": "space"}),
]


def _store(**kwargs):
    store = VectorStore(FakeMinioClient(), FakeEmbedder(**kwargs), compaction="off")
    store.add_documents(DOCS)
    return store


def test_keyword_search_ranks_by_words():
    store = _store()
    hits = store.search_with_scores("rocket", mode="keyword")
    assert {h["doc_id"] for h in hits} == {"rocket", "moon"}  # only documents sharing a word
    assert all(h["score"] > 0 for h in hits)
    assert store.search("ROCKET kerosene", mode="keyword")[0] == "rocket"  # case folded; more terms, higher
    assert store.search("nothing matches this", mode="keyword") == []
    assert store.search("rocket", mode="keyword", filter={"kind": "pet"}) == []
    assert store.search("the rocket", mode="keyword", filter={"kind": "space"}, top_k=5)[0] == "moon"


def test_keyword_results_follow_writes():
    store = _store()
    store.search("rocket", mode="keyword")  # builds the text index
    store.add_document("moon", "Cheese, mostly")  # replaced: its old words are gone
    store.delete_document("rocket")
    store.add_document("probe", "A rocket probe")
    assert store.search("rocket", mode="keyword") == ["probe"]
    assert store.search("cheese", mode="keyword") == ["moon"]
    store.update_metadata("probe", {"kind": "space"})
    assert store.search("rocket", mode="keyword", filter={"kind": "space"}) == ["probe"]
    # A fresh process sees the same.
    other = VectorStore(store._client, FakeEmbedder(), compaction="off")
    assert other.search("rocket", mode="keyword") == ["probe"]


def test_hybrid_search_fuses_both_rankings():
    store = _store()
    hits = store.search_with_scores("The cat sat on the mat", mode="hybrid", top_k=4)
    assert hits[0]["doc_id"] == "cat"  # first in both rankings
    assert hits[0]["score"] == pytest.approx(2 / 61)
    assert hits[0]["scores"]["vector"] == pytest.approx(1.0, abs=1e-5)
    assert hits[0]["scores"]["keyword"] > 0
    # A document only the vector search finds still gets a fused score, and no keyword part.
    vector_only = [h for h in hits if "keyword" not in h["scores"]]
    assert vector_only and all("vector" in h["scores"] for h in vector_only)
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)


def test_keyword_search_needs_no_embedding(monkeypatch):
    store = _store()

    def no_embedding(*args, **kwargs):
        raise AssertionError("embedded a keyword query")

    monkeypatch.setattr(store, "_embed_many", no_embedding)
    assert store.search("rocket", mode="keyword")


def test_keyword_passages_are_the_chunk_with_the_words():
    store = VectorStore(FakeMinioClient(), FakeEmbedder(window=4), compaction="off")
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda rocket"
    store.add_document("long", text)
    [hit] = store.search_with_scores("rocket", mode="keyword", passages=True)
    assert "rocket" in hit["passage"] and text[hit["span"][0]:hit["span"][1]] == hit["passage"]


def test_batches_mix_modes():
    store = _store()
    results = store.search_many([
        {"query": "rocket", "mode": "keyword"},
        {"query": "The cat sat on the mat"},
        {"query": "rocket", "mode": "hybrid", "top_k": 2},
    ])
    assert {h["doc_id"] for h in results[0]} == {"rocket", "moon"}
    assert results[1][0]["doc_id"] == "cat" and "scores" not in results[1][0]
    assert len(results[2]) == 2 and "scores" in results[2][0]
    with pytest.raises(ValueError, match="mode"):
        store.search_many([{"query": "x", "mode": "fuzzy"}])


def test_the_text_index_is_counted_in_memory():
    store = _store()
    with store._lock:
        before = store._ensure("default").state.nbytes
    store.search("rocket", mode="keyword")
    with store._lock:
        state = store._ensure("default").state
        assert state.nbytes > before and None in state.texts


def test_searches_are_counted_by_kind():
    def count(kind):
        return REGISTRY.get_sample_value("s3vah_searches_total", {"search": kind}) or 0.0

    store = _store()
    text, hybrid, exact = count("text"), count("hybrid"), count("exact")
    store.search("rocket", mode="keyword")
    store.search("rocket", mode="hybrid")
    assert (count("text"), count("hybrid"), count("exact")) == (text + 1, hybrid + 1, exact)


def test_the_http_api_takes_a_mode(monkeypatch):
    store = _store()
    monkeypatch.setattr(api.main, "get_store", lambda: store)
    client = TestClient(api.main.app)
    r = client.post("/search", json={"query": "kerosene", "mode": "keyword"})
    assert r.status_code == 200 and r.json()["matches"] == ["rocket"]
    r = client.post("/search", json={"query": "kerosene", "mode": "hybrid", "top_k": 4})
    assert r.json()["matches"][0] == "rocket" and "scores" in r.json()["results"][0]
    assert client.post("/search", json={"query": "x", "mode": "fuzzy"}).status_code == 422
    r = client.post("/search/batch", json={"queries": [{"query": "kerosene", "mode": "keyword"}]})
    assert r.json()["results"][0]["matches"] == ["rocket"]


# -- S3 Vectors: textSearchConfigurations and queryTexts -------------------------------------


@pytest.fixture
def svc():
    s = S3VectorsService(FakeMinioClient(), compaction="inline")
    s.create_vector_bucket({"vectorBucketName": "docs"})
    s.create_index({
        "vectorBucketName": "docs", "indexName": "idx", "dataType": "float32", "dimension": 3,
        "distanceMetric": "cosine",
        "metadataConfiguration": {
            "nonFilterableMetadataKeys": ["body"],
            "textSearchConfigurations": [{"metadataKey": "body", "language": "en"}, {"metadataKey": "tags"}],
        },
    })
    s.put_vectors({"vectorBucketName": "docs", "indexName": "idx", "vectors": [
        {"key": "a", "data": {"float32": [1, 0, 0]}, "metadata": {"body": "solar panels on the roof", "tags": ["energy"], "y": 1}},
        {"key": "b", "data": {"float32": [0, 1, 0]}, "metadata": {"body": "wind turbines offshore", "tags": ["energy", "sea"], "y": 2}},
        {"key": "c", "data": {"float32": [0, 0, 1]}, "metadata": {"body": "roof repair", "y": 3}},
    ]})
    return s


T = {"vectorBucketName": "docs", "indexName": "idx"}


def _err(fn, req) -> str:
    with pytest.raises(S3VectorsError) as e:
        fn(req)
    return e.value.message


def test_text_search_configurations_are_kept_and_reported(svc):
    mcfg = svc.get_index(T)["index"]["metadataConfiguration"]
    assert mcfg["textSearchConfigurations"] == [
        {"metadataKey": "body", "language": "en", "status": "ACTIVE"}, {"metadataKey": "tags", "status": "ACTIVE"},
    ]
    assert mcfg["nonFilterableMetadataKeys"] == ["body"]


@pytest.mark.parametrize(("configs", "why"), [
    ([{"metadataKey": "a"}, {"metadataKey": "a"}], "more than once"),
    ([{"metadataKey": "a", "language": "xx"}], "language"),
    ([{"metadataKey": f"k{i}"} for i in range(11)], "up to 10"),
    ([{}], "metadataKey"),
])
def test_bad_text_search_configurations_are_refused(svc, configs, why):
    req = {"vectorBucketName": "docs", "indexName": "bad", "dataType": "float32", "dimension": 3,
           "distanceMetric": "cosine", "metadataConfiguration": {"textSearchConfigurations": configs}}
    assert why in _err(svc.create_index, req)


def test_full_text_only_queries_rank_by_bm25(svc):
    r = svc.query_vectors({**T, "topK": 5, "queryTexts": [{"text": "roof", "metadataKey": "body"}],
                           "returnScores": True, "returnDistance": True})
    assert {v["key"] for v in r["vectors"]} == {"a", "c"}
    assert r["vectors"][0]["key"] == "c"  # shorter document, same term: higher BM25
    for v in r["vectors"]:
        assert "distance" not in v and "fused" not in v["scores"]
        assert [s["metadataKey"] for s in v["scores"]["bm25Scores"]] == ["body"]
    # Two keys: scores add up, and each key's own score is reported.
    r = svc.query_vectors({**T, "topK": 5, "returnScores": True, "queryTexts": [
        {"text": "roof", "metadataKey": "body"}, {"text": "energy", "metadataKey": "tags"}]})
    assert r["vectors"][0]["key"] == "a"
    assert {s["metadataKey"] for s in r["vectors"][0]["scores"]["bm25Scores"]} == {"body", "tags"}


def test_hybrid_queries_fuse_and_report_every_score(svc):
    r = svc.query_vectors({**T, "topK": 3, "queryVector": {"float32": [0, 1, 0]},
                           "queryTexts": [{"text": "roof", "metadataKey": "body"}],
                           "returnScores": True, "returnDistance": True})
    keys = [v["key"] for v in r["vectors"]]
    assert set(keys) == {"a", "b", "c"}
    by_key = {v["key"]: v for v in r["vectors"]}
    assert by_key["b"]["scores"]["vectorDistance"] == pytest.approx(0.0, abs=1e-6)
    assert by_key["b"]["scores"]["bm25Scores"] == []  # found by the vector search only
    assert all("fused" in v["scores"] for v in r["vectors"])
    assert [v["scores"]["fused"] for v in r["vectors"]] == sorted((v["scores"]["fused"] for v in r["vectors"]), reverse=True)
    # Without returnScores, no scores.
    r = svc.query_vectors({**T, "topK": 1, "queryVector": {"float32": [0, 1, 0]},
                           "queryTexts": [{"text": "roof", "metadataKey": "body"}]})
    assert "scores" not in r["vectors"][0]


def test_text_queries_take_filters_and_follow_writes(svc):
    q = {**T, "topK": 5, "queryTexts": [{"text": "roof", "metadataKey": "body"}]}
    assert [v["key"] for v in svc.query_vectors({**q, "filter": {"y": {"$gte": 3}}})["vectors"]] == ["c"]
    svc.put_vectors({**T, "vectors": [{"key": "c", "data": {"float32": [0, 0, 1]}, "metadata": {"body": "garden"}}]})
    svc.delete_vectors({**T, "keys": ["a"]})
    assert svc.query_vectors(q)["vectors"] == []
    q["queryTexts"] = [{"text": "garden", "metadataKey": "body"}]
    assert [v["key"] for v in svc.query_vectors(q)["vectors"]] == ["c"]


@pytest.mark.parametrize(("body", "why"), [
    ({"queryTexts": [{"text": "x", "metadataKey": "y"}]}, "isn't full-text searchable"),
    ({"queryTexts": [{"text": "x", "metadataKey": "body"}, {"text": "z", "metadataKey": "body"}]}, "more than once"),
    ({"queryTexts": [{"text": "", "metadataKey": "body"}]}, "text"),
    ({"queryTexts": [{"text": "x" * 1025, "metadataKey": "body"}]}, "text"),
    ({"queryTexts": []}, "1 to 10"),
    ({}, "queryVector, queryTexts, or both"),
])
def test_bad_text_queries_are_refused(svc, body, why):
    assert why in _err(svc.query_vectors, {**T, "topK": 1, **body})


def test_a_text_query_token_cant_page_another_query(svc):
    svc.put_vectors({**T, "vectors": [
        {"key": f"r{i}", "data": {"float32": [1, 1, i]}, "metadata": {"body": "roof"}} for i in range(150)]})
    q = {**T, "topK": 200, "queryTexts": [{"text": "roof", "metadataKey": "body"}]}
    first = svc.query_vectors(q)
    second = svc.query_vectors({**q, "nextToken": first["nextToken"]})
    assert len(first["vectors"]) == 100 and len(second["vectors"]) == 52
    assert not {v["key"] for v in first["vectors"]} & {v["key"] for v in second["vectors"]}
    other = {**q, "queryTexts": [{"text": "solar", "metadataKey": "body"}], "nextToken": first["nextToken"]}
    assert "different query" in _err(svc.query_vectors, other)
