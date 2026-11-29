"""Facet counts, search paging (offset) and min_score, document expiry, and
the S3 Vectors index mode and metadata configuration updates (fake store,
no MinIO)."""

import time

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import api.main
from s3_vectors_at_home import cli
from tests.fakes import FakeEmbedder, FakeMinioClient
from vectorstore import core
from vectorstore.core import VectorStore, parse_expiry
from vectorstore.s3vectors import CLASSIC_CUTOFF, S3VectorsError, S3VectorsService


def _store(client=None):
    return VectorStore(client or FakeMinioClient(), FakeEmbedder(), compaction="off")


def _run(monkeypatch, capsys, store, *argv):
    monkeypatch.setattr(cli, "get_store", lambda: store)
    monkeypatch.setattr("sys.argv", ["s3-vectors-cli", *argv])
    cli.main()
    return capsys.readouterr().out


# -- facets ------------------------------------------------------------------------------


@pytest.fixture
def shop():
    store = _store()
    store.add_documents([
        ("a", "red shoe", {"color": "red", "tags": ["sale", "new"], "size": 42, "stock": True}),
        ("b", "red hat", {"color": "red", "tags": ["sale"], "size": 1, "stock": 1}),
        ("c", "blue shoe", {"color": "blue", "tags": ["new"], "size": 42.0}),
        ("d", "green scarf", {"color": "green"}),
    ])
    return store


def test_facets_count_each_value_most_common_first(shop):
    got = shop.facets(["color", "tags", "size", "stock", "missing"])
    assert got["documents"] == 4
    assert got["facets"]["color"] == [{"value": "red", "count": 2}, {"value": "blue", "count": 1},
                                      {"value": "green", "count": 1}]  # ties by value
    assert got["facets"]["tags"] == [{"value": "new", "count": 2}, {"value": "sale", "count": 2}]  # per element
    assert got["facets"]["size"] == [{"value": 42, "count": 2}, {"value": 1, "count": 1}]  # 42 == 42.0
    assert got["facets"]["stock"] == [{"value": True, "count": 1}, {"value": 1, "count": 1}]  # True isn't 1
    assert got["facets"]["missing"] == []


def test_facets_of_the_documents_a_filter_matches(shop):
    got = shop.facets(["color"], filter={"tags": "new"}, limit=1)
    assert got == {"documents": 2, "facets": {"color": [{"value": "blue", "count": 1}]}}
    shop.delete_document("c")
    assert shop.facets(["color"], filter={"tags": "new"})["facets"]["color"] == [{"value": "red", "count": 1}]


@pytest.mark.parametrize(("kwargs", "why"), [
    ({"fields": []}, "1 to"),
    ({"fields": ["$expires_at"]}, "isn't a metadata key"),
    ({"fields": ["color"], "limit": 0}, "limit"),
    ({"fields": ["color"], "filter": {"color": {"$bad": 1}}}, "bad"),
])
def test_facets_validate(shop, kwargs, why):
    with pytest.raises(ValueError, match=why):
        shop.facets(**kwargs)


def test_facets_over_http_and_the_cli(shop, monkeypatch, capsys):
    monkeypatch.setattr(api.main, "get_store", lambda: shop)
    client = TestClient(api.main.app)
    r = client.post("/facets", json={"fields": ["color"], "limit": 2})
    assert r.json() == {"documents": 4, "facets": {"color": [{"value": "red", "count": 2},
                                                             {"value": "blue", "count": 1}]}}
    assert client.post("/indexes/default/facets", json={"fields": ["tags"], "filter": {"color": "red"}}).json()[
        "facets"]["tags"] == [{"value": "sale", "count": 2}, {"value": "new", "count": 1}]
    assert client.post("/facets", json={"fields": []}).status_code == 422
    out = _run(monkeypatch, capsys, shop, "facets", "--field", "color", "--field", "size", "--limit", "1")
    assert out.split("\n")[:5] == ["Documents: 4", "color:", '         2  "red"', "size:", "         2  42"]


# -- offset and min_score ------------------------------------------------------------------


@pytest.fixture
def many():
    store = _store()
    store.add_documents([(f"d{i}", f"document {i} " + "word " * i) for i in range(30)])
    return store


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_offset_pages_through_the_same_ranking(many, mode):
    full = many.search_with_scores("document word", top_k=20, mode=mode)
    pages = [many.search_with_scores("document word", top_k=5, offset=o, mode=mode) for o in (0, 5, 10, 15)]
    assert [h["doc_id"] for p in pages for h in p] == [h["doc_id"] for h in full]


def test_min_score_drops_weak_matches(many):
    hits = many.search_with_scores("document word", top_k=20)
    cut = hits[7]["score"]
    kept = many.search_with_scores("document word", top_k=20, min_score=cut)
    assert kept == [h for h in hits if h["score"] >= cut] and len(kept) < 20
    assert many.search("document word", min_score=2.0) == []  # cosine is at most 1


def test_offset_and_min_score_apply_after_re_ranking(many):
    class Reverse:  # ranks by doc number, highest first
        def score(self, query, passages):
            import numpy as np

            return np.array([int(p.split()[1]) / 100 for p in passages])

    many._rerankers = {"ms-marco-MiniLM-L6-v2": Reverse()}
    many._reranker = lambda name: many._rerankers[name]
    hits = many.search_with_scores("document word", top_k=3, offset=2, rerank=True, min_score=0.255)
    assert [h["doc_id"] for h in hits] == ["d27", "d26"]  # d29, d28 skipped; d25 (0.25) under min_score
    assert hits[0]["score"] == pytest.approx(0.27)


@pytest.mark.parametrize(("kwargs", "why"), [
    ({"offset": -1}, "offset"),
    ({"offset": 999, "top_k": 2}, "offset \\+ top_k"),
    ({"min_score": float("nan")}, "min_score"),
    ({"min_score": "high"}, "min_score"),
])
def test_offset_and_min_score_validate(many, kwargs, why):
    with pytest.raises(ValueError, match=why):
        many.search_with_scores("x", **kwargs)


def test_offset_and_min_score_over_http_and_the_cli(many, monkeypatch, capsys):
    monkeypatch.setattr(api.main, "get_store", lambda: many)
    client = TestClient(api.main.app)
    want = many.search("document word", top_k=4)[2:]
    assert client.post("/search", json={"query": "document word", "top_k": 2, "offset": 2}).json()["matches"] == want
    batch = client.post("/search/batch", json={"queries": [{"query": "document word", "top_k": 2, "offset": 2},
                                                           {"query": "document word", "min_score": 2}]}).json()
    assert batch["results"][0]["matches"] == want and batch["results"][1]["matches"] == []
    out = _run(monkeypatch, capsys, many, "search", "--query", "document word", "--top-k", "2", "--offset", "2")
    assert out.strip() == f"Matches: {want}"


# -- expiry --------------------------------------------------------------------------------


@pytest.fixture
def clock(monkeypatch):
    """time.time(), movable: clock.now += seconds."""

    class Clock:
        now = time.time()

    monkeypatch.setattr(core.time, "time", lambda: Clock.now)
    return Clock


def test_an_expired_document_is_gone_everywhere(clock):
    client = FakeMinioClient()
    store, other = _store(client), _store(client)
    store.add_document("tmp", "short lived note", {"k": 1}, expires_at=clock.now + 60)
    store.add_document("keep", "long lived note", {"k": 1})
    got = store.get_document("tmp")
    assert got["metadata"] == {"k": 1} and got["expires_at"].endswith("Z")  # the expiry isn't metadata
    assert other.search("short lived note", top_k=2) == ["tmp", "keep"]
    before = REGISTRY.get_sample_value("s3vah_expired_documents_total") or 0
    clock.now += 61
    for s in (store, other):
        assert s.get_document("tmp") is None and s.count_documents() == 1
        assert s.search("short lived note", top_k=2) == ["keep"]
        assert s.search("short", mode="keyword") == []
        assert s.facets(["k"])["facets"]["k"] == [{"value": 1, "count": 1}]
        assert not s.delete_document("tmp")
    assert (REGISTRY.get_sample_value("s3vah_expired_documents_total") or 0) - before == 2  # once per worker
    assert [d["doc_id"] for d in store.list_documents()] == ["keep"]


def test_compaction_removes_expired_documents_from_storage(clock):
    client = FakeMinioClient()
    store = _store(client)
    store.add_documents([(f"t{i}", f"temporary {i}", None, clock.now + 10) for i in range(5)])
    store.add_document("keep", "permanent")
    clock.now += 11
    store.compact()
    clock.now -= 1000  # a fresh reader with a clock behind: nothing left in storage to show it
    assert [d["doc_id"] for d in _store(client).list_documents()] == ["keep"]


def test_replacing_or_updating_a_document_and_its_expiry(clock):
    store = _store()
    store.add_document("a", "text", {"x": 1}, expires_at=clock.now + 60)
    assert store.update_metadata("a", {"y": 2}, merge=True) == {"x": 1, "y": 2}  # expiry kept, and hidden
    assert store.update_metadata("a", {"z": 3}) == {"z": 3}
    assert "expires_at" in store.get_document("a")
    store.add_document("b", "text", expires_at=clock.now + 60)
    store.add_document("b", "text again")  # re-uploaded without one: permanent
    clock.now += 61
    assert store.get_document("a") is None
    assert store.get_document("b") == {"doc_id": "b", "text": "text again", "metadata": {}}


def test_a_reindex_keeps_expiries(clock, monkeypatch):
    monkeypatch.setattr(core, "ALIAS_TTL_S", 0.0)
    store = _store()
    store.add_document("a", "temporary", expires_at=clock.now + 60)
    store.add_document("b", "permanent")
    store.reindex("default", "copy")
    assert "expires_at" in store.get_document("a", index="copy")
    clock.now += 61
    assert store.count_documents("copy") == 1


def test_parse_expiry():
    now = 1_790_000_000.0
    assert parse_expiry(ttl_seconds=30, now=now) == now + 30
    assert parse_expiry(expires_at=now + 5, now=now) == now + 5
    assert parse_expiry(expires_at="2027-01-15T00:00:00Z", now=now) == 1_799_971_200.0
    assert parse_expiry(expires_at="2027-01-15T00:00:00", now=now) == 1_799_971_200.0  # UTC without a zone
    assert parse_expiry(expires_at="2027-01-15T01:00:00+01:00", now=now) == 1_799_971_200.0
    assert parse_expiry(now=now) is None
    for kwargs, why in [({"expires_at": now - 1}, "in the future"), ({"ttl_seconds": 0}, "positive"),
                        ({"expires_at": "soon"}, "ISO 8601"), ({"expires_at": now + 1, "ttl_seconds": 1}, "not both"),
                        ({"expires_at": True}, "unix seconds")]:
        with pytest.raises(ValueError, match=why):
            parse_expiry(now=now, **kwargs)


def test_expiry_over_http_and_the_cli(clock, monkeypatch, capsys):
    store = _store()
    monkeypatch.setattr(api.main, "get_store", lambda: store)
    client = TestClient(api.main.app)
    assert client.post("/upload", json={"doc_id": "a", "text": "t", "ttl_seconds": 60}).status_code == 200
    r = client.post("/upload/bulk", json={"docs": [{"doc_id": "b", "text": "t", "expires_at": "2999-01-01T00:00:00Z"},
                                                   {"doc_id": "c", "text": "t"}]})
    assert r.json()["count"] == 2
    assert client.get("/document/b").json()["expires_at"] == "2999-01-01T00:00:00Z"
    assert "expires_at" not in client.get("/document/c").json()
    listed = {d["doc_id"]: d for d in client.get("/documents").json()["documents"]}
    assert "expires_at" in listed["a"] and "expires_at" not in listed["c"]
    bad = client.post("/upload/bulk", json={"docs": [{"doc_id": "d", "text": "t"},
                                                     {"doc_id": "e", "text": "t", "expires_at": "2001-01-01"}]})
    assert bad.status_code == 400 and "in the future" in bad.json()["detail"]
    assert store.get_document("d") is None  # nothing was written
    _run(monkeypatch, capsys, store, "upload", "--doc-id", "f", "--text", "t", "--ttl", "30")
    assert "expires_at" in store.get_document("f")
    clock.now += 61
    assert sorted(d["doc_id"] for d in store.list_documents()) == ["b", "c"]


# -- S3 Vectors: index modes and metadata configuration -----------------------------------


@pytest.fixture
def svc():
    s = S3VectorsService(FakeMinioClient(), compaction="off")
    s.create_vector_bucket({"vectorBucketName": "bkt"})
    s.create_index({"vectorBucketName": "bkt", "indexName": "idx", "dataType": "float32", "dimension": 2,
                    "distanceMetric": "cosine"})
    s.put_vectors({"vectorBucketName": "bkt", "indexName": "idx", "vectors": [
        {"key": "x", "data": {"float32": [1, 0]}, "metadata": {"body": "solar roof panels"}},
        {"key": "y", "data": {"float32": [0, 1]}, "metadata": {"body": "wind farm"}},
    ]})
    return s


I = {"vectorBucketName": "bkt", "indexName": "idx"}


def _err(fn, req):
    with pytest.raises(S3VectorsError) as e:
        fn(req)
    return e.value.code, e.value.message


def _old_bucket(svc):
    """Make bucket bkt look created before CLASSIC's cutoff."""
    entry, etag = svc._read_bucket("bkt")
    svc._registry._put_conditional(svc._registry_key("bkt"),
                                   core.json.dumps({**entry, "created": CLASSIC_CUTOFF - 1}).encode(), if_match=etag)


def test_indexes_and_buckets_report_their_mode(svc):
    assert svc.get_index(I)["index"]["indexMode"] == "ENHANCED"
    assert svc.get_vector_bucket({"vectorBucketName": "bkt"})["vectorBucket"]["defaultIndexMode"] == "ENHANCED"


def test_classic_only_on_buckets_from_before_the_cutoff(svc):
    assert _err(svc.update_index_mode, {**I, "indexMode": "CLASSIC"})[1].startswith("CLASSIC is only for")
    assert _err(svc.update_index_mode, {**I, "indexMode": "FAST"})[0] == "ValidationException"
    _old_bucket(svc)
    assert svc.update_index_mode({**I, "indexMode": "CLASSIC"}) == {}
    assert svc.get_index(I)["index"]["indexMode"] == "CLASSIC"
    query = {**I, "queryVector": {"float32": [1, 0]}, "topK": 1}
    assert svc.query_vectors(query)["vectors"] == [{"key": "x"}]  # searches the same
    assert "ENHANCED" in _err(svc.query_vectors, {**query, "queryTexts": [{"text": "solar"}]})[1]
    svc.update_index_mode({**I, "indexMode": "ENHANCED"})
    assert "CLASSIC can't" in _err(svc.query_vectors, {**query, "queryMode": "CLASSIC"})[1]


def test_the_default_mode_applies_to_new_indexes_only(svc):
    assert "before September 30" in _err(svc.put_vector_bucket_default_index_mode,
                                         {"vectorBucketName": "bkt", "defaultIndexMode": "CLASSIC"})[1]
    _old_bucket(svc)
    svc.put_vector_bucket_default_index_mode({"vectorBucketName": "bkt", "defaultIndexMode": "CLASSIC"})
    svc.create_index({"vectorBucketName": "bkt", "indexName": "new", "dataType": "float32", "dimension": 2,
                      "distanceMetric": "cosine"})
    assert svc.get_index({"vectorBucketName": "bkt", "indexName": "new"})["index"]["indexMode"] == "CLASSIC"
    assert svc.get_index(I)["index"]["indexMode"] == "ENHANCED"  # unchanged
    texts = {"textSearchConfigurations": [{"metadataKey": "body"}]}
    assert "needs an ENHANCED index" in _err(svc.create_index, {
        "vectorBucketName": "bkt", "indexName": "txt", "dataType": "float32", "dimension": 2,
        "distanceMetric": "cosine", "metadataConfiguration": texts})[1]
    assert _err(svc.put_vector_bucket_default_index_mode, {"vectorBucketName": "nope",
                                                           "defaultIndexMode": "ENHANCED"})[0] == "NotFoundException"


def test_text_search_configurations_can_be_added_and_deleted(svc):
    query = {**I, "queryTexts": [{"metadataKey": "body", "text": "solar"}], "topK": 2}
    assert _err(svc.query_vectors, query)[0] == "ValidationException"  # body isn't searchable yet
    arn = svc.update_metadata_configuration({**I, "add": {"textSearchConfigurations": [
        {"metadataKey": "body", "language": "en"}]}})["indexArn"]
    assert arn == svc.index_arn("bkt", "idx")
    assert svc.get_index(I)["index"]["metadataConfiguration"]["textSearchConfigurations"] == [
        {"metadataKey": "body", "language": "en", "status": "ACTIVE"}]
    assert [v["key"] for v in svc.query_vectors(query)["vectors"]] == ["x"]  # searchable at once
    assert _err(svc.update_metadata_configuration,
                {**I, "add": {"textSearchConfigurations": [{"metadataKey": "body"}]}})[0] == "ConflictException"
    _old_bucket(svc)
    assert "delete them first" in _err(svc.update_index_mode, {**I, "indexMode": "CLASSIC"})[1]
    svc.update_metadata_configuration({**I, "delete": {"textSearchConfigurations": [{"metadataKey": "body"}]}})
    assert "textSearchConfigurations" not in svc.get_index(I)["index"].get("metadataConfiguration", {})
    assert _err(svc.query_vectors, query)[0] == "ValidationException"
    assert _err(svc.update_metadata_configuration, {**I, "delete": {"textSearchConfigurations": [
        {"metadataKey": "body"}]}})[0] == "NotFoundException"
    svc.update_index_mode({**I, "indexMode": "CLASSIC"})
    assert "need an ENHANCED index" in _err(svc.update_metadata_configuration, {**I, "add": {
        "textSearchConfigurations": [{"metadataKey": "body"}]}})[1]


@pytest.mark.parametrize("req", [
    {},
    {"add": {"textSearchConfigurations": [{"metadataKey": "a"}]},
     "delete": {"textSearchConfigurations": [{"metadataKey": "a"}]}},
    {"add": {}},
    {"delete": {"textSearchConfigurations": []}},
    {"add": {"textSearchConfigurations": [{"metadataKey": f"k{i}"} for i in range(11)]}},
])
def test_metadata_configuration_updates_validate(svc, req):
    assert _err(svc.update_metadata_configuration, {**I, **req})[0] == "ValidationException"
    assert _err(svc.update_metadata_configuration, {"vectorBucketName": "bkt", "indexName": "nope",
                                                    "delete": {"textSearchConfigurations": [
                                                        {"metadataKey": "a"}]}})[0] == "NotFoundException"
