"""Search by example (`like`), grouping (`group_by`), diversifying (MMR) and
the `eval` command (fake store, no MinIO)."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main
from s3_vectors_at_home import cli
from tests.fakes import FakeEmbedder, FakeMinioClient
from vectorstore import core, evaluate
from vectorstore.core import VectorStore


class PlannedEmbedder(FakeEmbedder):
    """FakeEmbedder, except for the texts in `plan`, embedded as the (unit
    length) vectors it gives them: so tests can say what is close to what."""

    dim = 4

    def __init__(self, plan: dict[str, list[float]], window=None):
        super().__init__(window)
        self.plan = plan
        self.encoded = []

    def encode(self, texts, normalize_embeddings=True):
        self.encoded.extend(texts)
        rows = [np.array(self.plan[t], dtype=np.float32) if t in self.plan else super().encode([t])[0]
                for t in texts]
        return np.array([r / np.linalg.norm(r) for r in rows], dtype=np.float32)


def _store(plan, window=None, **kw):
    embedder = PlannedEmbedder(plan, window)
    store = VectorStore(FakeMinioClient(), embedder, compaction="off", **kw)
    store.embedder = embedder
    return store


def _ids(hits):
    return [h["doc_id"] for h in hits]


def _run(monkeypatch, capsys, store, *argv):
    monkeypatch.setattr(cli, "get_store", lambda: store)
    monkeypatch.setattr("sys.argv", ["s3-vectors-cli", *argv])
    cli.main()
    return capsys.readouterr().out


# -- like ------------------------------------------------------------------------------------


@pytest.fixture
def pets():
    store = _store({"cat": [1, 0.1, 0, 0], "kitten": [1, 0.2, 0, 0], "lion": [1, 0.6, 0, 0],
                    "rocket": [0, 0, 1, 0], "orbit": [0, 0, 1, 0.3], "space cat": [-0.5, 0, 3, 0]})
    store.add_documents([(t, t, {"kind": "space" if t in ("rocket", "orbit") else "pet"})
                         for t in ("cat", "kitten", "lion", "rocket", "orbit")])
    store.embedder.encoded.clear()
    return store


def test_like_finds_documents_close_to_one_without_embedding(pets):
    hits = pets.search_with_scores(None, top_k=2, like="cat")
    assert _ids(hits) == ["kitten", "lion"]  # cat itself left out
    assert hits[0]["score"] > 0.99 and pets.embedder.encoded == []
    assert _ids(pets.search_with_scores(None, top_k=2, like="rocket", filter={"kind": "pet"})) == ["cat", "kitten"]
    assert sorted(pets.search(None, top_k=10, like="cat")) == ["kitten", "lion", "orbit", "rocket"]  # all but cat


def test_like_with_a_query_searches_their_sum(pets):
    # "space cat" pulls the cat towards rocket and orbit
    assert _ids(pets.search_with_scores("space cat", top_k=2, like="cat")) == ["rocket", "orbit"]
    assert _ids(pets.search_with_scores("space cat", top_k=2, like="cat", mode="hybrid"))[0] in ("rocket", "kitten")


def test_like_a_chunked_document_uses_the_mean_of_its_chunks():
    store = _store({"aa": [1, 0, 0, 0], "bb": [0, 1, 0, 0], "ab": [1, 1, 0, 0.2], "a": [1, 0, 0, 0.3],
                    "b": [0, 1, 0, 0.3]}, window=1)
    store._chunk_overlap = 0
    store.add_documents([("long", "aa bb"), ("ab", "ab"), ("a", "a"), ("b", "b")])
    assert len(store._ensure("default").state.docs[store._ensure("default").state.by_id["long"]]["labels"]) == 1
    assert store.search(None, top_k=1, like="long") == ["ab"]


@pytest.mark.parametrize(("kwargs", "why"), [
    ({"like": "nope"}, "no document 'nope'"),
    ({"like": "cat", "mode": "keyword", "query": "cat"}, "use mode vector or hybrid"),
    ({"like": "cat", "mode": "hybrid"}, "hybrid needs one"),
    ({}, "give a query, or like"),
    ({"like": "cat", "rerank": True}, "rerank reads the query"),
    ({"like": ""}, "like must be a doc_id"),
])
def test_like_validates(pets, kwargs, why):
    with pytest.raises(ValueError, match=why):
        pets.search_with_scores(kwargs.pop("query", None), **kwargs)


# -- group_by --------------------------------------------------------------------------------


@pytest.fixture
def chunks():
    """20 chunks of book "big", closest to the query, then one chunk each of
    books "b0".."b9", then 3 documents without a book."""
    plan, docs = {"q": [1, 0, 0, 0]}, []
    for i in range(20):
        plan[f"big {i}"] = [1, 0.01 * i, 0, 0]
        docs.append((f"big-{i}", f"big {i}", {"book": "big", "page": i}))
    for i in range(10):
        plan[f"small {i}"] = [1, 0.5 + 0.01 * i, 0, 0]
        docs.append((f"b{i}", f"small {i}", {"book": f"b{i}"}))
    for i in range(3):
        plan[f"loose {i}"] = [1, 0.8 + 0.01 * i, 0, 0]
        docs.append((f"loose-{i}", f"loose {i}", {}))
    store = _store(plan)
    store.add_documents(docs)
    return store


def test_group_by_keeps_the_best_of_each_value(chunks):
    assert chunks.search("q", top_k=3) == ["big-0", "big-1", "big-2"]
    assert chunks.search("q", top_k=3, group_by="book") == ["big-0", "b0", "b1"]
    assert chunks.search("q", top_k=4, group_by="book", group_size=2) == ["big-0", "big-1", "b0", "b1"]
    assert chunks.search("q", top_k=2, group_by="book", offset=10) == ["b9", "loose-0"]


def test_documents_without_the_key_are_each_their_own_group(chunks):
    got = chunks.search("q", top_k=20, group_by="book")
    assert got == ["big-0", *(f"b{i}" for i in range(10)), "loose-0", "loose-1", "loose-2"]  # all there is


def test_group_by_looks_further_when_one_group_fills_the_first_candidates(chunks, monkeypatch):
    calls = []
    search = core._IndexState.search

    def spy(self, q, k, *a):
        calls.append(k)
        return search(self, q, k, *a)

    monkeypatch.setattr(core._IndexState, "search", spy)
    assert chunks.search("q", top_k=3, group_by="page", group_size=1)[:1] == ["big-0"]
    assert chunks.search("q", top_k=5, group_by="book", filter={"book": {"$in": ["big", "b3"]}}) == ["big-0", "b3"]
    calls.clear()
    monkeypatch.setattr(core, "GROUP_SCAN_LIMIT", 10_000)
    assert len(chunks.search("q", top_k=3, group_by="book")) == 3
    assert calls == [12, 24]  # the first 12 are all "big": twice as many have 3 books


def test_group_by_stops_at_the_scan_limit(chunks, monkeypatch):
    monkeypatch.setattr(core, "GROUP_SCAN_LIMIT", 8)
    assert chunks.search("q", top_k=3, group_by="book") == ["big-0"]  # the first 8 are all "big"


def test_group_by_lists_and_types_are_values(monkeypatch):
    store = _store({"q": [1, 0, 0, 0]})
    store.add_documents([("t", "x1", {"k": True}), ("one", "x2", {"k": 1}), ("l1", "x3", {"k": ["a", "b"]}),
                         ("l2", "x4", {"k": ["a", "b"]})])
    assert len(store.search("q", top_k=10, group_by="k")) == 3  # true and 1 apart; the lists alike


@pytest.mark.parametrize(("kwargs", "why"), [
    ({"group_by": "$x"}, "group_by must be a metadata key"),
    ({"group_by": "book", "group_size": 0}, "group_size must be between 1 and 100"),
    ({"group_by": "book", "group_size": True}, "group_size must be between"),
])
def test_group_by_validates(chunks, kwargs, why):
    with pytest.raises(ValueError, match=why):
        chunks.search("q", **kwargs)


# -- diversify -------------------------------------------------------------------------------


@pytest.fixture
def dupes():
    plan = {"q": [1, 0, 0, 0], "a": [1, 0.05, 0, 0], "a copy": [1, 0.051, 0, 0], "a copy 2": [1, 0.052, 0, 0],
            "b": [1, 0, 0.4, 0], "c": [1, 0, 0, -0.5]}
    store = _store(plan)
    store.add_documents([(t, t) for t in plan if t != "q"])
    return store


def test_diversify_sinks_near_duplicates(dupes):
    plain = dupes.search_with_scores("q", top_k=3)
    assert _ids(plain) == ["a", "a copy", "a copy 2"]
    diverse = dupes.search_with_scores("q", top_k=3, diversify=True)
    assert _ids(diverse) == ["a", "b", "c"]
    assert diverse[1]["score"] == dupes.search_with_scores("q", top_k=4)[3]["score"]  # scores unchanged
    assert "_vector" not in diverse[0]
    assert _ids(dupes.search_with_scores("q", top_k=3, diversify=0)) == _ids(plain)
    assert _ids(dupes.search_with_scores("q", top_k=2, diversify=True, offset=1)) == ["b", "c"]


def test_a_low_weight_diversifies_less(dupes):
    assert _ids(dupes.search_with_scores("q", top_k=3, diversify=0.05)) == ["a", "a copy", "a copy 2"]
    assert _ids(dupes.search_with_scores("q", top_k=5, diversify=1.0))[:3] == ["a", "c", "b"]


def test_diversify_with_rerank_keyword_and_group_by():
    from tests.test_rerank import FakeReranker

    ref = []
    reranker = FakeReranker(ref)
    plan = {"red apple": [1, 0, 0, 0], "red apple pie": [1, 0.01, 0, 0], "green apple": [1, 0, 1, 0],
            "apple": [1, 0, 0.1, 0]}
    store = _store(plan, reranker_factory=lambda name: reranker)
    ref.append(store)
    store.add_documents([(t.replace(" ", "-"), t, {"color": t.split()[0]}) for t in plan if t != "apple"])
    hits = store.search_with_scores("apple", top_k=2, rerank=True, diversify=True)
    assert len(reranker.calls[0][1]) == 3 and "passage" not in hits[0] and "_vector" not in hits[0]
    assert _ids(hits) == ["red-apple", "green-apple"]  # re-ranked alike, so diversity decides: not the pie
    keyword = store.search_with_scores("apple", top_k=2, mode="keyword", diversify=True)
    assert "green-apple" in _ids(keyword)
    assert _ids(store.search_with_scores("apple", top_k=3, group_by="color", diversify=True)) != []


@pytest.mark.parametrize("value", [1.5, -0.1, "yes"])
def test_diversify_validates(dupes, value):
    with pytest.raises(ValueError, match="diversify must be true, false or a weight from 0 to 1"):
        dupes.search("q", diversify=value)


# -- over HTTP and the CLI -------------------------------------------------------------------


def test_like_group_by_and_diversify_over_http(pets, chunks, monkeypatch):
    monkeypatch.setattr(api.main, "get_store", lambda: pets)
    client = TestClient(api.main.app)
    r = client.post("/search", json={"like": "cat", "top_k": 2})
    assert r.status_code == 200 and r.json()["matches"] == ["kitten", "lion"]
    r = client.post("/search/batch", json={"queries": [{"like": "rocket", "top_k": 1}, {"query": "cat", "top_k": 1}]})
    assert [b["matches"] for b in r.json()["results"]] == [["orbit"], ["cat"]]
    r = client.post("/search", json={"like": "nope"})
    assert r.status_code == 400 and "no document 'nope'" in r.json()["detail"]
    assert client.post("/search", json={}).status_code == 400
    monkeypatch.setattr(api.main, "get_store", lambda: chunks)
    r = client.post("/search", json={"query": "q", "top_k": 3, "group_by": "book", "diversify": 0.2})
    assert r.status_code == 200 and len({m.split("-")[0] for m in r.json()["matches"]}) == 3
    assert client.post("/search", json={"query": "q", "group_size": 101}).status_code == 422
    assert client.post("/search", json={"query": "q", "diversify": 2}).status_code == 400


def test_like_group_by_and_diversify_in_the_cli(pets, chunks, monkeypatch, capsys):
    assert _run(monkeypatch, capsys, pets, "search", "--like", "cat", "--top-k", "2") == \
        "Matches: ['kitten', 'lion']\n"
    out = _run(monkeypatch, capsys, chunks, "search", "--query", "q", "--top-k", "3", "--group-by", "book",
               "--group-size", "2", "--scores")
    assert [line.split()[1] for line in out.splitlines()] == ["big-0", "big-1", "b0"]
    assert "Matches:" in _run(monkeypatch, capsys, chunks, "search", "--query", "q", "--diversify")
    assert "Matches:" in _run(monkeypatch, capsys, chunks, "search", "--query", "q", "--diversify", "0.9")
    monkeypatch.setattr("sys.argv", ["s3-vectors-cli", "search", "--top-k", "2"])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 1 and "give a query, or like" in capsys.readouterr().err


# -- eval ------------------------------------------------------------------------------------


def test_the_measures():
    relevant = {"a": 1, "b": 1}
    assert evaluate.score(["a", "x", "b"], relevant, 3) == {
        "recall": 1.0, "mrr": 1.0, "ndcg": pytest.approx((1 + 1 / 2) / (1 + 1 / np.log2(3)))}
    assert evaluate.score(["x", "a"], relevant, 2) == {
        "recall": 0.5, "mrr": 0.5, "ndcg": pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))}
    assert evaluate.score(["x", "y", "a"], relevant, 2) == {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0}
    graded = {"best": 3, "ok": 1}
    assert evaluate.ndcg(["best", "ok"], graded, 2) == 1.0
    assert evaluate.ndcg(["ok", "best"], graded, 2) == pytest.approx((1 + 7 / np.log2(3)) / (7 + 1 / np.log2(3)))


def test_load_judgments():
    lines = ['{"query": "q1", "relevant": ["a", "b"]}', "", '{"query": "q2", "relevant": {"a": 2}, "filter": {"x": 1}}']
    assert evaluate.load_judgments(lines) == [
        {"query": "q1", "relevant": {"a": 1, "b": 1}, "filter": None},
        {"query": "q2", "relevant": {"a": 2}, "filter": {"x": 1}},
    ]
    for bad, why in [("{", "line 1: not valid JSON"), ('{"relevant": ["a"]}', "query"),
                     ('{"query": "q", "relevant": []}', "relevant"), ('{"query": "q", "relevant": {"a": 0}}', "above 0"),
                     ('{"query": "q", "relevant": {"a": true}}', "relevant"), ("", "no judgments")]:
        with pytest.raises(ValueError, match=why):
            evaluate.load_judgments([bad])


def test_evaluate_runs_every_query(pets, monkeypatch):
    monkeypatch.setattr(evaluate, "MAX_BATCH_QUERIES", 2)  # batches of 2: 3 queries in 2 calls
    judgments = evaluate.load_judgments([json.dumps({"query": q, "relevant": rel}) for q, rel in
                                         [("cat", ["cat", "kitten"]), ("rocket", ["orbit"]), ("lion", ["nope"])]])
    got = evaluate.evaluate(pets, judgments, "default", top_k=2)
    assert got["queries"] == 3 and got["mode"] == "vector" and got["rerank"] is False
    assert got["recall"] == pytest.approx((1 + 1 + 0) / 3)
    assert got["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert got["ms_per_query"] > 0


def test_eval_in_the_cli_compares_configurations(pets, monkeypatch, capsys, tmp_path):
    pets.create_index("other")
    pets.add_documents([("cat", "rocket")], index="other")
    path = tmp_path / "judgments.jsonl"
    path.write_text('{"query": "cat", "relevant": ["cat"]}\n{"query": "kitten", "relevant": {"kitten": 2}}\n')
    out = _run(monkeypatch, capsys, pets, "eval", "--file", str(path), "--index", "default", "--index", "other",
               "--mode", "vector", "--mode", "keyword", "--top-k", "1")
    lines = out.splitlines()
    assert lines[0] == "2 queries, k=1"
    assert lines[1].split() == ["index", "mode", "rerank", "recall@1", "mrr@1", "ndcg@1", "ms/query"]
    assert [line.split()[:6] for line in lines[2:]] == [
        ["default", "vector", "no", "1.000", "1.000", "1.000"],
        ["default", "keyword", "no", "1.000", "1.000", "1.000"],
        ["other", "vector", "no", "0.500", "0.500", "0.500"],
        ["other", "keyword", "no", "0.000", "0.000", "0.000"],
    ]
    rows = json.loads(_run(monkeypatch, capsys, pets, "eval", "--file", str(path), "--json"))
    assert [(r["index"], r["mode"], r["recall"]) for r in rows] == [("default", "vector", 1.0)]


def test_eval_with_rerank_adds_a_re_ranked_row(pets, monkeypatch, capsys, tmp_path):
    from tests.test_rerank import FakeReranker

    ref = [pets]
    pets._reranker_factory = lambda name: FakeReranker(ref)
    path = tmp_path / "j.jsonl"
    path.write_text('{"query": "cat", "relevant": ["cat"]}\n')
    rows = json.loads(_run(monkeypatch, capsys, pets, "eval", "--file", str(path), "--rerank", "--json"))
    assert [r["rerank"] for r in rows] == [False, True] and rows[1]["recall"] == 1.0


def test_eval_reports_a_bad_file(pets, monkeypatch, capsys, tmp_path):
    path = tmp_path / "j.jsonl"
    path.write_text('{"query": "cat"}\n')
    monkeypatch.setattr(cli, "get_store", lambda: pets)
    monkeypatch.setattr("sys.argv", ["s3-vectors-cli", "eval", "--file", str(path)])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 1 and "line 1" in capsys.readouterr().err
