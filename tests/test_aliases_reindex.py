"""Index aliases and reindexing: aliases resolve everywhere an index name
goes, move atomically, can't clash with indexes; reindexing copies an index
under a new model or settings, catches up with writes made during the copy,
then moves an alias (fake store, no MinIO)."""

import pytest
from fastapi.testclient import TestClient

import api.main
from s3_vectors_at_home import cli
from tests.fakes import FakeEmbedder, FakeMinioClient
from vectorstore import backup as bk
from vectorstore import core
from vectorstore.core import (
    IndexNotFoundError,
    IndexWriteConflictError,
    NameTakenError,
    VectorStore,
)

MULTI = "paraphrase-multilingual-MiniLM-L12-v2"


class Embedder12(FakeEmbedder):
    dim = 12
    name = MULTI


def _factory(name):
    return Embedder12() if name == MULTI else FakeEmbedder()


@pytest.fixture(autouse=True)
def no_alias_cache(monkeypatch):
    monkeypatch.setattr(core, "ALIAS_TTL_S", 0.0)


def _store(client=None):
    return VectorStore(client or FakeMinioClient(), FakeEmbedder(), compaction="off", embedder_factory=_factory)


def _docs(store, index):
    """{doc_id: (text, metadata)} of every document in `index`."""
    ids = [d["doc_id"] for d in store.list_documents(limit=1000, index=index)]
    return {d: (store.get_document(d, index=index)["text"], store.get_document(d, index=index)["metadata"]) for d in ids}


# -- aliases -----------------------------------------------------------------------------


def test_an_alias_works_wherever_an_index_name_does():
    store = _store()
    store.create_index("papers-v1")
    store.set_alias("papers", "papers-v1")
    store.add_document("a", "attention is all you need", {"year": 2017}, index="papers")
    assert store.count_documents("papers-v1") == 1
    assert store.search("attention is all you need", index="papers") == ["a"]
    assert store.get_document("a", index="papers")["metadata"] == {"year": 2017}
    assert store.index_stats("papers")["documents"] == 1
    store.update_metadata("a", {"year": 2018}, index="papers")
    assert store.delete_document("a", index="papers") and store.count_documents("papers-v1") == 0
    assert store.list_aliases() == {"papers": "papers-v1"}
    assert store.delete_alias("papers") and not store.delete_alias("papers")
    with pytest.raises(IndexNotFoundError):
        store.count_documents("papers")


def test_moving_an_alias_is_seen_by_other_workers():
    client = FakeMinioClient()
    one, two = _store(client), _store(client)
    for name, doc in (("v1", "old"), ("v2", "new")):
        one.create_index(name)
        one.add_document(doc, doc, index=name)
    one.set_alias("live", "v1")
    assert two.search("old", index="live") == ["old"]
    one.set_alias("live", "v2")
    assert two.search("new", index="live") == ["new"]  # TTL 0 here; 1 s in production


def test_aliases_and_indexes_cant_share_names():
    store = _store()
    store.create_index("real")
    store.set_alias("nick", "real")
    with pytest.raises(NameTakenError, match="is an index"):
        store.set_alias("real", "real")
    with pytest.raises(NameTakenError, match="is an alias"):
        store.create_index("nick")
    with pytest.raises(NameTakenError, match="point to 'real'"):
        store.delete_index("real")
    with pytest.raises(NameTakenError, match="delete the alias"):
        store.delete_index("nick")
    with pytest.raises(NameTakenError, match="is an alias"):
        store.set_alias("other", "nick")  # no alias of an alias
    with pytest.raises(IndexNotFoundError):
        store.set_alias("other", "missing")
    with pytest.raises(NameTakenError):
        store.set_alias("default", "real")
    store.delete_alias("nick")
    store.delete_index("real")


def test_s3_vectors_stores_have_no_aliases():
    raw = VectorStore(FakeMinioClient(), None, compaction="off", default_index=None, raw_vectors=True)
    with pytest.raises(ValueError, match="only text indexes"):
        raw.set_alias("a", "b")


# -- reindexing --------------------------------------------------------------------------


def _filled():
    store = _store()
    store.create_index("src", search={"mode": "exact", "precision": "float16"})
    store.add_documents([(f"d{i}", f"document number {i}", {"i": i}) for i in range(600)], index="src")
    return store


def test_reindex_copies_everything_under_a_new_model_and_moves_the_alias():
    store = _filled()
    store.set_alias("live", "src")
    result = store.reindex("live", "dst", model=MULTI, alias="live")
    assert result["source"] == "src" and result["documents"] == 600 and result["passes"] == 2
    info = store.index_info("dst")
    assert info["model"] == MULTI and info["dim"] == 12 and info["search"]["precision"] == "float16"  # kept
    assert _docs(store, "dst") == _docs(store, "src")
    assert store.list_aliases() == {"live": "dst"}
    assert store.search("document number 7", index="live", top_k=1) == ["d7"]


def test_reindex_takes_new_search_settings():
    store = _filled()
    store.reindex("src", "ann", search={"mode": "approximate", "m": 16})
    assert store.index_info("ann")["search"]["mode"] == "approximate"
    assert store.index_info("ann")["search"]["m"] == 16
    assert "precision" not in store.index_info("ann")["search"]  # a new search setting starts from float32


def test_writes_during_a_reindex_are_caught_up():
    store = _filled()
    writes = iter([
        lambda: store.add_document("new", "added during the copy", index="src"),
        lambda: store.add_document("d1", "changed during the copy", {"i": -1}, index="src"),
        lambda: store.delete_document("d2", index="src"),
        lambda: store.update_metadata("d3", {"tag": "x"}, index="src"),
    ])

    def progress(done, total):
        write = next(writes, None)
        if write:
            write()

    result = store.reindex("src", "dst", progress=progress, batch_size=200)
    assert _docs(store, "dst") == _docs(store, "src")
    assert result["passes"] >= 2 and "d2" not in _docs(store, "dst")
    assert store.search("changed during the copy", index="dst", top_k=1) == ["d1"]


def test_a_source_that_never_settles_doesnt_move_the_alias(monkeypatch):
    monkeypatch.setattr(core, "REINDEX_ROUNDS", 2)
    store = _filled()
    store.set_alias("live", "src")
    n = iter(range(10**6))
    with pytest.raises(IndexWriteConflictError, match="kept changing"):
        store.reindex("src", "dst", alias="live",
                      progress=lambda *_: store.add_document(f"x{next(n)}", "more", index="src"))
    assert store.list_aliases() == {"live": "src"}


def test_reindex_refuses_an_existing_target_or_an_index_as_the_alias():
    store = _filled()
    store.create_index("taken")
    with pytest.raises(core.IndexAlreadyExistsError):
        store.reindex("src", "taken")
    with pytest.raises(NameTakenError):
        store.reindex("src", "dst", alias="taken")
    assert "dst" not in store.list_indexes()


# -- the HTTP API, the CLI, backups ------------------------------------------------------------------


def test_the_http_api(monkeypatch):
    store = _filled()
    monkeypatch.setattr(api.main, "get_store", lambda: store)
    client = TestClient(api.main.app)
    assert client.put("/aliases/live", json={"index": "src"}).json() == {"alias": "live", "index": "src"}
    assert client.get("/aliases").json() == {"aliases": {"live": "src"}}
    assert client.get("/indexes").json()["aliases"] == {"live": "src"}
    assert client.get("/indexes/live/status").json()["document_count"] == 600
    r = client.post("/indexes/live/reindex", json={"target": "dst", "model": MULTI, "alias": "live",
                                                    "search": "approximate", "m": 16})
    assert r.status_code == 200 and r.json()["documents"] == 600
    assert store.index_info("dst")["search"]["m"] == 16 and store.index_info("dst")["model"] == MULTI
    assert client.get("/indexes/live/status").json()["embedding_model"] == MULTI
    assert client.delete("/indexes/dst").status_code == 409
    assert client.put("/aliases/src", json={"index": "dst"}).status_code == 409
    assert client.put("/aliases/x", json={"index": "missing"}).status_code == 404
    assert client.delete("/aliases/live").json() == {"status": "deleted", "alias": "live"}
    assert client.delete("/aliases/live").status_code == 404
    bad = client.post("/indexes/src/reindex", json={"target": "e", "search": "exact", "m": 8})
    assert bad.status_code == 400


def test_the_cli(monkeypatch, capsys):
    store = _filled()
    monkeypatch.setattr(cli, "get_store", lambda: store)

    def run(*argv):
        monkeypatch.setattr("sys.argv", ["s3-vectors-cli", *argv])
        cli.main()
        return capsys.readouterr()

    assert "Alias live -> src" in run("aliases", "set", "live", "src").out
    out = run("reindex", "live", "dst", "--precision", "int8", "--alias", "live")
    assert "600 documents" in out.out and "alias live now points to it" in out.out and "600 / 600" in out.err
    assert store.index_info("dst")["search"]["precision"] == "int8"
    assert run("aliases", "list").out.strip() == "live -> dst"
    assert "Deleted alias live" in run("aliases", "delete", "live").out
    assert run("aliases", "list").out.strip() == "No aliases."


def test_backups_keep_aliases(tmp_path):
    client = FakeMinioClient()
    store = _store(client)
    store.create_index("v1")
    store.add_document("a", "text", index="v1")
    store.set_alias("live", "v1")
    bk.backup(client, core.BUCKET, tmp_path / "b", log=lambda *_: None)
    fresh = FakeMinioClient()
    logged = []
    bk.restore(fresh, core.BUCKET, tmp_path / "b", log=logged.append)
    assert _store(fresh).list_aliases() == {"live": "v1"} and "alias live -> v1" in logged
    # An alias the bucket has already is kept, unless --replace.
    other = FakeMinioClient()
    o = _store(other)
    o.create_index("elsewhere")
    o.set_alias("live", "elsewhere")
    logged.clear()
    bk.restore(other, core.BUCKET, tmp_path / "b", only=["v1"], log=logged.append)
    assert _store(other).list_aliases() == {"live": "elsewhere"} and any("kept alias live" in m for m in logged)
    bk.restore(other, core.BUCKET, tmp_path / "b", only=["v1"], replace=True, log=lambda *_: None)
    assert _store(other).list_aliases() == {"live": "v1"}
