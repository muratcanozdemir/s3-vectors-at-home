"""Streaming JSON Lines uploads: vectorstore.ingest, POST /upload/stream and
`bulk-upload` of a JSON Lines file (fake store, no MinIO)."""

import io
import json

import pytest
from fastapi.testclient import TestClient

import api.main
from s3_vectors_at_home import cli
from tests.fakes import FakeEmbedder, FakeMinioClient
from vectorstore import ingest
from vectorstore.core import VectorStore


class CountingStore(VectorStore):
    def __init__(self):
        super().__init__(FakeMinioClient(), FakeEmbedder(), compaction="off")
        self.batches = []

    def add_documents(self, docs, index="default"):
        docs = list(docs)
        self.batches.append([d[0] for d in docs])
        return super().add_documents(docs, index=index)


def _lines(n, start=0):
    return [json.dumps({"doc_id": f"d{i}", "text": f"doc {i}", "metadata": {"i": i}}) for i in range(start, start + n)]


def _ids(store):
    return sorted(d["doc_id"] for d in store.list_documents(limit=1000))


def test_lines_are_written_a_batch_at_a_time():
    store = CountingStore()
    lines = iter([*_lines(5), "", "   ", *_lines(2, start=5)])
    seen = []
    got = ingest.ingest(store, lines, "default", batch_docs=3, progress=lambda n, c: seen.append((n, c)))
    assert got == {"count": 7, "lines": 9}
    assert store.batches == [["d0", "d1", "d2"], ["d3", "d4", "d5"], ["d6"]]
    assert seen == [(3, 3), (8, 6), (9, 7)]
    assert store.get_document("d4")["metadata"] == {"i": 4}


def test_expiry_fields_are_read_per_line():
    store = CountingStore()
    ingest.ingest(store, [json.dumps({"doc_id": "t", "text": "x", "ttl_seconds": 60})], "default")
    assert "expires_at" in store.get_document("t")


def test_a_batch_is_cut_by_bytes_too(monkeypatch):
    monkeypatch.setattr(ingest, "BATCH_BYTES", 100)
    store = CountingStore()
    ingest.ingest(store, _lines(6), "default", batch_docs=100)
    assert len(store.batches) > 1 and sum(map(len, store.batches)) == 6


@pytest.mark.parametrize(("bad", "why"), [
    ("{", "line 4 isn't valid JSON"),
    ('{"doc_id": "x"}', "line 4: expected an object with a \"doc_id\" and a \"text\" string"),
    ('["x"]', "line 4: expected an object"),
    (b"\xff", "line 4 isn't UTF-8"),
    ('{"doc_id": "x", "text": "y", "ttl_seconds": -1}', "line 4: "),
])
def test_a_bad_line_stops_the_upload_after_the_batches_before_it(bad, why):
    store = CountingStore()
    with pytest.raises(ingest.IngestError, match=why) as e:
        ingest.ingest(store, [*_lines(3), bad, *_lines(3, start=3)], "default", batch_docs=2)
    assert (e.value.uploaded, e.value.through_line) == (2, 2)  # the first batch; the line 3 one never written
    assert "(uploaded 2 document(s), through line 2)" in str(e.value)
    assert _ids(store) == ["d0", "d1"]


def test_a_batch_the_store_refuses_is_reported_by_its_lines():
    store = CountingStore()
    lines = [*_lines(2), json.dumps({"doc_id": "bad/id", "text": "x"}), *_lines(1, start=2)]
    with pytest.raises(ingest.IngestError, match="lines 3-4: doc_id") as e:
        ingest.ingest(store, lines, "default", batch_docs=2)
    assert (e.value.uploaded, e.value.through_line) == (2, 2)


def test_skip_resumes_after_a_line():
    store = CountingStore()
    got = ingest.ingest(store, _lines(5), "default", batch_docs=2, skip=3)
    assert got == {"count": 2, "lines": 5} and _ids(store) == ["d3", "d4"]


@pytest.mark.parametrize(("kwargs", "why"), [({"batch_docs": 0}, "batch size"), ({"skip": -1}, "skip")])
def test_options_validate(kwargs, why):
    with pytest.raises(ValueError, match=why):
        ingest.ingest(CountingStore(), [], "default", **kwargs)


def test_a_line_too_long_is_refused(monkeypatch):
    monkeypatch.setattr(ingest, "MAX_LINE_BYTES", 10)
    with pytest.raises(ingest.IngestError, match="line 1 is longer than"):
        ingest.ingest(CountingStore(), _lines(1), "default")


# -- over HTTP ---------------------------------------------------------------------------------


@pytest.fixture
def http(monkeypatch):
    store = CountingStore()
    monkeypatch.setattr(api.main, "get_store", lambda: store)
    return store, TestClient(api.main.app)


def test_upload_stream_reads_the_body_as_it_comes(http):
    store, client = http

    def body():  # in pieces that split lines anywhere
        data = ("\n".join(_lines(5)) + "\n\n" + _lines(1, start=5)[0]).encode()
        for i in range(0, len(data), 7):
            yield data[i:i + 7]

    r = client.post("/upload/stream?batch_size=2", content=body(), headers={"content-type": "application/x-ndjson"})
    assert r.status_code == 200 and r.json() == {"status": "ok", "count": 6, "lines": 7}
    assert store.batches == [["d0", "d1"], ["d2", "d3"], ["d4", "d5"]]
    store.create_index("other")
    r = client.post("/indexes/other/upload/stream", content="\n".join(_lines(2)))
    assert r.json()["count"] == 2 and store.count_documents("other") == 2


def test_upload_stream_reports_how_far_it_got(http):
    store, client = http
    r = client.post("/upload/stream?batch_size=2", content="\n".join([*_lines(2), "nope", *_lines(2, start=2)]))
    assert r.status_code == 400
    assert r.json()["uploaded"] == 2 and r.json()["through_line"] == 2
    assert "line 3 isn't valid JSON" in r.json()["detail"]
    r = client.post("/upload/stream?skip_lines=3", content="\n".join([*_lines(2), "nope", *_lines(2, start=2)]))
    assert r.json() == {"status": "ok", "count": 2, "lines": 5} and _ids(store) == ["d0", "d1", "d2", "d3"]
    assert client.post("/indexes/missing/upload/stream", content=_lines(1)[0]).status_code == 404
    assert client.post("/upload/stream?batch_size=0", content="").status_code == 422
    assert client.post("/upload/stream", content="").json() == {"status": "ok", "count": 0, "lines": 0}


# -- the CLI ---------------------------------------------------------------------------------


def _run(monkeypatch, capsys, store, *argv, stdin=None):
    monkeypatch.setattr(cli, "get_store", lambda: store)
    monkeypatch.setattr("sys.argv", ["s3-vectors-cli", *argv])
    if stdin is not None:
        monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    cli.main()
    return capsys.readouterr()


def test_bulk_upload_streams_a_json_lines_file(monkeypatch, capsys, tmp_path):
    store = CountingStore()
    path = tmp_path / "docs.jsonl"
    path.write_text("\n".join(_lines(5)) + "\n")
    got = _run(monkeypatch, capsys, store, "bulk-upload", "--file", str(path), "--batch-size", "2")
    assert got.out == "Bulk uploaded 5 documents.\n" and "5 lines, 5 documents" in got.err
    assert store.batches == [["d0", "d1"], ["d2", "d3"], ["d4"]]
    got = _run(monkeypatch, capsys, store, "bulk-upload", "--file", "-", stdin="\n" + _lines(1, start=9)[0])
    assert got.out == "Bulk uploaded 1 documents.\n" and store.get_document("d9")


def test_a_json_list_is_still_read_whole(monkeypatch, capsys, tmp_path):
    store = CountingStore()
    path = tmp_path / "docs.json"
    path.write_text("  \n" + json.dumps([json.loads(line) for line in _lines(3)]))
    assert _run(monkeypatch, capsys, store, "bulk-upload", "--file", str(path)).out == "Bulk uploaded 3 documents.\n"
    assert store.batches == [["d0", "d1", "d2"]]
    monkeypatch.setattr("sys.argv", ["s3-vectors-cli", "bulk-upload", "--file", str(path), "--skip-lines", "1"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "--skip-lines applies to JSON Lines" in capsys.readouterr().err


def test_bulk_upload_says_how_to_resume(monkeypatch, capsys, tmp_path):
    store = CountingStore()
    path = tmp_path / "docs.jsonl"
    path.write_text("\n".join([*_lines(2), "{oops", *_lines(2, start=2)]))
    monkeypatch.setattr(cli, "get_store", lambda: store)
    monkeypatch.setattr("sys.argv", ["s3-vectors-cli", "bulk-upload", "--file", str(path), "--batch-size", "2"])
    with pytest.raises(SystemExit) as e:
        cli.main()
    err = capsys.readouterr().err
    assert e.value.code == 1
    assert "line 3 isn't valid JSON" in err and "add --skip-lines 2" in err
    path.write_text("\n".join([*_lines(2), "{}", *_lines(2, start=2)]))  # fix by skipping line 3 too
    assert "Bulk uploaded 2" in _run(monkeypatch, capsys, store, "bulk-upload", "--file", str(path),
                                     "--skip-lines", "3").out
    assert _ids(store) == ["d0", "d1", "d2", "d3"]
