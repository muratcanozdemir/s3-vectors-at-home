"""/metrics, the access log, request ids and log formats (fake store, no MinIO)."""

import io
import json
import logging
import os
import subprocess
import sys
import textwrap

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import api.main
from tests.fakes import FakeEmbedder, FakeMinioClient
from vectorstore import core, logs
from vectorstore.core import VectorStore


def value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture
def store(monkeypatch):
    s = VectorStore(FakeMinioClient(), FakeEmbedder(window=4), compaction="inline")
    monkeypatch.setattr(api.main, "get_store", lambda: s)
    return s


@pytest.fixture
def client(store):
    return TestClient(api.main.app, raise_server_exceptions=False)


@pytest.fixture
def log_lines(monkeypatch):
    """Configure logging into a buffer; returns a function giving the lines so far."""
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stderr", buf)
    monkeypatch.setenv("S3VAH_LOG_FORMAT", "json")
    monkeypatch.setenv("S3VAH_LOG_LEVEL", "INFO")
    logs.configure()
    yield lambda: [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
    monkeypatch.undo()
    logs.configure()


# -- /metrics -----------------------------------------------------------------


def test_metrics_label_requests_by_route_template_not_raw_path(client):
    route = "/indexes/{index}/search"
    before = value("s3vah_http_requests_total", method="POST", route=route, status="200")
    client.post("/indexes", json={"name": "papers"})
    client.post("/indexes/papers/upload", json={"doc_id": "a", "text": "graph networks"})
    assert client.post("/indexes/papers/search", json={"query": "graph"}).status_code == 200
    assert value("s3vah_http_requests_total", method="POST", route=route, status="200") == before + 1
    client.get("/no/such/path/12345")
    body = client.get("/metrics").text
    assert 'route="/no/such/path/12345"' not in body
    assert 'route="<unmatched>",status="404"' in body
    assert "s3vah_http_request_duration_seconds_bucket" in body
    assert client.get("/metrics").headers["content-type"].startswith("text/plain")


def test_store_operations_are_counted(client, store):
    commits = value("s3vah_index_commits_total", result="committed")
    texts = value("s3vah_embedded_texts_total", model="all-MiniLM-L6-v2")
    exact = value("s3vah_searches_total", search="exact")
    puts = value("s3vah_object_store_requests_total", operation="put", result="ok")
    client.post("/upload/bulk", json={"docs": [{"doc_id": f"d{i}", "text": f"text {i}"} for i in range(3)]})
    client.post("/search/batch", json={"queries": [{"query": "text 1"}, {"query": "text 2"}]})
    assert value("s3vah_index_commits_total", result="committed") == commits + 1
    assert value("s3vah_embedded_texts_total", model="all-MiniLM-L6-v2") >= texts + 5
    assert value("s3vah_searches_total", search="exact") == exact + 2
    assert value("s3vah_object_store_requests_total", operation="put", result="ok") > puts
    assert value("s3vah_index_cache_bytes") > 0


def test_approximate_searches_and_graph_builds_are_labelled(monkeypatch):
    from vectorstore import vectors

    monkeypatch.setattr(vectors, "MIN_GRAPH_VECTORS", 2)  # build a graph for a handful of vectors
    built = value("s3vah_graph_builds_total", result="built")
    approx = value("s3vah_searches_total", search="approximate")
    exact = value("s3vah_searches_total", search="exact")
    s = VectorStore(FakeMinioClient(), FakeEmbedder(), compaction="inline", graph_build="inline")
    s.create_index("a", search={"mode": "approximate"})
    s.add_documents([(f"d{i}", f"t {i}") for i in range(5)], index="a")
    s.search("t 1", index="a")
    s.search("t 1", index="a", exact=True)
    assert value("s3vah_graph_builds_total", result="built") > built
    assert value("s3vah_searches_total", search="approximate") == approx + 1
    assert value("s3vah_searches_total", search="exact") == exact + 1


def test_write_conflicts_and_gave_up_writes_are_counted(monkeypatch):
    client = FakeMinioClient()
    ours, theirs = VectorStore(client, FakeEmbedder(), compaction="off"), VectorStore(client, FakeEmbedder(), compaction="off")
    ours.add_document("seed", "seed")
    conflicts = value("s3vah_index_write_conflicts_total")
    real = ours._put_conditional
    raced = []

    def put(key, data, if_match):
        if key.endswith(core.MANIFEST_SUFFIX) and not raced:
            raced.append(1)
            theirs.add_document("other", "other")  # moves the manifest on: our CAS fails once
        return real(key, data, if_match)

    monkeypatch.setattr(ours, "_put_conditional", put)
    ours.add_document("mine", "mine")
    assert value("s3vah_index_write_conflicts_total") == conflicts + 1
    gave_up = value("s3vah_index_commits_total", result="gave_up")
    monkeypatch.setattr(core, "INDEX_WRITE_ATTEMPTS", 0)
    with pytest.raises(core.IndexWriteConflictError):
        ours.add_document("never", "never")
    assert value("s3vah_index_commits_total", result="gave_up") == gave_up + 1


def test_compactions_and_missing_objects_are_counted(store):
    merged = value("s3vah_compactions_total", result="merged")
    for i in range(6):
        store.add_document(f"d{i}", f"text {i}")
    store.compact()
    assert value("s3vah_compactions_total", result="merged") > merged
    missing = value("s3vah_object_store_requests_total", operation="get", result="not_found")
    assert store._get_if_exists("no/such/key") is None
    assert value("s3vah_object_store_requests_total", operation="get", result="not_found") == missing + 1


def test_metrics_sum_over_worker_processes(tmp_path):
    """With PROMETHEUS_MULTIPROC_DIR, every worker's counts add up in one scrape."""
    env = {**os.environ, "PROMETHEUS_MULTIPROC_DIR": str(tmp_path)}
    worker = "from vectorstore import metrics; metrics.searches.labels('exact').inc(3)"
    for _ in range(2):
        subprocess.run([sys.executable, "-c", worker], env=env, check=True)
    scrape = textwrap.dedent("""
        from vectorstore import metrics
        print(metrics.render()[0].decode())
    """)
    out = subprocess.run([sys.executable, "-c", scrape], env=env, check=True, capture_output=True, text=True).stdout
    assert 's3vah_searches_total{search="exact"} 6.0' in out


def test_a_dead_workers_live_gauges_are_forgotten(tmp_path):
    env = {**os.environ, "PROMETHEUS_MULTIPROC_DIR": str(tmp_path)}
    crashed = "from vectorstore import metrics; metrics.http_in_progress.inc(5); metrics.searches.labels('exact').inc()"
    subprocess.run([sys.executable, "-c", crashed], env=env, check=True)  # exits without cleaning up
    scrape = "from vectorstore import metrics; metrics.forget_dead_workers(); print(metrics.render()[0].decode())"
    out = subprocess.run([sys.executable, "-c", scrape], env=env, check=True, capture_output=True, text=True).stdout
    assert "s3vah_http_requests_in_progress 0.0" in out or "s3vah_http_requests_in_progress " not in out
    assert 's3vah_searches_total{search="exact"} 1.0' in out  # counts that happened are kept


# -- request ids and the access log -------------------------------------------------


def test_request_ids_are_kept_or_made_up_and_returned(client):
    assert client.get("/status", headers={"X-Request-ID": "abc-123"}).headers["x-request-id"] == "abc-123"
    made_up = client.get("/status").headers["x-request-id"]
    assert len(made_up) == 16
    bad = client.get("/status", headers={"X-Request-ID": "has spaces\tand tabs"}).headers["x-request-id"]
    assert bad != "has spaces\tand tabs" and len(bad) == 16


def test_access_log_has_route_status_duration_and_request_id(client, log_lines):
    client.post("/indexes", json={"name": "papers"})
    client.post("/indexes/papers/search", json={"query": "x"}, headers={"X-Request-ID": "req-1"})
    client.get("/status")  # a health check: DEBUG, not shown at INFO
    access = [line for line in log_lines() if line["logger"] == "api.access"]
    [search] = [a for a in access if a["route"] == "/indexes/{index}/search"]
    assert search["request_id"] == "req-1" and search["status"] == 200 and search["method"] == "POST"
    assert search["path"] == "/indexes/papers/search" and search["duration_ms"] >= 0
    assert not [a for a in access if a["route"] == "/status"]


def test_an_unhandled_error_is_logged_once_with_its_request_id(client, store, log_lines, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(store, "index_stats", boom)
    errors = value("s3vah_http_requests_total", method="GET", route="/status", status="500")
    r = client.get("/status", headers={"X-Request-ID": "req-err"})
    assert r.status_code == 500 and r.json() == {"detail": "Internal Server Error"}
    assert r.headers["x-request-id"] == "req-err"
    logged = [line for line in log_lines() if line["level"] == "ERROR"]
    assert len(logged) == 1
    assert logged[0]["request_id"] == "req-err" and "kaboom" in logged[0]["exception"]
    assert value("s3vah_http_requests_total", method="GET", route="/status", status="500") == errors + 1


def test_store_logs_carry_structured_fields(log_lines):
    client = FakeMinioClient()
    VectorStore(client, FakeEmbedder(), compaction="off").add_document("a", "a")
    VectorStore(client, FakeEmbedder(), compaction="off").count_documents()  # a fresh process loads it
    [loaded] = [line for line in log_lines() if line["message"] == "index loaded"]
    assert loaded["index"] == "default" and loaded["documents"] == 1 and loaded["vectors"] == 1


# -- log formats -----------------------------------------------------------------


def test_text_format_appends_fields_as_key_value():
    record = logging.LogRecord("api", logging.INFO, __file__, 1, "index loaded", None, None)
    record.index, record.note, record.request_id = "papers", "two words", "r1"
    line = logs.TextFormatter().format(record)
    assert line.endswith('INFO    api: index loaded request_id=r1 index=papers note="two words"')


@pytest.mark.parametrize(("var", "bad"), [("S3VAH_LOG_FORMAT", "xml"), ("S3VAH_LOG_LEVEL", "LOUD")])
def test_unknown_log_settings_are_refused(monkeypatch, var, bad):
    monkeypatch.setenv(var, bad)
    with pytest.raises(ValueError, match=var):
        logs.configure()


def test_uvicorn_lines_use_the_same_format(log_lines):
    logging.getLogger("uvicorn.error").info("Application startup complete.")
    [line] = [x for x in log_lines() if x["logger"] == "uvicorn.error"]
    assert line["message"] == "Application startup complete." and line["level"] == "INFO"


def test_the_launcher_empties_the_metrics_dir_and_keeps_one_log_format(tmp_path, monkeypatch):
    from api import serve

    stale = tmp_path / "metrics"
    stale.mkdir()
    (stale / "counter_123.db").write_bytes(b"old run")
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(stale))
    started = {}
    monkeypatch.setattr(serve.uvicorn, "run", lambda app, **kw: started.update(app=app, **kw))
    serve.main()
    assert stale.is_dir() and not list(stale.iterdir())
    assert started["app"] == "api.main:app" and started["log_config"] is None and started["access_log"] is False


def test_uvicorns_colour_copy_of_the_message_is_left_out():
    record = logging.LogRecord("uvicorn.error", logging.INFO, __file__, 1, "Started", None, None)
    record.color_message = "\x1b[1mStarted\x1b[0m"
    assert "color_message" not in json.loads(logs.JsonFormatter().format(record))
