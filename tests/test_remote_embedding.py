"""Remote embedding models through the OpenAI embeddings API: the
configuration, the client (batching, retries, errors, prefixes), and text
indexes using them, against a real HTTP server imitating one."""

import hashlib
import json
import socket
import threading
import time

import httpx
import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import api.main
from tests.fakes import FakeEmbedder, FakeMinioClient
from vectorstore import remote_embedding
from vectorstore.core import VectorStore
from vectorstore.embedding import (
    MODELS,
    ModelUnavailableError,
    available_models,
    default_model_from_env,
)
from vectorstore.remote_embedding import (
    EmbeddingServiceError,
    RemoteEmbedder,
    RemoteModelSpec,
    parse_remote_models,
)

DIM = 6


def _vector(text: str, dim: int = DIM) -> list[float]:
    seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
    return (np.random.RandomState(seed).normal(size=dim) * 3).tolist()  # not unit length: the client normalises


class FakeEndpoint:
    """An OpenAI-compatible /v1/embeddings, served over real HTTP. `failures`
    is a list of (status, headers) answers to give before succeeding."""

    def __init__(self):
        self.requests: list[dict] = []
        self.failures: list[tuple[int, dict]] = []
        app = FastAPI()

        @app.post("/v1/embeddings")
        async def embeddings(request: Request):
            body = await request.json()
            self.requests.append({"body": body, "auth": request.headers.get("authorization")})
            if self.failures:
                status, headers = self.failures.pop(0)
                return JSONResponse({"error": {"message": f"failing with {status}"}}, status, headers=headers)
            dim = body.get("dimensions", DIM)
            data = [{"object": "embedding", "index": i, "embedding": _vector(t, dim)} for i, t in enumerate(body["input"])]
            return {"object": "list", "data": list(reversed(data)), "model": body["model"]}  # any order

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self._server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning"))
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self):
        self._thread.start()
        deadline = time.time() + 10
        while not self._server.started and time.time() < deadline:
            time.sleep(0.02)
        return self

    def __exit__(self, *exc):
        self._server.should_exit = True
        self._thread.join(5)

    def inputs(self) -> list[str]:
        return [t for r in self.requests for t in r["body"]["input"]]


@pytest.fixture(scope="module")
def endpoint():
    with FakeEndpoint() as e:
        yield e


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(remote_embedding.time, "sleep", lambda s: None)


@pytest.fixture
def fresh(endpoint):
    endpoint.requests.clear()
    endpoint.failures.clear()
    return endpoint


def _spec(endpoint, **kw) -> RemoteModelSpec:
    kw.setdefault("name", "remote")
    return RemoteModelSpec(url=endpoint.url, model_id=kw.pop("model_id", "fake-embed"), **kw)


# -- configuration ---------------------------------------------------------------------


def test_models_are_read_from_json_or_a_file(tmp_path):
    entry = {"name": "nomic", "url": "http://ollama:11434/v1/", "model": "nomic-embed-text", "max_tokens": 2048,
             "query_prefix": "search_query: ", "document_prefix": "search_document: ", "api_key_env": "KEY"}
    [spec] = parse_remote_models(json.dumps([entry]))
    assert spec.url == "http://ollama:11434/v1" and spec.model_id == "nomic-embed-text"
    assert spec.max_seq_length == 2048 and spec.batch_size == 64 and spec.timeout_s == 30
    path = tmp_path / "models.json"
    path.write_text(json.dumps([entry]))
    assert parse_remote_models(str(path)) == [spec]
    assert parse_remote_models("") == [] and parse_remote_models(None) == []


@pytest.mark.parametrize(("value", "why"), [
    ("{nope", "valid JSON"),
    ('{"name": "x"}', "JSON list"),
    ('[{"name": "x", "url": "http://h"}]', "'model' is required"),
    ('[{"name": "x", "url": "ftp://h", "model": "m"}]', "http://"),
    ('[{"name": "x", "url": "http://h", "model": "m", "api_key": "sk-1"}]', "api_key_env"),
    ('[{"name": "x", "url": "http://h", "model": "m", "colour": "red"}]', "unknown fields"),
    ('[{"name": "x", "url": "http://h", "model": "m", "dimensions": 0}]', "dimensions"),
    ('[{"name": "x", "url": "http://h", "model": "m", "timeout_s": 0}]', "timeout_s"),
    ('[{"name": "has space", "url": "http://h", "model": "m"}]', "name"),
    ('[{"name": "x", "url": "http://h", "model": "m"}, {"name": "x", "url": "http://h", "model": "n"}]', "twice"),
    ("/no/such/file.json", "can't read"),
])
def test_bad_configurations_say_what_is_wrong(value, why):
    with pytest.raises(ValueError, match=why):
        parse_remote_models(value)


def test_remote_models_join_the_built_in_ones(monkeypatch):
    monkeypatch.setenv("S3VAH_REMOTE_MODELS", '[{"name": "ollama-nomic", "url": "http://h/v1", "model": "nomic"}]')
    models = available_models()
    assert set(MODELS) < set(models) and models["ollama-nomic"].model_id == "nomic"
    monkeypatch.setenv("S3VAH_DEFAULT_MODEL", "ollama-nomic")
    assert default_model_from_env(models) == "ollama-nomic"
    monkeypatch.setenv("S3VAH_DEFAULT_MODEL", "missing")
    with pytest.raises(ValueError, match="S3VAH_DEFAULT_MODEL"):
        default_model_from_env(models)
    with pytest.raises(ValueError, match="built-in"):
        available_models('[{"name": "all-MiniLM-L6-v2", "url": "http://h", "model": "m"}]')


# -- the client --------------------------------------------------------------------------------


def test_vectors_come_back_in_order_unit_length_and_batched(fresh):
    embedder = RemoteEmbedder(_spec(fresh, batch_size=2))
    texts = ["one", "two", "three", "four", "five"]
    vecs = embedder.encode(texts)
    assert vecs.shape == (5, DIM) and vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)
    want = np.array([_vector(t) for t in texts], dtype=np.float32)
    assert np.allclose(vecs, want / np.linalg.norm(want, axis=1, keepdims=True), atol=1e-6)
    assert [len(r["body"]["input"]) for r in fresh.requests] == [2, 2, 1]
    assert fresh.requests[0]["body"]["model"] == "fake-embed" and "dimensions" not in fresh.requests[0]["body"]
    assert embedder.get_sentence_embedding_dimension() == DIM


def test_dimensions_key_and_prefixes_are_sent(fresh, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "sk-test")
    embedder = RemoteEmbedder(_spec(fresh, dimensions=4, api_key_env="FAKE_KEY", query_prefix="q: ",
                                    document_prefix="d: "))
    assert embedder.encode(["doc"]).shape == (1, 4)
    embedder.encode_queries(["query"])
    assert fresh.inputs() == ["d: doc", "q: query"]
    assert fresh.requests[0]["body"]["dimensions"] == 4 and fresh.requests[0]["auth"] == "Bearer sk-test"


def test_a_missing_key_is_refused_up_front(fresh, monkeypatch):
    monkeypatch.delenv("NOT_SET", raising=False)
    with pytest.raises(EmbeddingServiceError, match="NOT_SET"):
        RemoteEmbedder(_spec(fresh, api_key_env="NOT_SET"))


def test_busy_and_failing_endpoints_are_retried(fresh, monkeypatch):
    waits = []
    monkeypatch.setattr(remote_embedding.time, "sleep", waits.append)

    def count(result):
        return REGISTRY.get_sample_value("s3vah_embedding_requests_total", {"model": "remote", "result": result}) or 0.0

    retried, ok = count("retried"), count("ok")
    fresh.failures[:] = [(429, {"retry-after": "3"}), (503, {})]
    assert RemoteEmbedder(_spec(fresh)).encode(["x"]).shape == (1, DIM)
    assert len(fresh.requests) == 3
    assert 2.4 <= waits[0] <= 3.6  # Retry-After honoured
    assert (count("retried"), count("ok")) == (retried + 2, ok + 1)


def test_giving_up_and_client_errors_are_service_errors(fresh):
    fresh.failures[:] = [(500, {})] * remote_embedding.ATTEMPTS
    with pytest.raises(EmbeddingServiceError, match="HTTP 500: failing with 500"):
        RemoteEmbedder(_spec(fresh)).encode(["x"])
    fresh.requests.clear()
    fresh.failures[:] = [(400, {})]
    with pytest.raises(EmbeddingServiceError, match="HTTP 400"):
        RemoteEmbedder(_spec(fresh)).encode(["x"])
    assert len(fresh.requests) == 1  # a bad request isn't retried


def test_an_unreachable_endpoint_is_a_service_error():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]  # nothing listens here once closed
    spec = RemoteModelSpec(name="down", url=f"http://127.0.0.1:{port}/v1", model_id="m", timeout_s=2)
    with pytest.raises(EmbeddingServiceError, match="ConnectError"):
        RemoteEmbedder(spec).encode(["x"])


@pytest.mark.parametrize(("payload", "why"), [
    ({"data": [{"index": 0, "embedding": [1, 2]}]}, "expected 2 embeddings"),
    ({"nothing": []}, "unexpected response"),
    ({"data": [{"index": 0, "embedding": [0, 0]}, {"index": 1, "embedding": [1, 0]}]}, "all-zero"),
    ({"data": [{"index": 0, "embedding": [1, 0]}, {"index": 1, "embedding": [1, 0, 0]}]}, "unexpected response"),
])
def test_malformed_responses_are_service_errors(payload, why):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    embedder = RemoteEmbedder(RemoteModelSpec(name="m", url="http://h/v1", model_id="m"), transport=transport)
    with pytest.raises(EmbeddingServiceError, match=why):
        embedder.encode(["a", "b"])


def test_a_model_changing_its_dimension_is_caught():
    dims = iter([3, 4])
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0] * next(dims)}]}))
    embedder = RemoteEmbedder(RemoteModelSpec(name="m", url="http://h/v1", model_id="m"), transport=transport)
    embedder.encode(["a"])
    with pytest.raises(EmbeddingServiceError, match="returned 4 dimensions, expected 3"):
        embedder.encode(["a"])


def test_long_texts_are_chunked_by_words():
    embedder = RemoteEmbedder(RemoteModelSpec(name="m", url="http://h/v1", model_id="m", max_seq_length=20))
    text = " ".join(f"w{i}" for i in range(30))  # window: 12 words
    spans = embedder.chunk_spans(text, overlap=5)
    assert spans[0] == (0, len(" ".join(f"w{i}" for i in range(12))))
    assert all(text[a:b].split()[0].startswith("w") for a, b in spans)
    assert spans[-1][1] == len(text)
    assert embedder.chunk_spans("short text") == [(0, 10)]


# -- text indexes on a remote model ------------------------------------------------------------------


def _store(endpoint, client=None, **spec_kw):
    spec = _spec(endpoint, query_prefix="q: ", document_prefix="d: ", **spec_kw)
    models = {**MODELS, spec.name: spec}
    return VectorStore(client or FakeMinioClient(), FakeEmbedder(), compaction="off", models=models)


def test_an_index_on_a_remote_model_embeds_documents_and_queries_there(fresh):
    store = _store(fresh)
    store.create_index("remote-idx", model="remote")
    assert store.index_info("remote-idx")["dim"] == DIM
    store.add_documents([("a", "apples"), ("b", "pears"), ("c", "plums")], index="remote-idx")
    assert fresh.inputs()[-3:] == ["d: apples", "d: pears", "d: plums"]  # documents get the document prefix
    fresh.requests.clear()
    hits = store.search_with_scores("pears", index="remote-idx", top_k=3)
    assert fresh.inputs() == ["q: pears"]  # and queries the query prefix

    def unit(text):
        v = np.array(_vector(text))
        return v / np.linalg.norm(v)

    q = unit("q: pears")
    want = sorted(((float(q @ unit(f"d: {t}")), d) for d, t in [("a", "apples"), ("b", "pears"), ("c", "plums")]),
                  reverse=True)
    assert [h["doc_id"] for h in hits] == [d for _, d in want]
    assert [h["score"] for h in hits] == pytest.approx([s for s, _ in want], abs=1e-5)


def test_reconfiguring_a_remote_model_under_the_same_name_is_refused(fresh):
    client = FakeMinioClient()
    store = _store(fresh, client)
    store.create_index("pinned", model="remote")
    store.add_document("a", "apples", index="pinned")
    changed = _store(fresh, client, model_id="another-model")
    with pytest.raises(ModelUnavailableError, match="wouldn't be comparable"):
        changed.search("apples", index="pinned")
    with pytest.raises(ModelUnavailableError, match="wouldn't be comparable"):
        changed.add_document("b", "pears", index="pinned")
    assert _store(fresh, client, batch_size=1).search("apples", index="pinned")  # batching doesn't change vectors


def test_an_index_whose_model_is_gone_is_a_503(fresh, monkeypatch):
    client = FakeMinioClient()
    _store(fresh, client).create_index("orphan", model="remote")
    without = VectorStore(client, FakeEmbedder(), compaction="off")
    monkeypatch.setattr(api.main, "get_store", lambda: without)
    r = TestClient(api.main.app).post("/indexes/orphan/search", json={"query": "x"})
    assert r.status_code == 503 and "isn't configured" in r.json()["detail"]


def test_a_remote_default_model_is_used_for_new_indexes(fresh):
    spec = _spec(fresh)
    store = VectorStore(FakeMinioClient(), None, compaction="off", models={**MODELS, "remote": spec},
                        default_model="remote", embedder_factory=lambda name: RemoteEmbedder(spec))
    store.add_document("a", "apples")  # the default index, created on first use
    assert store.index_info("default")["model"] == "remote" and store.index_info("default")["dim"] == DIM
    store.create_index("other")
    assert store.embedding_model_name("other") == "remote"


def test_the_models_route_lists_remote_models_without_their_urls(fresh, monkeypatch):
    store = _store(fresh, dimensions=4)
    monkeypatch.setattr(api.main, "get_store", lambda: store)
    body = TestClient(api.main.app).get("/models").json()
    [remote] = [m for m in body["models"] if m["name"] == "remote"]
    assert remote == {"name": "remote", "model_id": "fake-embed", "max_tokens": 512, "languages": None,
                      "provider": "remote", "dimensions": 4}
    assert all(m["provider"] == "built-in" for m in body["models"] if m["name"] != "remote")
    assert body["default"] == "all-MiniLM-L6-v2"
