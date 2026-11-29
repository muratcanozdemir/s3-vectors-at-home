"""Embedding models served elsewhere, through the OpenAI embeddings API
(POST {url}/embeddings), which Ollama, vLLM, LM Studio, LocalAI, Text
Embeddings Inference, Docker Model Runner and OpenAI itself all speak.

Configured with S3VAH_REMOTE_MODELS: a JSON list of models, or the path to
a file holding one. Each entry:

    {"name": "nomic",                       the name indexes are created with
     "url": "http://ollama:11434/v1",       the API's base URL
     "model": "nomic-embed-text",           the model the endpoint is asked for
     "api_key_env": "OLLAMA_API_KEY",       optional: the env var with a bearer token
     "dimensions": 768,                     optional: sent as "dimensions", to shorten
                                            vectors on models that support it
     "max_tokens": 2048,                    optional (512): the model's input window
     "batch_size": 64,                      optional (64): texts per request
     "query_prefix": "search_query: ",      optional: put before queries,
     "document_prefix": "search_document: ",  and before documents
     "timeout_s": 30,                       optional (30): per request
     "languages": "English"}                optional: shown by GET /models

Keys live in the environment, never in the list. Vectors are normalised to
unit length, as the built-in models' are, since text indexes are cosine.
"""

import json
import logging
import math
import os
import random
import re
import threading
import time
from dataclasses import dataclass

import httpx
import numpy as np

from vectorstore import metrics
from vectorstore.embedding import ModelUnavailableError

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS = 512
DEFAULT_BATCH_SIZE = 64
DEFAULT_TIMEOUT_S = 30.0
# A request that fails with a connection error, a timeout, 429 or a 5xx is
# tried this many times in all, backing off between tries (Retry-After, if
# the endpoint sends one, up to RETRY_AFTER_CAP_S).
ATTEMPTS = 4
BACKOFF_BASE_S = 0.5
RETRY_AFTER_CAP_S = 20.0
# Text is chunked by words, not tokens, since a remote model's tokenizer
# isn't at hand: a window of max_tokens tokens holds about this many words
# a token. English averages ~0.75; this leaves room for longer words.
WORDS_PER_TOKEN = 0.6
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,62}$")


class EmbeddingServiceError(ModelUnavailableError):
    """The embedding endpoint couldn't be reached, or answered with an error,
    after retrying. The server's trouble, not the request's (a 503)."""


@dataclass(frozen=True)
class RemoteModelSpec:
    name: str
    url: str
    model_id: str
    api_key_env: str | None = None
    dimensions: int | None = None
    max_seq_length: int = DEFAULT_MAX_TOKENS
    batch_size: int = DEFAULT_BATCH_SIZE
    query_prefix: str = ""
    document_prefix: str = ""
    timeout_s: float = DEFAULT_TIMEOUT_S
    languages: str | None = None

    @property
    def fingerprint(self) -> str:
        """What the vectors depend on: an index records it when it's created,
        and refuses a model reconfigured to give other vectors under its name."""
        return json.dumps([self.model_id, self.dimensions, self.query_prefix, self.document_prefix])


_FIELDS = {"name", "url", "model", "api_key_env", "dimensions", "max_tokens", "batch_size", "query_prefix",
           "document_prefix", "timeout_s", "languages"}


def parse_remote_models(value: str | None) -> list[RemoteModelSpec]:
    """S3VAH_REMOTE_MODELS's models: `value` is a JSON list, or the path to a
    file holding one. Raises ValueError, naming the problem, on a bad one."""
    value = (value or "").strip()
    if not value:
        return []
    if not value.startswith(("[", "{")):
        try:
            with open(value, encoding="utf-8") as f:
                value = f.read()
        except OSError as e:
            raise ValueError(f"S3VAH_REMOTE_MODELS: can't read {value!r}: {e.strerror}") from None
    try:
        entries = json.loads(value)
    except ValueError as e:
        raise ValueError(f"S3VAH_REMOTE_MODELS isn't valid JSON: {e}") from None
    if not isinstance(entries, list):
        raise ValueError("S3VAH_REMOTE_MODELS must be a JSON list of models")  # noqa: TRY004
    specs, names = [], set()
    for i, e in enumerate(entries):
        where = f"S3VAH_REMOTE_MODELS[{i}]"
        if not isinstance(e, dict):
            raise ValueError(f"{where} must be an object")  # noqa: TRY004
        if "api_key" in e:
            raise ValueError(f"{where}: put the key in an environment variable, and name it in api_key_env")
        unknown = set(e) - _FIELDS
        if unknown:
            raise ValueError(f"{where}: unknown fields {sorted(unknown)}")
        for field in ("name", "url", "model"):
            if not isinstance(e.get(field), str) or not e[field].strip():
                raise ValueError(f"{where}: {field!r} is required, as a string")
        name = e["name"]
        if not _NAME_RE.match(name):
            raise ValueError(f"{where}: name {name!r} must be 1-63 letters, digits, '.', '_', ':' or '-'")
        if name in names:
            raise ValueError(f"{where}: model {name!r} is configured twice")
        names.add(name)
        if not e["url"].startswith(("http://", "https://")):
            raise ValueError(f"{where}: url must start with http:// or https://")
        for field, lo, hi in (("dimensions", 1, 65536), ("max_tokens", 16, 1_000_000), ("batch_size", 1, 2048)):
            v = e.get(field)
            if v is not None and (isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi):
                raise ValueError(f"{where}: {field} must be an integer from {lo} to {hi}")
        timeout = e.get("timeout_s", DEFAULT_TIMEOUT_S)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 600:
            raise ValueError(f"{where}: timeout_s must be a number of seconds, up to 600")
        for field in ("api_key_env", "query_prefix", "document_prefix", "languages"):
            if e.get(field) is not None and not isinstance(e[field], str):
                raise ValueError(f"{where}: {field} must be a string")
        specs.append(RemoteModelSpec(
            name=name,
            url=e["url"].rstrip("/"),
            model_id=e["model"],
            api_key_env=e.get("api_key_env"),
            dimensions=e.get("dimensions"),
            max_seq_length=e.get("max_tokens") or DEFAULT_MAX_TOKENS,
            batch_size=e.get("batch_size") or DEFAULT_BATCH_SIZE,
            query_prefix=e.get("query_prefix") or "",
            document_prefix=e.get("document_prefix") or "",
            timeout_s=float(timeout),
            languages=e.get("languages"),
        ))
    return specs


class RemoteEmbedder:
    """An embedder (see OnnxEmbedder for the interface) calling an
    OpenAI-compatible embeddings endpoint. Thread-safe."""

    def __init__(self, spec: RemoteModelSpec, transport: httpx.BaseTransport | None = None):
        self.name = spec.name
        self.spec = spec
        headers = {"content-type": "application/json"}
        if spec.api_key_env:
            key = os.environ.get(spec.api_key_env)
            if not key:
                raise EmbeddingServiceError(
                    f"embedding model {spec.name!r} takes its API key from {spec.api_key_env}, which isn't set")
            headers["authorization"] = f"Bearer {key}"
        self._client = httpx.Client(base_url=spec.url, headers=headers, timeout=spec.timeout_s, transport=transport)
        self._dim: int | None = spec.dimensions
        self._dim_lock = threading.Lock()

    def close(self) -> None:
        self._client.close()

    def get_sentence_embedding_dimension(self) -> int:
        if self._dim is None:
            return int(self.encode(["dimension probe"]).shape[1])
        return self._dim

    def encode(self, texts, normalize_embeddings: bool = True, batch_size: int | None = None) -> np.ndarray:
        """Embed documents: unit-length float32 rows, in input order
        (always normalised; the argument is there for compatibility)."""
        return self._encode([self.spec.document_prefix + t for t in texts], batch_size)

    def encode_queries(self, texts) -> np.ndarray:
        """Embed search queries (with the query prefix, if the model has one)."""
        return self._encode([self.spec.query_prefix + t for t in texts], None)

    def _encode(self, texts: list[str], batch_size: int | None) -> np.ndarray:
        texts = list(texts)
        size = batch_size or self.spec.batch_size
        parts = [self._request(texts[i: i + size]) for i in range(0, len(texts), size)]
        if not parts:
            return np.empty((0, self._dim or 0), dtype=np.float32)
        return np.vstack(parts)

    def _request(self, texts: list[str]) -> np.ndarray:
        body = {"model": self.spec.model_id, "input": texts, "encoding_format": "float"}
        if self.spec.dimensions is not None:
            body["dimensions"] = self.spec.dimensions
        for attempt in range(1, ATTEMPTS + 1):
            wait = None
            try:
                resp = self._client.post("/embeddings", json=body)
            except httpx.TransportError as e:  # connection refused, timeout, DNS...
                problem, wait = f"{type(e).__name__}: {e}", BACKOFF_BASE_S * 2 ** (attempt - 1)
            else:
                if resp.status_code == 200:
                    metrics.embedding_requests.labels(self.name, "ok").inc()
                    return self._vectors(resp, len(texts))
                problem = f"HTTP {resp.status_code}: {_detail(resp)}"
                if resp.status_code == 429 or resp.status_code >= 500:
                    wait = _retry_after(resp) or BACKOFF_BASE_S * 2 ** (attempt - 1)
            if wait is None or attempt == ATTEMPTS:
                metrics.embedding_requests.labels(self.name, "failed").inc()
                raise EmbeddingServiceError(f"embedding model {self.name!r} at {self.spec.url}: {problem}")
            metrics.embedding_requests.labels(self.name, "retried").inc()
            logger.warning("embedding request failed; retrying",
                           extra={"model": self.name, "attempt": attempt, "error": problem})
            time.sleep(wait * random.uniform(0.8, 1.2))
        raise AssertionError("unreachable")

    def _vectors(self, resp: httpx.Response, n: int) -> np.ndarray:
        try:
            data = resp.json()["data"]
            rows = sorted(data, key=lambda d: d["index"])
            if [d["index"] for d in rows] != list(range(n)):
                raise ValueError(f"expected {n} embeddings, got indexes {[d['index'] for d in rows][:10]}")
            vecs = np.array([d["embedding"] for d in rows], dtype=np.float32)
        except (ValueError, KeyError, TypeError) as e:
            raise EmbeddingServiceError(f"embedding model {self.name!r}: unexpected response ({e})") from None
        if vecs.ndim != 2 or not np.isfinite(vecs).all():
            raise EmbeddingServiceError(f"embedding model {self.name!r}: the vectors aren't a list of finite numbers")
        with self._dim_lock:
            if self._dim is None:
                self._dim = vecs.shape[1]
        if vecs.shape[1] != self._dim:
            raise EmbeddingServiceError(
                f"embedding model {self.name!r} returned {vecs.shape[1]} dimensions, expected {self._dim}")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        if not norms.all():
            raise EmbeddingServiceError(f"embedding model {self.name!r} returned an all-zero vector")
        return vecs / norms

    def chunk_spans(self, text: str, overlap: int = 32) -> list[tuple[int, int]]:
        """Character spans [start, end) of `text`, each about one window of the
        model's: windows of words (see WORDS_PER_TOKEN), consecutive ones
        sharing about `overlap` tokens' worth, never splitting a word."""
        window = max(1, math.floor(self.spec.max_seq_length * WORDS_PER_TOKEN))
        words = [m.span() for m in re.finditer(r"\S+", text)]
        if len(words) <= window:
            return [(0, len(text))]
        step = max(1, window - min(math.floor(overlap * WORDS_PER_TOKEN), window // 2))
        spans = []
        for start in range(0, len(words), step):
            chunk = words[start: start + window]
            spans.append((chunk[0][0], chunk[-1][1]))
            if start + window >= len(words):
                break
        return spans


def _retry_after(resp: httpx.Response) -> float | None:
    try:
        return min(float(resp.headers["retry-after"]), RETRY_AFTER_CAP_S)
    except (KeyError, ValueError):
        return None


def _detail(resp: httpx.Response) -> str:
    """The error message an OpenAI-style error body carries, else the start of the body."""
    try:
        err = resp.json().get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:300]
        if isinstance(err, str):
            return err[:300]
    except (ValueError, AttributeError):
        pass
    return resp.text[:300]
