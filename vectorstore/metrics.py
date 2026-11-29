"""Prometheus metrics for the server and the store (served at GET /metrics).

Every metric is prefixed s3vah_. Labels are kept to small fixed sets (route
templates, operation names, outcomes), never index names, doc_ids or raw
paths, so the number of series can't grow with the data.

With several worker processes (WEB_CONCURRENCY > 1), each keeps its own
counts. Set PROMETHEUS_MULTIPROC_DIR to an empty directory, writable by
every worker, and /metrics reports the sum over all of them (the Docker
image does this itself); otherwise each scrape sees one worker at random.
"""

import os
import time
from contextlib import contextmanager

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    multiprocess,
)
from prometheus_client import REGISTRY as _DEFAULT_REGISTRY

# Seconds: from sub-millisecond searches to multi-second model loads and merges.
_BUCKETS = (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


def multiprocess_mode() -> bool:
    return bool(os.environ.get("PROMETHEUS_MULTIPROC_DIR"))


build_info = Gauge(
    "s3vah_build_info", "Always 1; the version label says which release is running.", ["version"],
    multiprocess_mode="max",
)

# -- HTTP ----------------------------------------------------------------------

http_requests = Counter(
    "s3vah_http_requests_total", "HTTP requests answered, by route template and status code.",
    ["method", "route", "status"],
)
http_duration = Histogram(
    "s3vah_http_request_duration_seconds", "Time to answer an HTTP request, by route template.",
    ["method", "route"], buckets=_BUCKETS,
)
http_in_progress = Gauge(
    "s3vah_http_requests_in_progress", "HTTP requests being answered now.", multiprocess_mode="livesum"
)

# -- embedding and search ------------------------------------------------------

embed_duration = Histogram(
    "s3vah_embedding_seconds", "Time to embed one batch of texts, by model.", ["model"], buckets=_BUCKETS
)
embedded_texts = Counter("s3vah_embedded_texts_total", "Texts (queries and chunks) embedded, by model.", ["model"])
query_cache = Counter(
    "s3vah_query_cache_total", "Search queries looked up in the query embedding cache, by result: hit or miss.", ["result"]
)
model_loads = Counter("s3vah_model_loads_total", "Embedding models loaded into memory, by model.", ["model"])
searches = Counter(
    "s3vah_searches_total", "Searches run, by kind: exact or approximate vector search, full-text (text), or hybrid.", ["search"]
)
embedding_requests = Counter(
    "s3vah_embedding_requests_total",
    "Requests to remote embedding endpoints, by model and result (ok, retried, failed).",
    ["model", "result"],
)
expired_documents = Counter(
    "s3vah_expired_documents_total", "Documents dropped from memory because their expiry passed (see expires_at).",
)
rerank_duration = Histogram(
    "s3vah_rerank_seconds", "Time to re-rank one search's candidates with a cross-encoder.",
    ["model"], buckets=_BUCKETS,
)
search_duration = Histogram(
    "s3vah_search_seconds", "Time to search an index for one query, not counting embedding it.",
    ["search"], buckets=_BUCKETS,
)

# -- index writes, loads and compaction -----------------------------------------

commits = Counter(
    "s3vah_index_commits_total",
    "Index writes: committed, noop (no longer needed), gave_up (kept losing to other writers: a 503) or error.",
    ["result"],
)
commit_duration = Histogram(
    "s3vah_index_commit_seconds", "Time to commit one index write, including retries.", buckets=_BUCKETS
)
write_conflicts = Counter(
    "s3vah_index_write_conflicts_total", "Manifest updates that lost to another writer and were retried."
)
index_loads = Counter(
    "s3vah_index_loads_total",
    "Indexes read from the object store: full (everything) or incremental (only new segments).", ["kind"],
)
index_load_duration = Histogram(
    "s3vah_index_load_seconds", "Time to read an index from the object store.", ["kind"], buckets=_BUCKETS
)
compactions = Counter(
    "s3vah_compactions_total", "Segment merges: merged, skipped (nothing to do, or lost a race) or failed.",
    ["result"],
)
compaction_duration = Histogram(
    "s3vah_compaction_seconds", "Time to merge segments.", buckets=_BUCKETS
)
graph_builds = Counter("s3vah_graph_builds_total", "HNSW graph builds, by result (built or failed).", ["result"])
graph_build_duration = Histogram("s3vah_graph_build_seconds", "Time to build an HNSW graph.", buckets=_BUCKETS)
graph_saves = Counter("s3vah_graph_saves_total", "HNSW graphs saved to the object store, by result (saved or failed).",
                      ["result"])
graph_loads = Counter(
    "s3vah_graph_loads_total",
    "Full loads of approximate indexes by what became of the saved graph: used (no build), missing, stale "
    "(too much changed since), damaged or unreadable (each of those builds one).", ["result"],
)

# -- memory ----------------------------------------------------------------------

cache_bytes = Gauge(
    "s3vah_index_cache_bytes", "Estimated memory held by loaded indexes.", multiprocess_mode="livesum"
)
cache_indexes = Gauge("s3vah_index_cache_indexes", "Indexes loaded in memory.", multiprocess_mode="livesum")
cache_budget = Gauge(
    "s3vah_index_cache_budget_bytes", "S3VAH_CACHE_MB per worker, in bytes (absent: no budget).",
    multiprocess_mode="max",
)
cache_evictions = Counter(
    "s3vah_index_cache_evictions_total", "Indexes dropped from memory to stay within the budget."
)

# -- object store ----------------------------------------------------------------

object_store_requests = Counter(
    "s3vah_object_store_requests_total",
    "Requests to the object store (MinIO), by operation and outcome (ok, not_found, conflict, error).",
    ["operation", "result"],
)
object_store_duration = Histogram(
    "s3vah_object_store_request_seconds", "Time of a request to the object store, by operation.",
    ["operation"], buckets=_BUCKETS,
)


@contextmanager
def object_store_request(operation: str):
    """Time and count one object-store request. The caller sets
    outcome["result"] for an expected failure (a missing key, a failed
    condition) before re-raising it; any other exception counts as "error"."""
    started = time.perf_counter()
    outcome = {"result": "ok"}
    try:
        yield outcome
    except BaseException:
        if outcome["result"] == "ok":
            outcome["result"] = "error"
        raise
    finally:
        object_store_duration.labels(operation).observe(time.perf_counter() - started)
        object_store_requests.labels(operation, outcome["result"]).inc()


def set_build_info() -> None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        v = version("s3-vectors-at-home")
    except PackageNotFoundError:
        v = "unknown"
    build_info.labels(v).set(1)


def forget_dead_workers() -> None:
    """In multiprocess mode, drop the live gauges (in-flight requests, cache
    memory) of worker processes that have exited, so a crashed and
    restarted worker isn't counted twice. Their counters are kept, as
    counts that happened. Each worker calls this when it starts."""
    directory = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if not directory:
        return
    for name in os.listdir(directory):
        stem, _, pid = name.removesuffix(".db").rpartition("_")
        if not stem.startswith("gauge_live") or not pid.isdigit() or _alive(int(pid)):
            continue
        multiprocess.mark_process_dead(int(pid), directory)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def render() -> tuple[bytes, str]:
    """The current metrics in Prometheus' text format, and its content type."""
    if multiprocess_mode():
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
    else:
        registry = _DEFAULT_REGISTRY
    return generate_latest(registry), CONTENT_TYPE_LATEST
