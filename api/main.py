import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from api import s3vectors as _s3vectors
from api.observability import ObservabilityMiddleware, record_route
from vectorstore import ingest, logs, metrics
from vectorstore.core import (
    DEFAULT_INDEX,
    MAX_BATCH_QUERIES,
    MAX_FACET_FIELDS,
    MAX_FACET_VALUES,
    MAX_GROUP_SIZE,
    MAX_PAGE_SIZE,
    MAX_TOP_K,
    IndexAlreadyExistsError,
    IndexCorruptError,
    IndexNotFoundError,
    IndexWriteConflictError,
    NameTakenError,
    get_store,
    parse_expiry,
)
from vectorstore.embedding import ModelUnavailableError, describe_model
from vectorstore.rerank import RERANKERS

# Before anything logs: one format for the app's lines and uvicorn's.
logs.configure()
logger = logging.getLogger("api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Build the store (MinIO client + embedding model) and load the default
    # index at startup, so the first request doesn't pay seconds of model
    # loading, and a misconfigured MinIO fails the server at boot.
    store = get_store()
    store.count_documents()
    metrics.set_build_info()
    metrics.forget_dead_workers()
    cache = store.cache_stats()
    logger.info("server ready", extra={
        "version": _version(),
        "object_store": os.environ.get("MINIO_ENDPOINT"),
        "cache_budget_bytes": cache["max_bytes"],
        "s3vectors_api": _s3vectors.enabled(),
        "metrics": "multiprocess" if metrics.multiprocess_mode() else "single-process",
        "pid": os.getpid(),
    })
    yield


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("s3-vectors-at-home")
    except PackageNotFoundError:
        return "unknown"


app = FastAPI(lifespan=lifespan, dependencies=[Depends(record_route)])
app.add_middleware(ObservabilityMiddleware)


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():
    """Prometheus metrics, in its text format (see docs/operations.md#metrics)."""
    body, content_type = metrics.render()
    return Response(body, media_type=content_type)


@app.exception_handler(IndexWriteConflictError)
def index_write_conflict(_request: Request, exc: IndexWriteConflictError):
    # Contention, not a bad request: nothing was half-applied and the same
    # request can simply be sent again.
    return JSONResponse(status_code=503, content={"detail": str(exc)}, headers={"Retry-After": "1"})


@app.exception_handler(IndexCorruptError)
def index_corrupt(_request: Request, exc: IndexCorruptError):
    # The stored data is broken: a server error, never the client's 400.
    logger.error("index data is damaged", extra={"error": str(exc)})
    return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.exception_handler(IndexNotFoundError)
def index_not_found(_request: Request, exc: IndexNotFoundError):
    return JSONResponse(status_code=404, content={"detail": f"Index {exc.args[0]!r} not found"})


@app.exception_handler(IndexAlreadyExistsError)
def index_exists(_request: Request, exc: IndexAlreadyExistsError):
    return JSONResponse(status_code=409, content={"detail": f"Index {exc.args[0]!r} already exists"})


@app.exception_handler(NameTakenError)
def name_taken(_request: Request, exc: NameTakenError):
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.exception_handler(ModelUnavailableError)
def model_unavailable(_request: Request, exc: ModelUnavailableError):
    # The server's setup, not the request: the model's files aren't there.
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(ingest.IngestError)
def ingest_stopped(_request: Request, exc: ingest.IngestError):
    # A streamed upload that stopped part-way: say how far it got, to resume.
    return JSONResponse(status_code=400, content={"detail": str(exc), "uploaded": exc.uploaded,
                                                  "through_line": exc.through_line})


@app.exception_handler(ValueError)
def bad_request(_request: Request, exc: ValueError):
    # The store raises ValueError for invalid input (doc_id, metadata,
    # filter, index name, bounds).
    return JSONResponse(status_code=400, content={"detail": str(exc)})


class DocUpload(BaseModel):
    doc_id: str
    text: str
    metadata: dict[str, Any] | None = None
    expires_at: float | str | None = Field(
        None, description="Delete the document then: unix seconds, or an ISO 8601 time (UTC without a zone)"
    )
    ttl_seconds: float | None = Field(None, description="Delete the document this many seconds from now")

    def expiry(self) -> float | None:
        return parse_expiry(self.expires_at, self.ttl_seconds)


class BulkDocUpload(BaseModel):
    docs: list[DocUpload]


class SearchRequest(BaseModel):
    query: str | None = Field(None, description="What to search for; may be left out with `like` in vector mode")
    top_k: int = Field(5, ge=1, le=MAX_TOP_K)
    filter: dict[str, Any] | None = Field(
        None, description="Metadata filter, e.g. {\"lang\": \"en\", \"year\": {\"$gte\": 2020}}"
    )
    passages: bool = Field(False, description="Add each match's best-matching passage and its character span")
    exact: bool = Field(False, description="On an approximate index, compare against every vector instead")
    mode: Literal["vector", "keyword", "hybrid"] = Field(
        "vector", description="vector: by meaning (embeddings); keyword: by words (BM25); hybrid: both, fused (RRF)"
    )
    rerank: bool | str = Field(
        False, description="re-order the best matches (50; S3VAH_RERANK_CANDIDATES) with a cross-encoder: true, "
                           "or a reranker's name (GET /models)"
    )
    min_score: float | None = Field(None, description="Leave out matches scoring below this (the final score)")
    offset: int = Field(0, ge=0, lt=MAX_TOP_K, description="Skip this many of the best matches first (paging)")
    like: str | None = Field(
        None, description="A doc_id: find documents like it, by its stored vector (with `query`: like it, about that)"
    )
    group_by: str | None = Field(None, description="A metadata key: at most `group_size` matches per value of it")
    group_size: int = Field(1, ge=1, le=MAX_GROUP_SIZE, description="With `group_by`: matches kept per value")
    diversify: bool | float = Field(
        False, description="Re-order by MMR so near-duplicates sink: true, or how much to weigh diversity (0 to 1)"
    )


class FacetRequest(BaseModel):
    fields: list[str] = Field(..., min_length=1, max_length=MAX_FACET_FIELDS)
    filter: dict[str, Any] | None = Field(None, description="Count only the documents matching this filter")
    limit: int = Field(10, ge=1, le=MAX_FACET_VALUES, description="Values per field, most common first")


class BatchSearchRequest(BaseModel):
    queries: list[SearchRequest] = Field(..., min_length=1, max_length=MAX_BATCH_QUERIES)


class MetadataUpdate(BaseModel):
    metadata: dict[str, Any]
    merge: bool = Field(
        False, description="false: replace the metadata; true: merge into it, a key set to null removing it"
    )


class DeleteByFilter(BaseModel):
    filter: dict[str, Any] = Field(..., description="Delete every document whose metadata matches; must not be empty")


class IndexCreate(BaseModel):
    name: str
    model: str | None = Field(None, description="Embedding model (see GET /models); default: the server's default")
    search: Literal["exact", "approximate"] = Field(
        "exact", description="exact (default): every search is exact; approximate: an HNSW graph, much faster on large indexes"
    )
    m: int | None = Field(None, description="approximate only: HNSW links per vector (4-128, default 32)")
    ef_construction: int | None = Field(None, description="approximate only: build-time candidate list (8-1024, default 64)")
    ef_search: int | None = Field(None, description="approximate only: search-time candidate list (8-4096, default 64)")
    precision: Literal["float32", "float16", "int8"] = Field(
        "float32", description="how vectors are held in memory: float32 (exact), float16 (half the memory, "
                               "next to no recall lost) or int8 (a quarter, a few points of recall)"
    )


class AliasSet(BaseModel):
    index: str = Field(..., description="The index the alias points to")


class Reindex(BaseModel):
    target: str = Field(..., description="The new index to create and copy into")
    model: str | None = Field(None, description="Its embedding model (default: the source's)")
    search: Literal["exact", "approximate"] | None = Field(None, description="Its search (default: the source's)")
    m: int | None = None
    ef_construction: int | None = None
    ef_search: int | None = None
    precision: Literal["float32", "float16", "int8"] | None = Field(None, description="default: the source's")
    alias: str | None = Field(None, description="Point this alias at the new index once it's caught up")


# -- documents: the same routes at "/" (default index) and "/indexes/{index}"


def _default_index() -> str:
    return DEFAULT_INDEX


def _path_index(index: str) -> str:
    return index


def _document_routes(router: APIRouter, index_dep):
    """Register the document routes on `router`, taking the index from `index_dep`.

    The original unprefixed routes use the default index; the same routes
    under /indexes/{index} use the one named in the path.
    """
    from_route = Depends(index_dep)

    @router.post("/upload")
    def upload_doc(payload: DocUpload, index: str = from_route):
        get_store().add_document(payload.doc_id, payload.text, payload.metadata, index=index,
                                 expires_at=payload.expiry())
        return {"status": "ok"}

    @router.post("/upload/bulk")
    def upload_bulk(payload: BulkDocUpload, index: str = from_route):
        docs = [(d.doc_id, d.text, d.metadata, d.expiry()) for d in payload.docs]  # all validated first
        count = get_store().add_documents(docs, index=index)
        return {"status": "ok", "count": count}

    @router.post("/upload/stream")
    async def upload_stream(
        request: Request,
        index: str = from_route,
        batch_size: int = Query(ingest.BATCH_DOCS, ge=1, le=ingest.MAX_BATCH_DOCS),
        skip_lines: int = Query(0, ge=0),
    ):
        """JSON Lines, one document a line, of any length: read as it
        arrives and written a batch at a time (see vectorstore.ingest)."""
        store = get_store()
        batches = ingest.Batches(batch_size, skip=skip_lines)

        async def write(batch):
            count = 0
            if batch[2]:
                try:
                    count = await run_in_threadpool(store.add_documents, batch[2], index)
                except ValueError as e:
                    batches.fail(f"lines {batch[0]:,}-{batch[1]:,}: {e}")
            batches.written(batch, count)

        pending = b""
        async for chunk in request.stream():
            pending += chunk
            *lines, pending = pending.split(b"\n")
            if len(pending) > ingest.MAX_LINE_BYTES:
                batches.fail(f"line {batches.line + len(lines) + 1} is longer than {ingest.MAX_LINE_BYTES >> 20} MB")
            for line in lines:
                batch = batches.feed(line)
                if batch is not None:
                    await write(batch)
        if pending:
            batch = batches.feed(pending)
            if batch is not None:
                await write(batch)
        batch = batches.finish()
        if batch is not None:
            await write(batch)
        return {"status": "ok", **batches.summary()}

    @router.get("/document/{doc_id}")
    def get_doc(doc_id: str, index: str = from_route):
        doc = get_store().get_document(doc_id, index=index)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        return doc

    @router.get("/documents")
    def list_docs(skip: int = Query(0, ge=0), limit: int = Query(100, ge=0, le=MAX_PAGE_SIZE), index: str = from_route):
        return {"documents": get_store().list_documents(skip=skip, limit=limit, index=index)}

    @router.delete("/document/{doc_id}")
    def delete_doc(doc_id: str, index: str = from_route):
        if not get_store().delete_document(doc_id, index=index):
            raise HTTPException(status_code=404, detail="Document not found")
        return {"status": "deleted"}

    @router.patch("/document/{doc_id}")
    def update_metadata(doc_id: str, payload: MetadataUpdate, index: str = from_route):
        metadata = get_store().update_metadata(doc_id, payload.metadata, index=index, merge=payload.merge)
        if metadata is None:
            raise HTTPException(status_code=404, detail="Document not found")
        return {"doc_id": doc_id, "metadata": metadata}

    @router.post("/documents/delete")
    def delete_by_filter(payload: DeleteByFilter, index: str = from_route):
        return {"status": "ok", "deleted": get_store().delete_where(payload.filter, index=index)}

    @router.post("/search/batch")
    def search_batch(req: BatchSearchRequest, index: str = from_route):
        batches = get_store().search_many([q.model_dump() for q in req.queries], index=index)
        return {"results": [{"matches": [r["doc_id"] for r in hits], "results": hits} for hits in batches]}

    @router.post("/search")
    def search(req: SearchRequest, index: str = from_route):
        results = get_store().search_with_scores(index=index, **req.model_dump())
        # `matches` (bare doc_ids) is kept as-is for existing clients;
        # `results` adds score and metadata per match.
        return {"matches": [r["doc_id"] for r in results], "results": results}

    @router.post("/facets")
    def facets(req: FacetRequest, index: str = from_route):
        return get_store().facets(req.fields, index=index, filter=req.filter, limit=req.limit)

    @router.get("/status")
    def status(index: str = from_route):
        store = get_store()
        stats = store.index_stats(index=index)
        return {
            "status": "ok",
            "index": index,
            "document_count": stats["documents"],
            "vector_count": stats["vectors"],
            "search": stats["search"],
            "precision": stats["precision"],
            "graph_ready": stats["graph_ready"],
            "segments": stats["segments"],
            "storage_bytes": stats["bytes"],
            "embedding_model": store.embedding_model_name(index),
            # This worker process's memory for loaded indexes (all of them).
            "cache": store.cache_stats(),
        }

    @router.post("/compact")
    def compact(index: str = from_route):
        # Merges happen automatically after writes; this also reclaims space
        # held by overwritten and deleted documents, and orphaned segments.
        stats = get_store().compact(index=index)
        return {
            "status": "ok",
            "index": index,
            "document_count": stats["documents"],
            "segments": stats["segments"],
            "storage_bytes": stats["bytes"],
        }


_default_routes = APIRouter()
_document_routes(_default_routes, _default_index)
_named_routes = APIRouter(prefix="/indexes/{index}")
_document_routes(_named_routes, _path_index)


# -- indexes


@app.get("/indexes")
def list_indexes():
    store = get_store()
    return {"indexes": store.list_indexes(), "aliases": store.list_aliases()}


@app.post("/indexes/{index}/reindex")
def reindex(index: str, payload: Reindex):
    """Copy an index into a new one, embedding every document again. Runs in
    the request: for a big index, the CLI's `reindex` shows progress."""
    store = get_store()
    search = None
    tuning = {"m": payload.m, "ef_construction": payload.ef_construction, "ef_search": payload.ef_search}
    if payload.search is not None or payload.precision is not None or any(v is not None for v in tuning.values()):
        current = store.index_info(store.resolve(index))["search"]
        mode = payload.search or current["mode"]
        search = {"mode": mode, "precision": payload.precision or current.get("precision", "float32")}
        if mode == "approximate":
            search.update({k: v if v is not None else current.get(k) for k, v in tuning.items()})
        elif any(v is not None for v in tuning.values()):
            raise HTTPException(status_code=400, detail="m, ef_construction and ef_search apply to approximate search only")
    return store.reindex(index, payload.target, model=payload.model, search=search, alias=payload.alias)


@app.get("/aliases")
def list_aliases():
    return {"aliases": get_store().list_aliases()}


@app.put("/aliases/{alias}")
def set_alias(alias: str, payload: AliasSet):
    get_store().set_alias(alias, payload.index)
    return {"alias": alias, "index": payload.index}


@app.delete("/aliases/{alias}")
def delete_alias(alias: str):
    if not get_store().delete_alias(alias):
        raise HTTPException(status_code=404, detail=f"Alias {alias!r} not found")
    return {"status": "deleted", "alias": alias}


@app.post("/indexes", status_code=201)
def create_index(payload: IndexCreate):
    params = {"m": payload.m, "ef_construction": payload.ef_construction, "ef_search": payload.ef_search}
    if payload.search == "exact" and any(v is not None for v in params.values()):
        raise HTTPException(status_code=400, detail="m, ef_construction and ef_search apply to approximate search only")
    search = {"mode": payload.search, "precision": payload.precision}
    if payload.search == "approximate":
        search.update(params)
    get_store().create_index(payload.name, search=search, model=payload.model)
    return {"status": "created", "index": payload.name}


@app.get("/models")
def list_models():
    """The embedding models an index can be created with."""
    store = get_store()
    return {
        "default": store.default_model,
        "models": [describe_model(m) for m in store.models().values()],
        "rerankers": [{"name": r.name, "model_id": r.model_id, "revision": r.revision, "max_tokens": r.max_seq_length,
                       "languages": r.languages} for r in RERANKERS.values()],
    }


@app.delete("/indexes/{index}")
def delete_index(index: str):
    get_store().delete_index(index)
    return {"status": "deleted", "index": index}


app.include_router(_default_routes)
app.include_router(_named_routes)

# The Amazon S3 Vectors API (POST /CreateIndex, /PutVectors, /QueryVectors, ...),
# for the AWS SDKs. S3VAH_S3VECTORS_API=false turns it off.
if _s3vectors.enabled():
    app.include_router(_s3vectors.router)
