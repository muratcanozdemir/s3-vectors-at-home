# Configuration

Everything is set with environment variables. The same variables apply to the server, the CLI and the Docker image.

## Object store

| Variable | Default | |
|---|---|---|
| `MINIO_ENDPOINT` | *(required)* | `host:port` of MinIO or another S3-compatible store, e.g. `localhost:9000` |
| `MINIO_ACCESS_KEY` | *(required)* | access key |
| `MINIO_SECRET_KEY` | *(required)* | secret key |
| `MINIO_SECURE` | `false` | `true` to connect over HTTPS |
| `S3VAH_BACKUP_ENDPOINT` | unset: the store above | `host:port` of another S3-compatible store for [backups to a bucket](operations.md#backups-in-a-bucket) (`s3://...`), with `S3VAH_BACKUP_ACCESS_KEY`, `S3VAH_BACKUP_SECRET_KEY` and `S3VAH_BACKUP_SECURE` (`true` for HTTPS) |

- **The bucket** is named `vectors` and is created on first start if it doesn't exist. Text-API indexes live at its root (`indexes/`, `segments/`); S3 Vectors data lives under `s3vectors/`.
- **Startup checks:** the server checks at startup that the store enforces conditional writes, and refuses to start if it doesn't. See [Operations](operations.md#requirements).

## Server

| Variable | Default | |
|---|---|---|
| `HOST`, `PORT` | `0.0.0.0`, `8000` | where `python -m api.serve`, which the Docker image runs, listens. With `uvicorn` directly, use its `--host` and `--port`. |
| `WEB_CONCURRENCY` | `1` | API worker processes (read by uvicorn). Workers share the bucket safely. |
| `S3VAH_EMBED_THREADS` | ONNX Runtime's default (all cores) | threads per worker for embedding. Set it to about cores ÷ workers. |
| `S3VAH_CACHE_MB` | no limit | memory for loaded indexes, per worker process, in MiB. Past it, the least recently used indexes are dropped and reloaded when next used. See [Operations](operations.md#memory). |
| `S3VAH_CHUNK_OVERLAP` | `32` | tokens shared by consecutive chunks of a long text in the text API; `off` embeds only the first 256 tokens, as earlier versions did. See [Long documents](text-api.md#long-documents). |
| `S3VAH_QUERY_CACHE` | `1024` | how many search queries' embeddings each worker keeps, so a query searched again (a retry, the next page with `offset`, a refreshing dashboard) isn't embedded again: about 1.5 KB each at 384 dimensions. The least recently used make room. `0` or `off` keeps none. |
| `S3VAH_RERANK_CANDIDATES` | `50` | how many of a search's best matches a [re-ranked search](text-api.md#re-ranking) re-orders (1–1,000). More looks deeper and takes longer: about 4 ms each. |
| `S3VAH_S3VECTORS_API` | `true` | `false` removes the [S3 Vectors API](s3-vectors.md) routes |
| `S3VAH_S3VECTORS_SEARCH` | `exact` | how new S3 Vectors indexes are searched: `exact` or `approximate`. Existing indexes keep the mode they were created with. See [Operations](operations.md#approximate-search). |
| `S3VAH_S3VECTORS_PRECISION` | `float32` | how new S3 Vectors indexes hold their vectors in memory: `float32`, `float16` or `int8`. See [Compressed vectors](operations.md#compressed-vectors). |
| `S3VAH_GRAPH_BUILD_THREADS` | half the cores | threads one approximate index's graph build may use |
| `S3VAH_GRAPH_SAVE` | `on` | `off`: don't save approximate indexes' graphs to MinIO, so every worker builds its own after a restart. See [Saved graphs](operations.md#approximate-search). |
| `S3VAH_GRAPH_BUILD` | `background` | `off`: never build graphs, so approximate indexes are searched exactly. The CLI defaults to `off`, since a run ends before a graph would be ready. |
| `S3VAH_REGION` | `us-east-1` | region shown in S3 Vectors ARNs |
| `S3VAH_ACCOUNT_ID` | `000000000000` | account shown in S3 Vectors ARNs |
| `S3VAH_LOG_FORMAT` | `text` | `json`: one JSON object a line, for log collectors. Applies to uvicorn's lines too. See [Logs](operations.md#logs). |
| `S3VAH_LOG_LEVEL` | `INFO` (CLI: `WARNING`) | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `PROMETHEUS_MULTIPROC_DIR` | unset (Docker image: `/tmp/s3vah-metrics`) | an empty directory where workers share their [metrics](operations.md#metrics). Needed when `WEB_CONCURRENCY` > 1. |

## Embedding models

The default model is `sentence-transformers/all-MiniLM-L6-v2`, and an index can be created with another one (see [Embedding models](text-api.md#embedding-models)). Each is pinned to an exact revision and run on ONNX Runtime. Outside Docker, a model is downloaded from Hugging Face the first time it's used, and cached. The standard Hugging Face variables apply:

| Variable | |
|---|---|
| `HF_HOME` | cache directory (default `~/.cache/huggingface`) |
| `HF_HUB_OFFLINE=1` | never download; use the cache. The Docker image sets this, and has the default model built in. Build it with `--build-arg S3VAH_EXTRA_MODELS="NAME ..."` to build in others, the reranker `ms-marco-MiniLM-L6-v2` included. With Compose, set `S3VAH_EXTRA_MODELS` in your shell or `.env` before `docker compose up --build`. |

### Remote models

An index can also embed with a model served elsewhere, through the OpenAI embeddings API (`POST /v1/embeddings`). [Ollama](https://ollama.com), vLLM, LM Studio, LocalAI, Hugging Face Text Embeddings Inference, Docker Model Runner and OpenAI itself all speak it. That gives you bigger models and GPUs without making the image bigger.

| Variable | Default | |
|---|---|---|
| `S3VAH_REMOTE_MODELS` | none | a JSON list of remote models, or the path to a file holding one |
| `S3VAH_DEFAULT_MODEL` | `all-MiniLM-L6-v2` | the model new indexes use when created without one, including the `default` index if it doesn't exist yet. With a remote model here, the server doesn't load the built-in one at all. |

<!-- docs-test: skip -->
```bash
export OPENAI_API_KEY=sk-...
export S3VAH_REMOTE_MODELS='[
  {"name": "nomic", "url": "http://ollama:11434/v1", "model": "nomic-embed-text", "max_tokens": 2048,
   "query_prefix": "search_query: ", "document_prefix": "search_document: "},
  {"name": "openai-small", "url": "https://api.openai.com/v1", "model": "text-embedding-3-small",
   "api_key_env": "OPENAI_API_KEY", "dimensions": 512, "max_tokens": 8191}
]'
export S3VAH_DEFAULT_MODEL=nomic
```

Each model takes:

| Field | | |
|---|---|---|
| `name` | required | what indexes are created with: `{"name": "papers", "model": "nomic"}`. It can't be a built-in model's name. |
| `url` | required | the API's base URL, up to and including `/v1` |
| `model` | required | the model the endpoint is asked for |
| `api_key_env` | | the environment variable holding a bearer token. Keys can't go in the list itself. |
| `dimensions` | the model's | sent as `dimensions`, for models that can return shorter vectors, like OpenAI's `text-embedding-3` models |
| `max_tokens` | `512` | the model's input window. Longer texts are split into chunks of about 0.6 words per token, since the model's own tokenizer isn't at hand. |
| `query_prefix`, `document_prefix` | none | text put before queries and before documents. Some models need one, like nomic-embed-text and the E5 models. |
| `batch_size` | `64` | texts per request |
| `timeout_s` | `30` | seconds per request |
| `languages` | | shown in `GET /models` |

- **Retries:** a request that fails to connect, times out, or gets a 429 or 5xx is tried 4 times in all, backing off, and following `Retry-After`. After that, or on another error, the request is a 503 that names the model and the endpoint's error. `s3vah_embedding_requests_total` counts requests by model and result.
- **Changing a model's settings:** an index records its remote model's `model`, `dimensions` and prefixes when it's created. If they change later under the same name, the index refuses to embed with 503, since new vectors wouldn't be comparable with the stored ones. Changing `url`, the key, `batch_size` or `timeout_s` is fine: move the model to another server whenever you like.
- **Removing a model** from the list makes its indexes answer 503 until it's back. Their data is kept.
- **Checking it:** creating an index embeds a probe text, so a wrong URL, model or key fails then, with the endpoint's error message.

## Docker Compose

`compose.yaml` and `minio/docker-compose.yaml` read these from your shell or from an `.env` file next to `compose.yaml`. MinIO and the API get the same credentials:

<!-- docs-test: skip -->
```bash
# .env
MINIO_ACCESS_KEY=change-me
MINIO_SECRET_KEY=change-me-too-at-least-8-chars
WEB_CONCURRENCY=4
S3VAH_EMBED_THREADS=2
```

MinIO sets its root user from the credentials only when it first creates its data volume. To change them later, recreate the volume with `docker compose down -v`, which deletes the stored data, or change the user in MinIO itself.
