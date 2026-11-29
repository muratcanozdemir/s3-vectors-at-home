# Operations

## Deploying

- **One container per API process group.** The image runs `python -m api.serve`, which starts uvicorn with `WEB_CONCURRENCY` workers, on `HOST`:`PORT` (default `0.0.0.0:8000`). For more throughput, add workers or replicas; they all share one MinIO bucket safely (see [below](#many-processes-one-bucket)).
- **Health:** `GET /status` answers once the model and the default index are loaded. The image's `HEALTHCHECK` uses it, and so should your orchestrator's readiness probe.
- **Startup is fail-fast.** The server exits if MinIO is unreachable or doesn't enforce conditional writes. `compose.yaml` restarts it until MinIO is up.
- **Image tags:** `ghcr.io/muratcanozdemir/s3-vectors-at-home:<version>` (e.g. `0.4.0`), `:<major.minor>` (e.g. `0.4`, which moves with patch releases), and `:latest`. The published image has the default embedding model built in, but not the multilingual model or the reranker: build your own with `S3VAH_EXTRA_MODELS` for those (see [Configuration](configuration.md#embedding-models)).
- **Security:** neither API authenticates, and the S3 Vectors API doesn't check request signatures. Keep the server on a trusted network, or put an authenticating proxy in front of it.

## Requirements

The object store must **enforce conditional writes**: `If-Match` and `If-None-Match: *` on PUT. All concurrency safety rests on them.

- **MinIO:** enforces them in releases since late 2024; `minio/docker-compose.yaml` pins one.
- **Other stores:** the server checks at startup and refuses to run on a store that ignores them, rather than quietly risk lost updates.

## Storage layout

An index is a small **manifest** plus immutable **segments**:

```
vectors/                                   # the MinIO bucket
├── indexes/<name>.manifest.json           # which segments make up the index; the only object rewritten
├── segments/<name>/<incarnation>/<id>.seg # text, metadata and vectors (or delete markers) of one write
├── graphs/<name>/<incarnation>.hnsw       # an approximate index's saved graph (rebuilt if missing)
├── aliases.json                           # the text API's aliases, rewritten when one changes
└── s3vectors/
    ├── _buckets/<vector-bucket>.json      # S3 Vectors bucket registry
    └── <vector-bucket>/indexes/…, segments/…, graphs/…   # the same layout, per vector bucket
```

- **Writes** upload one segment holding just that write's documents, then append it to the manifest. A write therefore costs the same whether the index holds 50 documents or 50,000.
- **Reads** (get, list, count, search, filtering) are served from memory.
- **Caching:** every operation does a cheap `HEAD` on the manifest. When another process has written, only the new manifest and the segments not yet seen are downloaded.

## Memory

Every worker process keeps each index it has used in memory: vectors, text and metadata. Roughly, a document takes 4.4 bytes per dimension per vector (2.2 with [`float16` precision](#compressed-vectors), 1.1 with `int8`), plus its text, plus ~200 bytes; a 384-dimension text index needs about 2.7 KB per short document, so 100,000 documents take ~270 MB, in every worker.

- **The budget:** `S3VAH_CACHE_MB` caps what one process holds across all its indexes, text and S3 Vectors alike. When the total goes over, the indexes used least recently are dropped. The next request for a dropped index reloads it from MinIO (about 0.3 s for 50,000 documents), so set the budget above what your busy indexes need, and let it trim the ones used rarely.
- **The index in use** is never dropped. An index bigger than the whole budget still works; it's just the only one kept.
- **Without a budget** (the default), nothing is dropped, as in earlier versions.
- **Approximate indexes** count their graph too, and the field indexes filters build. So do the word indexes of [keyword and hybrid search](text-api.md#keyword-and-hybrid-search), about 50 bytes per distinct word per document, built on an index's first such search.
- **Watching it:** `GET /status` reports this worker's `cache`: how many indexes it holds, their estimated `bytes`, the `max_bytes` budget, and the `evictions` so far. Frequent evictions mean the budget is too small for the working set. The size is an estimate: it came within about 10% of measured memory for 384- and 1,024-dimension indexes.
- **With several workers,** each has its own budget: total memory is up to `WEB_CONCURRENCY` × `S3VAH_CACHE_MB`, plus about 240 MB per worker for the server and the model before any index is loaded.

## Compaction

- **Automatic:** segments are merged in the background after writes, size-tiered. An index keeps a few dozen segments at most, and each document is rewritten about log₂(n) times over its life.
- **Manual:** `POST /indexes/{name}/compact` (or `s3-vectors-cli indexes compact NAME`) merges everything into one segment. It reclaims the space of overwritten and deleted documents, and it's useful before a backup.
- **Orphans:** compaction also deletes segments that a crash or failed write left behind and nothing references, once they're an hour old. This assumes the clocks of the machines writing to a bucket agree to within about 45 minutes.

## Many processes, one bucket

Any number of API workers, replicas and CLI runs can read and write the same bucket at once.

- **Compare-and-swap:** every manifest update is a conditional PUT, so a writer that loses a race reloads and appends its segment on top. No update is lost, and merges use the same mechanism.
- **Same document from several writers:** every record gets a sequence number, and a document's newest record wins as a whole. Concurrent writes to one `doc_id` are safe.
- **Throughput ceiling:** all writes to one index pass through its manifest, so they top out at roughly 100+ per second across all processes. With 32 processes writing flat out against local MinIO, about 120 writes/s went through, and every write succeeded, the slowest after 36 attempts.
- **Batch for more:** `/upload/bulk` and `PutVectors` write many documents per manifest update.
- **Write timeout:** a write that keeps losing for 30 seconds gives up without being applied. The API answers 503 with `Retry-After`, S3 Vectors answers `ServiceUnavailableException`, and the CLI exits 1.
- **Deletes are final:** a write racing an index delete fails with "index not found" rather than re-creating the index. Re-creating the name gives a fresh, empty index.

## Performance

Measured on a laptop against local MinIO.

**With 1,000 documents:**

| Operation | Time |
|---|---|
| bulk upload | ~1.3 s (almost all of it the embedding model) |
| search | ~3 ms (about 2 ms embedding the query, 1 ms checking the manifest) |
| filtered search | ~4 ms |
| get, list, count | under 1 ms |

**A single write** stays at about 6–12 ms and uploads about 6 KB, whatever the index size. The old one-object layout cost more as the index grew:

| Index size | Old layout | Now |
|---|---|---|
| 1,000 docs | 13 ms / 1.8 MB | ~6–12 ms / ~6 KB |
| 10,000 docs | 71 ms / 18 MB | ~6–12 ms / ~6 KB |
| 50,000 docs | 565 ms / 88 MB | ~6–12 ms / ~6 KB |

**Loading** a 50,000-document index from scratch takes about 0.3 s. The API loads the model and the default index at startup, so the first request isn't slow.

## Approximate search

Every index searches exactly unless it's created as approximate: with `"search": "approximate"` in the text API, `--approximate` in the CLI, or `S3VAH_S3VECTORS_SEARCH=approximate` for new S3 Vectors indexes. An approximate index searches an HNSW graph instead of comparing the query with every vector.

Measured on 100,000 clustered 384-dimension vectors, top 10:

| Search | Exact index | Approximate index | Recall |
|---|---|---|---|
| no filter | 7.6 ms | 0.2 ms | 100% |
| filter matching 1% | 0.3 ms | 0.3 ms | 100% |
| filter matching 25% | 8 ms | 5 ms | 100% |
| filter matching 60% | 15 ms | 11 ms | 100% |

- **When it's worth it:** for large indexes searched often, without a filter or with broad filters. Below 2,000 vectors no graph is built at all, since exact search is already well under a millisecond.
- **Recall:** the true top 10 came back for every test query here, but approximate means not guaranteed. Real embeddings are clustered, which suits graphs; data spread uniformly in many dimensions is much harder. Measure with your own data: send the same search with `"exact": true` and compare. Raising `ef_search` improves recall. To measure whether searches find the documents you want, rather than the exact top k, see [Measuring search quality](cli.md#measuring-search-quality).
- **Filters:** a filter that matches at most 20,000 vectors or 5% of the index is searched exactly over just those vectors, which is both fast and exact. A broader one searches the graph, skipping documents that don't match.
- **Building the graph:** the graph is built in the background, with `S3VAH_GRAPH_BUILD_THREADS` threads, after many deletes, and when an index is loaded without a usable saved graph. Until it's built, searches are exact, and `/status` shows `"graph_ready": false`.
- **Saved graphs:** a newly built graph is saved to MinIO, as `graphs/INDEX/INCARNATION.hnsw` next to the index. It's saved again once a quarter more vectors have been added since. A worker that loads the index starts from the saved graph instead of building one, so approximate search is ready as soon as the index has loaded.
  - **Changes since the save:** the worker reuses a saved node only if it holds exactly that vector's current value. New and changed vectors are linked in on load, and deleted or replaced ones are skipped. A saved graph that is too far behind is ignored, and the worker builds a fresh one in the background: that happens when more than a quarter of the vectors are new or changed, and likewise when the graph is damaged or was built with other settings.
  - **Measured** on 100,000 clustered 384-dimension vectors, with 8 build threads. A restart without a saved graph loaded in 1.4 s and had its graph 3.6 s after starting. With one, approximate search was ready at 1.9 s, with no build and the same recall.
  - **Storage:** a saved graph holds its vectors, so it's about the size of the index's vectors again: 155 MB in that test. `S3VAH_GRAPH_SAVE=off` turns saving off, and each worker then builds its own graph after a restart. [Backups](#backups) include graphs only with `--graphs`; without them, a restored index builds and saves a new one.
- **Writes** go into the graph as they arrive: about 0.1 ms a vector on one thread, with bigger writes spread over the build threads. Bulk loading 100,000 vectors in batches of 5,000 took about 5 s, against 1.3 s for an exact index.
- **Deletes** leave a gap in the graph that searches skip. Once more than a quarter of it is gaps, the index is compacted and the graph rebuilt in the background.
- **Memory:** the graph adds about 400–500 bytes a vector (with the default `m` of 32). While a graph is being built, the index's vectors are held twice.

## Compressed vectors

An index created with a `precision` holds its vectors compressed in memory: `"float16"` in 2 bytes a dimension, `"int8"` in 1, instead of float32's 4. Searches compare the query with the compressed vectors, so results and distances are close to exact rather than exact.

Measured on 100,000 clustered 384-dimension vectors, top 10, one thread:

| Search | Precision | Recall | Time | Memory | Saved graph |
|---|---|---|---|---|---|
| exact | `float32` (default) | 100% | 7.8 ms | 156 MB | |
| exact | `float16` | 100% | 4.7 ms | 80 MB | |
| exact | `int8` | 97% | 5.4 ms | 48 MB | |
| approximate | `float32` | 94% | 0.15 ms | 195 MB | 182 MB |
| approximate | `float16` | 93% | 0.13 ms | 118 MB | 105 MB |
| approximate | `int8` | 90% | 0.12 ms | 80 MB | 67 MB |

(This data set is harder for graphs than the one in [Approximate search](#approximate-search); compare the rows with each other.)

- **Which to pick:** `float16` is nearly free: half the memory, the same results, and faster to search. `int8` is for when memory is what limits you, at a few points of recall.
- **Storage:** what's stored in MinIO is unchanged. Segments keep every vector as float32, so nothing is lost for good, and an index's precision can't degrade its data. Saved graphs are stored compressed, as the table shows.
- **int8's ranges** are learnt from the vectors: an exact index holds float32 until it has 1,000 vectors, then compresses them all, and an approximate one compresses when it builds its graph. Later vectors outside the learnt ranges are clipped to them, so the ranges are widened by 20% to leave room.
- **`"exact": true`** on a compressed index compares the query with every compressed vector: exhaustive, but not float32-exact.
- **Metadata updates** (`PATCH /document`) on a compressed text index embed the document again, since the vector in memory isn't the stored one. On a float32 index they don't.
- **S3 Vectors indexes** take their precision from `S3VAH_S3VECTORS_PRECISION` when created. `GetVectors` and `ListVectors` still return exactly the float32 values you sent, since those indexes keep a copy of each vector as given; compression saves the search copy, a little under half of their vector memory.

## Limits

| | |
|---|---|
| Text API `top_k` | 1–1,000, and `offset` + `top_k` at most 1,000 |
| Text API batch search | 100 queries |
| Text API paging | `skip` ≥ 0, `limit` 0–1,000 |
| Text API facets | 1–20 fields, up to 1,000 values each |
| Text API index and alias names | 1–63 characters: `a-z`, `0-9` and `-` |
| `doc_id` | up to 512 characters, no `/` |
| Text API metadata | 32 keys of up to 64 characters, 4 KB; lists of up to 64 values |
| Filters | `$and`/`$or` nested up to 8 deep |

The S3 Vectors limits are in [S3 Vectors API](s3-vectors.md#limits).

## Backups

`s3-vectors-cli backup DIR` copies every index, text API and S3 Vectors alike, into a new local directory, or into a bucket (see [Backups in a bucket](#backups-in-a-bucket)). `s3-vectors-cli restore DIR` puts them back. Neither needs the server to be stopped.

```bash
dir=$(mktemp -d)/vectors-backup
curl -sf -X POST localhost:8000/indexes -H 'content-type: application/json' -d '{"name": "backup-demo"}'
curl -sf -X POST localhost:8000/indexes/backup-demo/upload -H 'content-type: application/json' \
  -d '{"doc_id": "note", "text": "remember the milk"}'

s3-vectors-cli backup "$dir"
curl -sf -X DELETE localhost:8000/indexes/backup-demo          # disaster strikes
s3-vectors-cli restore "$dir" --index backup-demo
curl -sf localhost:8000/indexes/backup-demo/document/note | jq -e '.text == "remember the milk"'
curl -sf -X DELETE localhost:8000/indexes/backup-demo
```

- **Incremental:** `backup DIR --base EARLIER` takes every segment the earlier backup has from it, and downloads only the segments written since, plus the small manifests. Segments are never rewritten, so a segment an earlier backup holds is still exactly right. On the same disk the files are hard-linked: a nightly backup of a big index that changes little costs little bandwidth, time or disk. Each backup is still complete on its own: delete any of them, and the others stay restorable.

```bash
base=$(mktemp -d)
curl -sf -X POST localhost:8000/indexes -H 'content-type: application/json' -d '{"name": "nightly"}'
curl -sf -X POST localhost:8000/indexes/nightly/upload -H 'content-type: application/json' \
  -d '{"doc_id": "a", "text": "first night"}'
s3-vectors-cli backup "$base/mon"
curl -sf -X POST localhost:8000/indexes/nightly/upload -H 'content-type: application/json' \
  -d '{"doc_id": "b", "text": "second night"}'
s3-vectors-cli backup "$base/tue" --base "$base/mon" | grep -q "took"
rm -rf "$base/mon"                                             # tue stands alone
curl -sf -X DELETE localhost:8000/indexes/nightly
s3-vectors-cli restore "$base/tue" --index nightly
curl -sf localhost:8000/indexes/nightly/status | jq -e '.document_count == 2'
curl -sf -X DELETE localhost:8000/indexes/nightly
```

- **Consistent while writes go on:** an index is copied as of one moment. The backup reads its manifest, copies the segments it lists, and saves that same manifest, so concurrent writes are either all in the copy or not in it at all. If compaction removes a segment mid-copy, the backup follows the newer manifest.
- **The directory** holds one file per object, at its object key, plus `backup.json`, which lists every file with its size and MD5. It's written last, so a directory without it is an unfinished backup. Copy the directory anywhere: it's plain files.
- **Restores check first:** every file is verified against `backup.json` before anything is written. Segments go up before their manifest, so a running server never sees a half-restored index.
- **Restores never overwrite** an existing index unless you pass `--replace`. Running servers then reload the replaced index on their next request, and compaction deletes its old segments later. A fresh server creates an empty `default` index on startup, so restoring `default` into it needs `--replace`.
- **Choosing indexes:** `--index NAME` (repeatable) restores some of them: text API indexes by name, S3 Vectors ones as `BUCKET/INDEX`. `--dry-run` checks the backup and reports what would be restored.
- **Saved graphs:** `--graphs` also copies approximate indexes' [saved graphs](#approximate-search), and a restore puts them back, so restored indexes are searched approximately as soon as they load instead of after a rebuild. They're about the size of the index's vectors (less with [compressed vectors](#compressed-vectors)), and always downloaded in full, since a graph's object is rewritten each time it's saved again. Without `--graphs`, the first worker to load a restored index builds one and saves it.
- **Memory:** objects are streamed to disk 1 MB at a time, so a backup needs little memory however big the segments are.
- **Not included:** indexes still in a layout older than manifests, because nothing has used them since an upgrade. The backup lists any it finds; any request to such an index migrates it, and then it can be backed up.
- **In Docker,** back up to a mounted directory, for example `docker compose run --rm --user "$(id -u):$(id -g)" -v "$PWD/backups:/backups" api s3-vectors-cli backup /backups/today`. A path inside the container disappears with it, and `--user` lets the container's process write to your directory (it runs as UID 10001 otherwise).
- **Aliases** are backed up too. A restore puts back the aliases of the indexes it restores, keeping any alias the bucket already has under that name unless `--replace` is given.
- **Compact first** (optional) for a smaller copy without overwritten or deleted documents.

### Backups in a bucket

Give `backup` and `restore` an `s3://BUCKET/PREFIX` instead of a directory, and the backup goes to that bucket: the same files, each an object under the prefix. No local disk is needed, however big the indexes are.

```bash
to=s3://vectors-backups/demo-$(date +%s%N)
curl -sf -X POST localhost:8000/indexes -H 'content-type: application/json' -d '{"name": "offsite"}'
curl -sf -X POST localhost:8000/indexes/offsite/upload -H 'content-type: application/json' \
  -d '{"doc_id": "a", "text": "kept in a bucket"}'
s3-vectors-cli backup "$to/mon"
curl -sf -X POST localhost:8000/indexes/offsite/upload -H 'content-type: application/json' \
  -d '{"doc_id": "b", "text": "and another"}'
s3-vectors-cli backup "$to/tue" --base "$to/mon" | grep -q "took"
curl -sf -X DELETE localhost:8000/indexes/offsite
s3-vectors-cli restore "$to/tue" --index offsite
curl -sf localhost:8000/indexes/offsite/status | jq -e '.document_count == 2'
curl -sf -X DELETE localhost:8000/indexes/offsite
```

- **Where:** by default, the same object store, in another bucket, which `backup` creates if it doesn't exist. It refuses the bucket being backed up. For an off-site copy, set `S3VAH_BACKUP_ENDPOINT`, `S3VAH_BACKUP_ACCESS_KEY` and `S3VAH_BACKUP_SECRET_KEY` (and `S3VAH_BACKUP_SECURE=true` for HTTPS; see [Configuration](configuration.md#object-store)) to send backups to another store. Restores from `s3://` read from it too.
- **A new prefix each time:** like a directory, the prefix must be empty.
- **Incremental:** `--base` must also be an `s3://` backup on the same store. Its segments are copied inside the object store, so they don't pass through the machine running the CLI.
- **Memory and checks:** objects stream through, 16 MB at a time. Objects up to 16 MB go up in one piece, so a restore checks them by size and ETag without reading them. Bigger ones are read and hashed before anything is restored, as from a directory.
- **Keep them:** to expire old backups, give the bucket a lifecycle rule, or delete a prefix with `mc rm --recursive`. Each backup stands alone, as on disk.

A bucket copy, for example with `mc mirror`, also works if writes are paused, or if it copies manifests last: a manifest copied before its newest segments points at objects the copy doesn't have.

## Metrics

`GET /metrics` serves [Prometheus](https://prometheus.io/) metrics. Point a scrape job at it:

```bash
curl -sf localhost:8000/metrics | grep -q '^s3vah_http_requests_total'
```

<!-- docs-test: skip -->
```yaml
scrape_configs:
  - job_name: s3-vectors-at-home
    static_configs:
      - targets: ["localhost:8000"]
```

| Metric | Labels | What it tells you |
|---|---|---|
| `s3vah_http_requests_total`, `s3vah_http_request_duration_seconds` | `method`, `route`, `status` | Traffic, errors and latency per route. `route` is the template, such as `/indexes/{index}/search`. Unmatched paths share one value, `<unmatched>`. |
| `s3vah_http_requests_in_progress` | | Requests being answered now. |
| `s3vah_embedding_seconds`, `s3vah_embedded_texts_total` | `model` | Embedding time per batch, and texts embedded. This is usually most of a search's or upload's time. |
| `s3vah_query_cache_total` | `result` (`hit`, `miss`) | Search queries looked up in the [query embedding cache](configuration.md#server). Each hit is a query not embedded again: a remote model's round trip saved, or about 3 ms of the built-in one on a laptop CPU. |
| `s3vah_searches_total`, `s3vah_search_seconds` | `search` (`exact`, `approximate`, `text`, `hybrid`) | Search time, not counting embedding the query. A hybrid search's vector part isn't counted again as exact or approximate. |
| `s3vah_index_commits_total` | `result` (`committed`, `noop`, `gave_up`, `error`) | Writes. `gave_up` is a write that lost to concurrent writers for 30 s: a 503. |
| `s3vah_index_commit_seconds` | | Time per write, including retries. |
| `s3vah_index_write_conflicts_total` | | Manifest updates retried after losing to another writer. A steady rate means contention on the same index. |
| `s3vah_index_loads_total`, `s3vah_index_load_seconds` | `kind` (`full`, `incremental`) | Indexes read from the object store. Many `full` loads with evictions mean the cache is too small. |
| `s3vah_index_cache_bytes`, `s3vah_index_cache_indexes`, `s3vah_index_cache_budget_bytes`, `s3vah_index_cache_evictions_total` | | Memory held by loaded indexes, against the [budget](#memory). |
| `s3vah_compactions_total`, `s3vah_compaction_seconds` | `result` (`merged`, `skipped`, `failed`) | Segment merges. |
| `s3vah_graph_builds_total`, `s3vah_graph_build_seconds` | `result` (`built`, `failed`) | HNSW graph builds for [approximate indexes](#approximate-search). |
| `s3vah_graph_saves_total` | `result` (`saved`, `failed`) | Graphs saved to MinIO. |
| `s3vah_graph_loads_total` | `result` (`used`, `missing`, `stale`, `damaged`, `unreadable`) | What became of the saved graph when an approximate index was loaded. Anything but `used` means a build. |
| `s3vah_object_store_requests_total`, `s3vah_object_store_request_seconds` | `operation` (`get`, `put`, `head`, `delete`), `result` (`ok`, `not_found`, `conflict`, `error`) | Requests to MinIO, and how they ended. |
| `s3vah_model_loads_total` | `model` | Embedding models loaded into memory. |
| `s3vah_expired_documents_total` | | Documents dropped from memory because their [expiry](text-api.md#expiring-documents) passed, counted by each worker. |
| `s3vah_rerank_seconds` | `model` | Time to [re-rank](text-api.md#re-ranking) one search's candidates. |
| `s3vah_embedding_requests_total` | `model`, `result` (`ok`, `retried`, `failed`) | Requests to [remote embedding models](configuration.md#remote-models). Retries mean the endpoint is busy or flaky; failures reached a client as a 503. |
| `s3vah_build_info` | `version` | Always 1; which release is running. |

- **Labels never include index names, document ids or raw paths,** so the number of series doesn't grow with your data. `GET /status` reports per-index counts.
- **Several workers:** with `WEB_CONCURRENCY` > 1, each worker counts separately. Set `PROMETHEUS_MULTIPROC_DIR` to an empty directory that every worker can write, and each scrape reports the sum over all of them. The Docker image sets it. `python -m api.serve`, which the image runs, empties it at every start. If you start `uvicorn` directly, empty it yourself first.
- **Alerts worth having:**
  - a rising rate of 5xx `s3vah_http_requests_total`;
  - any `s3vah_index_commits_total{result="gave_up"}`;
  - `s3vah_compactions_total{result="failed"}` or `s3vah_graph_builds_total{result="failed"}`;
  - `s3vah_object_store_requests_total{result="error"}`;
  - a steady `rate(s3vah_index_cache_evictions_total[5m])`.

## Logs

The server logs to stderr, one line per event. `S3VAH_LOG_FORMAT=json` writes one JSON object a line, for log collectors. The default, `text`, is for reading:

<!-- docs-test: skip -->
```text
2026-11-28T21:01:47.778Z INFO    vectorstore.core: index loaded request_id=99e8f84096b84065 index=papers documents=3 vectors=5 segments=2 seconds=0.012
2026-11-28T21:01:47.779Z INFO    api.access: request request_id=99e8f84096b84065 method=POST route=/indexes/{index}/search path=/indexes/papers/search status=200 duration_ms=12.0 client=10.0.0.7
```

- **Request ids:** every request gets one, from the client's `X-Request-ID` header or made up. It's returned in the response's `X-Request-ID` header and is on every line logged while answering, so a client's error report leads straight to the server's lines.
- **Access log:** `api.access` logs one line per request, with route, status, duration and client. It replaces uvicorn's own access log. Health checks and scrapes of `/status` and `/metrics` are logged at `DEBUG`.
- **Uniform output:** uvicorn's lines use the same format and level. With `python -m api.serve`, as in the Docker image, that includes the lines uvicorn's parent process writes before any worker starts.

| Level | Logged |
|---|---|
| `ERROR` | Unhandled errors, with the traceback and request id (answered with a 500); damaged index data. |
| `WARNING` | Writes that gave up on concurrent writers (503); failed compactions, graph builds, graph saves and cleanups (retried later); unusable saved graphs; remote embedding requests that failed, each retry included; S3 Vectors 5xx errors. |
| `INFO` | Server ready, with its settings; each request; indexes and embedding models loaded, with sizes and seconds; full compactions; HNSW graphs built, saved, and loaded instead of built. |
| `DEBUG` | Health checks; write retries after conflicts; indexes dropped from memory; partial merges; empty indexes loaded. |

`S3VAH_LOG_LEVEL` sets the level. The CLI logs `WARNING` and above to stderr, so its stdout stays the command's output.

## Upgrading

Each index is migrated the first time it's used:

- from the previous one-object layout (`indexes/<name>.v3.bin`);
- for the default index, also from the original layouts (`index.v2.bin`, or `faiss.index` + `index.ids.json` with per-document `<id>.npy` / `<id>.meta.json` objects), with empty metadata.

The old objects are left in place, and nothing reads them again, so delete them once you're sure you won't roll back. Don't run old and new versions against the same bucket at the same time: the old code doesn't see writes made by the new.

**Long documents (chunking).** Segments from earlier versions read unchanged, and documents in them keep their single vector until they are written again. Once a document longer than 256 tokens has been written, though, its index has segments that versions without chunking can't read: they report the index as unreadable. To roll back, delete or re-upload those documents with `S3VAH_CHUNK_OVERLAP=off` and compact first.

**Rolling back from 0.4 to 0.3.** 0.4 stores indexes exactly as 0.3 does, so 0.3 reads them. It can't use what 0.4 added: [backups in a bucket](#backups-in-a-bucket) (copy one to a directory first, with `mc mirror`, to restore it with 0.3), streamed uploads, and the new search options.

**Rolling back from 0.3 to 0.2.** Versions before 0.3 don't know what 0.3 added: an index with a `precision` or a remote model, aliases, and expiries. Delete or reindex such indexes before rolling back, and delete aliases; documents with an expiry would no longer expire.
