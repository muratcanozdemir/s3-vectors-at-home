# CLI

`s3-vectors-cli` works on the same storage as the [text API](text-api.md), directly, with no server needed. It's installed with the package (`pip install s3-vectors-at-home`) and reads the [MinIO settings](configuration.md) from the environment.

<!-- docs-test: skip -->
```bash
export MINIO_ENDPOINT=localhost:9000 MINIO_ACCESS_KEY=minioadmin MINIO_SECRET_KEY=minioadmin123
```

Inside the Docker stack it's already configured: `docker compose exec api s3-vectors-cli status`.

The CLI and any number of API servers can use the same bucket at the same time; see [Operations](operations.md#many-processes-one-bucket). The first command loads the embedding model, about a second, plus a one-time download outside Docker.

## Indexes

```bash
s3-vectors-cli indexes create cli-demo
s3-vectors-cli indexes list
```

```
Created index cli-demo
cli-demo
default
```

`indexes delete NAME` deletes an index. `indexes compact [NAME]` merges an index's segments, which normally happens by itself.

## Documents

Every document command takes `--index NAME` after the command name. Without it, commands use the `default` index.

```bash
s3-vectors-cli upload --index cli-demo --doc-id note-1 --text "Buy oat milk and coffee" \
  --metadata '{"list": "groceries", "priority": 2}'

cat > docs.json <<'JSON'
[
  {"doc_id": "note-2", "text": "Call the dentist about Tuesday", "metadata": {"list": "errands"}},
  {"doc_id": "note-3", "text": "Pick up bread and eggs",          "metadata": {"list": "groceries", "priority": 1}}
]
JSON
s3-vectors-cli bulk-upload --index cli-demo --file docs.json

s3-vectors-cli search --index cli-demo --query "shopping for breakfast" --top-k 2 \
  --filter '{"list": "groceries"}' --scores

s3-vectors-cli get --index cli-demo --doc-id note-2
s3-vectors-cli list --index cli-demo --limit 10
s3-vectors-cli delete --index cli-demo --doc-id note-2
s3-vectors-cli status --index cli-demo
```

```
Uploaded note-1
Bulk uploaded 2 documents.
0.5551  note-3
0.4888  note-1
{
  "doc_id": "note-2",
  "text": "Call the dentist about Tuesday",
  "metadata": {
    "list": "errands"
  }
}
note-1 - Buy oat milk and coffee
note-2 - Call the dentist about Tuesday
note-3 - Pick up bread and eggs
Deleted note-2
Index: cli-demo
Documents: 2 (2 vectors)
Segments: 3 (4,976 bytes)
Embedding model: all-MiniLM-L6-v2
```

- **The bulk file** is a JSON list of `{"doc_id", "text", "metadata"?}` objects. As with the API, one bad entry rejects the whole file and nothing is uploaded.
- **A JSON Lines bulk file,** one document a line, is streamed instead: read a line at a time and written in batches of `--batch-size` (default 256), with progress on stderr, so it can be any size. `--file -` reads stdin. A bad line stops the upload after the batches before it, and the error says which line to resume after: `--skip-lines N` starts after line N. See [Large uploads, streamed](text-api.md#adding-documents).
- **`indexes create NAME --approximate`** creates an index searched through an HNSW graph, with optional `--m`, `--ef-construction` and `--ef-search` (see [Text API](text-api.md#indexes)). `--precision float16` or `int8` holds its vectors compressed (see [Compressed vectors](operations.md#compressed-vectors)). `search --exact` compares against every vector, even on an approximate index. `search --mode keyword` matches by words (BM25), and `--mode hybrid` fuses that with the vector search (see [Text API](text-api.md#keyword-and-hybrid-search)). `search --rerank` re-orders the best matches with a cross-encoder (see [Re-ranking](text-api.md#re-ranking)). `status` shows whether an approximate index's graph is ready.
- **`update-metadata --doc-id ID --metadata JSON [--merge]`** changes a document's metadata without embedding it again, and **`delete --filter JSON`** deletes every matching document; see [Text API](text-api.md#updating-metadata).
- **`indexes create NAME --model MODEL`** picks the index's embedding model, and **`models`** lists them.
- **`backup DIR`** (with `--base EARLIER_DIR` for an incremental backup, `--graphs` to include saved graphs) and **`restore DIR`** (with `--index NAME`, `--replace`, `--dry-run`) copy indexes to a local directory, or an `s3://BUCKET/PREFIX`, and back; see [Operations](operations.md#backups).
- **`search --offset N`** skips the N best matches, for paging, and **`--min-score X`** leaves out matches scoring below X. **`facets --field KEY [--field KEY ...] [--filter JSON] [--limit N]`** counts the most common values of metadata fields; see [Facets](text-api.md#facets).
- **`upload --ttl SECONDS`** or **`--expires-at TIME`** deletes the document then, and bulk files take `expires_at` or `ttl_seconds` per document; see [Expiring documents](text-api.md#expiring-documents).
- **`list`** takes `--skip` and `--limit` (default 20) to page through the documents, in `doc_id` order.
- **`search --like DOC_ID`** finds documents like that one, with or without `--query`. **`--group-by KEY`** (with `--group-size N`) keeps the best match per value of a metadata key, and **`--diversify [WEIGHT]`** sinks near-duplicates; see [Similar documents, grouping and diversity](text-api.md#similar-documents-grouping-and-diversity).
- **`search` without `--scores`** prints `Matches: [...]`. With `--passages` it prints each match's score, doc_id and `[start:end]` span, then the best-matching passage, indented.

## Measuring search quality

`eval` scores searches against documents you know should come back, so you can compare search modes, re-ranking, models and index settings on your own data. Write one judgment per line, JSON Lines: a query and its relevant doc_ids, either as a list or as `{doc_id: grade}`, where a higher grade is more relevant. A judgment can also have a `filter`.

```bash
cat > judgments.jsonl <<'JSONL'
{"query": "shopping for breakfast", "relevant": ["note-3"]}
{"query": "coffee", "relevant": {"note-1": 2}}
JSONL
s3-vectors-cli eval --index cli-demo --file judgments.jsonl --mode vector --mode keyword --top-k 1
```

```
2 queries, k=1
index     mode    rerank    recall@1    mrr@1   ndcg@1  ms/query
cli-demo  vector  no           1.000    1.000    1.000       7.2
cli-demo  keyword no           0.500    0.500    0.500       0.7
```

- **The measures,** each averaged over the queries, at k = `--top-k` (default 10):
    - **recall@k:** the share of a query's relevant documents in its top k.
    - **MRR@k:** 1 / the rank of the first relevant result, or 0 if none is in the top k.
    - **nDCG@k:** how close the ranking is to the best possible order of the relevant documents, from 0 to 1, with grade *g* counting 2^*g* − 1.
- **Comparing:** repeat `--index` (an index or an alias) and `--mode` to get a row for each combination. `--rerank` adds a re-ranked row for each, and `--exact` searches approximate indexes exactly. To compare models, precision or HNSW settings, [reindex](#aliases-and-reindexing) into indexes with each and pass them all.
- **Speed:** `ms/query` includes embedding the queries, which go 100 at a time, as a [batch search](text-api.md#batch-search) does.
- **`--json`** prints the rows as JSON instead.

## Aliases and reindexing

`reindex SOURCE TARGET` copies an index into a new one, embedding every document again, and shows its progress. It takes `--model`, `--approximate` or `--exact` (with `--m`, `--ef-construction`, `--ef-search`), `--precision`, and `--alias NAME` to move an alias to the new index once it has caught up. `aliases set ALIAS INDEX`, `aliases list` and `aliases delete ALIAS` manage aliases. See [Aliases and reindexing](text-api.md#aliases-and-reindexing).

```bash
s3-vectors-cli aliases set notes cli-demo
s3-vectors-cli reindex notes cli-demo-v2 --precision float16 --alias notes
s3-vectors-cli aliases list
s3-vectors-cli aliases delete notes
s3-vectors-cli indexes delete cli-demo-v2
```

```
Alias notes -> cli-demo
Reindexed cli-demo into cli-demo-v2: 2 documents in 0.0 s (2 pass(es)); alias notes now points to it
notes -> cli-demo-v2
Deleted alias notes
Deleted index cli-demo-v2
```

## Exit codes

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | an error, printed as one `Error: ...` line on stderr: invalid JSON, a bad doc_id, metadata or filter, an unknown index, a missing file, an unreachable or refusing object store, unreadable stored data, or a write that lost to concurrent writers for 30 seconds. `get` and `delete` of a missing document also exit 1 (`Not found.`). |
| 2 | invalid command-line usage (argparse) |

```bash
# Errors are one line on stderr, with exit code 1: safe to use in scripts.
if s3-vectors-cli get --index cli-demo --doc-id no-such-note 2>/dev/null; then exit 1; fi
s3-vectors-cli indexes delete cli-demo
```
