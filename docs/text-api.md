# Text API

Store text with optional metadata; search it by meaning. The server embeds text itself, with `all-MiniLM-L6-v2` (384 dimensions, cosine similarity).

Every document route exists twice:

- at the root (`/upload`, `/search`, …), working on the `default` index, which always exists;
- under `/indexes/{name}` (`/indexes/papers/upload`, …), working on a named index.

The examples below use a named index, `papers`. All request and response bodies are JSON.

## Indexes

```bash
# Create (201; 409 if it already exists)
curl -sf -X POST localhost:8000/indexes -H 'content-type: application/json' -d '{"name": "papers"}'
# List
curl -sf localhost:8000/indexes | jq -e '.indexes | index("papers")'
```

```json
{"status": "created", "index": "papers"}
{"indexes": ["default", "papers"], "aliases": {}}
```

Index names are 1–63 characters of `a-z`, `0-9` and `-`, and can't start or end with `-`. `DELETE /indexes/{name}` deletes an index and all its documents; `default` can't be deleted.

**Approximate search.** Indexes search exactly unless created with `"search": "approximate"`, which searches an HNSW graph instead. With 100,000 vectors, that's about 0.2 ms a search instead of about 8 ms, and it finds the true top 10 nearly every time. The choice is fixed when the index is created, and the `default` index is always exact. See [Operations](operations.md#approximate-search) for when it's worth it and what it costs.

```bash
curl -sf -X POST localhost:8000/indexes -H 'content-type: application/json' \
  -d '{"name": "big-papers", "search": "approximate", "ef_search": 100}'
curl -sf localhost:8000/indexes/big-papers/status | jq -e '.search == "approximate"'
curl -sf -X DELETE localhost:8000/indexes/big-papers
```

**Precision.** An index can hold its vectors compressed in memory, with `"precision": "float16"`, half the memory and no measurable loss, or `"int8"`, a quarter of the memory for about 3 points of recall. It works with exact and approximate search, and is fixed when the index is created. See [Operations](operations.md#compressed-vectors) for the numbers.

```bash
curl -sf -X POST localhost:8000/indexes -H 'content-type: application/json' \
  -d '{"name": "compact-papers", "precision": "float16"}'
curl -sf localhost:8000/indexes/compact-papers/status | jq -e '.precision == "float16"'
curl -sf -X DELETE localhost:8000/indexes/compact-papers
```

The tuning parameters are optional, and apply only to approximate indexes: `m`, the graph links per vector (4–128, default 32); `ef_construction`, the candidate list while building (8–1,024, default 64); and `ef_search`, the candidate list while searching (8–4,096, default 64). Raising them improves recall, at the cost of speed and memory. A search on an approximate index can pass `"exact": true` to compare against every vector, for example to measure recall.

## Adding documents

One document; adding an existing `doc_id` replaces it:

```bash
curl -sf -X POST localhost:8000/indexes/papers/upload -H 'content-type: application/json' -d '{
  "doc_id": "attention",
  "text": "Attention is all you need: the Transformer, built on self-attention.",
  "metadata": {"year": 2017, "tags": ["nlp", "transformers"]}
}'
```

Many at once, which is much faster: the batch is embedded in one call and written as one object.

```bash
curl -sf -X POST localhost:8000/indexes/papers/upload/bulk -H 'content-type: application/json' -d '{
  "docs": [
    {"doc_id": "resnet", "text": "Deep residual learning for image recognition.",
     "metadata": {"year": 2015, "tags": ["vision"]}},
    {"doc_id": "gcn", "text": "Semi-supervised classification with graph convolutional networks.",
     "metadata": {"year": 2016, "tags": ["graphs"]}},
    {"doc_id": "vit", "text": "An image is worth 16x16 words: transformers for image recognition at scale.",
     "metadata": {"year": 2020, "tags": ["vision", "transformers"]}}
  ]}' | jq -e '.count == 3'
```

```json
{"status": "ok", "count": 3}
```

A bulk upload is all-or-nothing on validation: every document is checked first, and one bad `doc_id` or metadata value rejects the whole batch with a 400, writing nothing. If a `doc_id` repeats within a batch, the last one wins.

**Large uploads, streamed.** `POST /upload/stream` takes [JSON Lines](https://jsonlines.org/): one document a line, with the same fields as `/upload`. The server reads the lines as they arrive and writes them 256 at a time, so an upload can be any size without the body ever being held in memory. `curl -T FILE -X POST` streams a file without reading it into memory first; `-T -` streams stdin.

```bash
printf '%s\n' \
  '{"doc_id": "stream-1", "text": "Streamed in, one line at a time.", "metadata": {"via": "stream"}}' \
  '{"doc_id": "stream-2", "text": "Each batch is embedded and written as it fills.", "metadata": {"via": "stream"}}' \
  | curl -sf -X POST -T - localhost:8000/indexes/papers/upload/stream -H 'content-type: application/x-ndjson' \
  | jq -e '. == {"status": "ok", "count": 2, "lines": 2}'
curl -sf -X POST localhost:8000/indexes/papers/documents/delete -H 'content-type: application/json' \
  -d '{"filter": {"via": "stream"}}' | jq -e '.deleted == 2'
```

- **Batches:** `?batch_size=N` (1–10,000, default 256) sets how many documents are embedded and written at a time. A batch is also cut at 8 MB of lines. A line can be up to 64 MB.
- **Errors stop the upload, not undo it.** Each batch is all-or-nothing, but the batches before a bad line or a rejected batch stay written. The 400 says how far it got: `{"detail": "line 3 isn't valid JSON: ... (uploaded 2 document(s), through line 2)", "uploaded": 2, "through_line": 2}`. Fix the line and send the rest with `?skip_lines=2`, which skips that many lines first. Sending documents again replaces them, so resending everything is safe too.

**Rules:**

- **`doc_id`:** a non-empty string of up to 512 characters, without `/`.
- **`text`:** any string, stored in full. A text longer than the model's 256-token window is split into chunks, and all of it is searchable; see [Long documents](#long-documents).
- **`metadata`:** a flat object of up to 32 keys and 4 KB. Values are strings, numbers, booleans, or lists of those. Metadata is optional.
- **`expires_at` or `ttl_seconds`** (optional) delete the document at a time or after a while; see [Expiring documents](#expiring-documents).

## Searching

```bash
curl -sf -X POST localhost:8000/indexes/papers/search -H 'content-type: application/json' \
  -d '{"query": "neural networks for pictures", "top_k": 2}' | jq -e '.matches == ["resnet", "vit"]'
```

```json
{
  "matches": ["resnet", "vit"],
  "results": [
    {"doc_id": "resnet", "score": 0.5405, "metadata": {"year": 2015, "tags": ["vision"]}},
    {"doc_id": "vit",    "score": 0.5345, "metadata": {"year": 2020, "tags": ["vision", "transformers"]}}
  ]
}
```

- `matches` lists doc_ids, closest first. `results` has the same order, adding `score` (cosine similarity, −1 to 1, higher is closer) and the metadata, and with `"passages": true` the best-matching passage (see [Long documents](#long-documents)).
- `top_k` defaults to 5 and can be 1–1000. Fewer results come back if the index has fewer documents.

Add a `filter` to search only documents whose metadata matches. On an exact index, results stay exact: you get the true top-k among the matching documents.

```bash
curl -sf -X POST localhost:8000/indexes/papers/search -H 'content-type: application/json' \
  -d '{"query": "neural networks for pictures", "top_k": 2, "filter": {"year": {"$gte": 2018}}}' \
  | jq -e '.matches == ["vit"]'
```

The filter language is in [Filters](filters.md).

**Paging and minimum scores.** `offset` skips that many of the best matches, so `offset: 10, top_k: 10` is the second page of ten. `offset + top_k` can be up to 1000. `min_score` leaves out matches scoring below it, so fewer than `top_k` can come back. It applies to the final score: cosine similarity, BM25 or the fused score depending on the [mode](#keyword-and-hybrid-search), or the reranker's relevance with [`rerank`](#re-ranking). Both work in batches too.

```bash
curl -sf -X POST localhost:8000/indexes/papers/search -H 'content-type: application/json' \
  -d '{"query": "neural networks for pictures", "top_k": 1, "offset": 1}' | jq -e '.matches == ["vit"]'
curl -sf -X POST localhost:8000/indexes/papers/search -H 'content-type: application/json' \
  -d '{"query": "neural networks for pictures", "top_k": 5, "min_score": 0.537}' | jq -e '.matches == ["resnet"]'
```

## Facets

`POST /facets` counts the most common values of metadata fields, among every document or those a [filter](filters.md) matches. Use it to show filter choices with their counts next to search results.

```bash
curl -sf -X POST localhost:8000/indexes/papers/facets -H 'content-type: application/json' \
  -d '{"fields": ["tags", "year"], "filter": {"year": {"$gte": 2016}}, "limit": 2}' \
  | jq -e '.documents == 3 and .facets.tags == [{"value": "transformers", "count": 2}, {"value": "graphs", "count": 1}]'
```

```json
{
  "documents": 3,
  "facets": {
    "tags": [{"value": "transformers", "count": 2}, {"value": "graphs", "count": 1}],
    "year": [{"value": 2016, "count": 1}, {"value": 2017, "count": 1}]
  }
}
```

- **Counts:** `documents` is how many documents matched. Each field lists its values with the number of documents that have each, most first, then by value. A list counts once per element, so `tags` counts can add up to more than `documents`.
- **Limits:** 1–20 `fields`, and `limit` (default 10, up to 1,000) values per field.
- **Cost:** it reads the same in-memory index as filters, one field at a time: about as fast as a filtered search.

## Keyword and hybrid search

A search matches by meaning unless it says otherwise. `"mode"` changes that:

| `mode` | Matches | `score` |
|---|---|---|
| `vector` (default) | by meaning: the query's embedding against the documents' | cosine similarity, −1 to 1 |
| `keyword` | by the query's words, ranked by [BM25](https://en.wikipedia.org/wiki/Okapi_BM25) | BM25, 0 and up |
| `hybrid` | both, fused by [Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) | the fused score |

Keyword search finds exact words that embeddings blur: names, codes, rare terms. A document that shares no word with the query doesn't match at all.

```bash
curl -sf -X POST localhost:8000/indexes/papers/search -H 'content-type: application/json' \
  -d '{"query": "convolutional", "mode": "keyword"}' | jq -e '.matches == ["gcn"]'
```

Hybrid search runs both and fuses their rankings, which usually beats either one alone. Each result also has `scores`: `vector` (cosine similarity) if the vector search found the document, and `keyword` (BM25) if it shares words with the query.

```bash
curl -sf -X POST localhost:8000/indexes/papers/search -H 'content-type: application/json' \
  -d '{"query": "transformers for image recognition", "mode": "hybrid", "top_k": 2}' \
  | jq -e '.matches[0] == "vit" and (.results[0].scores | has("vector") and has("keyword"))'
```

- **Words:** text is split into words of letters and digits, compared without case and after Unicode normalisation, so `Ｆｕｌｌ` matches `full`. Chinese, Japanese and Korean, which aren't written with spaces, are split into overlapping pairs of characters. There's no stemming: `network` doesn't match `networks`.
- **Fusing:** the top 100 (or `top_k`, if more) of each ranking are fused. A document's fused score is the sum of 1 / (60 + its rank) over the rankings it's in.
- **Filters, passages and batches** work the same in every mode. A keyword match's passage is the chunk with most of the query's words. A keyword search doesn't embed the query.
- **Cost:** the first keyword or hybrid search of an index builds its word index, which takes about 2 s per 100,000 documents of 60 words. After that it's kept up to date as documents change, and costs about 2 MB of memory per 1,000 such documents. A search takes 2–25 ms on 100,000 documents, slower for very common words.

## Re-ranking

`"rerank": true` re-orders a search's best matches with a cross-encoder, [`ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2). An embedding compares the query and each document separately. The cross-encoder reads the query together with each match's passage and judges how well it answers it, which usually ranks better. It's much too slow to run over a whole index, so it re-orders the best 50 matches of the search, in any `mode`.

```bash
curl -sf -X POST localhost:8000/indexes/papers/search -H 'content-type: application/json' \
  -d '{"query": "which paper introduced residual connections?", "top_k": 1, "rerank": true}' \
  | jq -e '.matches == ["resnet"] and (.results[0].scores | has("rerank") and has("vector"))'
```

- **Scores:** `score` becomes the cross-encoder's relevance, from 0 to 1. `scores` also has the score the match was found with: `vector`, `keyword` or `fused`.
- **Cost:** about 4 ms per candidate passage of 60 tokens on a laptop CPU, and 20 ms at 260. That's 0.2–1 s for 50 candidates, on top of the search. `S3VAH_RERANK_CANDIDATES` sets how many (1–1,000; default 50, or `top_k` if that's more). Batches re-rank each query that asks.
- **Language:** the model is trained on English.
- **The model** is downloaded on first use, about 90 MB. The Docker image doesn't include it: build with `--build-arg S3VAH_EXTRA_MODELS=ms-marco-MiniLM-L6-v2`. Without it, a re-ranked search is a 503 that says so. `GET /models` lists it under `rerankers`.

## Similar documents, grouping and diversity

Three search options shape which documents come back. Each works in every route that searches, batches included. The examples use a small index of support notes:

```bash
curl -sf -X POST localhost:8000/indexes -H 'content-type: application/json' -d '{"name": "notes"}' > /dev/null
curl -sf -X POST localhost:8000/indexes/notes/upload/bulk -H 'content-type: application/json' -d '{"docs": [
  {"doc_id": "manual-1", "text": "To reset the router, hold its reset button for ten seconds.", "metadata": {"source": "manual"}},
  {"doc_id": "manual-2", "text": "Hold the reset button on the router for ten seconds to reset it.", "metadata": {"source": "manual"}},
  {"doc_id": "manual-3", "text": "After a reset, the router admin password is printed on its label.", "metadata": {"source": "manual"}},
  {"doc_id": "faq-1", "text": "If the router keeps dropping the connection, restarting it often helps.", "metadata": {"source": "faq"}},
  {"doc_id": "blog-1", "text": "How we rebuilt our office network over one weekend.", "metadata": {"source": "blog"}}]}' \
  | jq -e '.count == 5'
```

**Documents like one you have.** `"like": DOC_ID` searches with that document's stored vector instead of a query. Use it for "related articles" or to find near-duplicates. Nothing is embedded, and the document itself isn't among the results.

```bash
curl -sf -X POST localhost:8000/indexes/notes/search -H 'content-type: application/json' \
  -d '{"like": "manual-1", "top_k": 2}' | jq -e '.matches == ["manual-2", "manual-3"]'
```

- **With a query too,** the search is for documents like that one *and* about the query: it searches with the sum of the two vectors. Hybrid search needs a `query`, for its keyword half. Keyword search and re-ranking can't use `like` alone.
- **A long document** that was split into chunks is searched by the mean of its chunks' vectors.
- **On a [compressed index](operations.md#compressed-vectors)** the stored vector is the float16 or int8 one, close to the original.
- **Errors:** a `doc_id` that isn't in the index is a 400.

**One result per source.** `"group_by": KEY` keeps at most `group_size` (default 1, up to 100) matches per value of a metadata key, the best ones. When long files are uploaded as many chunks, `group_by` on their file name stops one file from filling every result.

```bash
curl -sf -X POST localhost:8000/indexes/notes/search -H 'content-type: application/json' \
  -d '{"query": "how do I reset the router", "top_k": 3, "group_by": "source"}' \
  | jq -e '.matches == ["manual-1", "faq-1", "blog-1"]'
```

- **Values:** documents without the key are each a group of their own. A list value is one value, the whole list.
- **Fewer results:** the search looks through up to 10,000 of the best matches for enough groups. If it finds fewer than `top_k`, fewer come back.
- **Order:** results stay best first. `offset` pages through the grouped results.

**Fewer near-duplicates.** `"diversify": true` re-orders the matches with [Maximal Marginal Relevance](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf). Each next result is the one that best balances its score against how similar it is to the results already picked, so a match that repeats an earlier one sinks.

```bash
curl -sf -X POST localhost:8000/indexes/notes/search -H 'content-type: application/json' \
  -d '{"query": "how do I reset the router", "top_k": 3, "diversify": true}' \
  | jq -e '.matches[0] == "manual-1" and (.matches | index("manual-2")) == null'
```

- **The weight:** instead of `true` (0.5), give a number from 0 (by score only) to 1 (by diversity only).
- **Scores:** they don't change, so the results aren't in score order.
- **Candidates:** it picks among at least the best 100 matches, or 3 × (`offset` + `top_k`) if that's more, up to 2,000.
- **Order of steps:** grouping comes first, then re-ranking, then diversifying, so `rerank` and `diversify` together diversify by the reranker's scores. Diversity is measured by the matched chunks' stored vectors, in every mode.

```bash
curl -sf -X DELETE localhost:8000/indexes/notes
```

## Aliases and reindexing

An alias is a second name for an index. Every route that takes an index takes an alias, and works on the index it points to. Moving an alias to another index is atomic. Clients that use the alias go on working while you rebuild an index under a new model or new settings, then switch over at once.

```bash
curl -sf -X PUT localhost:8000/aliases/library -H 'content-type: application/json' -d '{"index": "papers"}'
curl -sf -X POST localhost:8000/indexes/library/search -H 'content-type: application/json' \
  -d '{"query": "neural networks for pictures", "top_k": 1}' | jq -e '.matches == ["resnet"]'

# Copy papers into a new index, approximate this time, and move the alias once it's caught up.
curl -sf -X POST localhost:8000/indexes/library/reindex -H 'content-type: application/json' \
  -d '{"target": "papers-v2", "search": "approximate", "alias": "library"}' | jq -e '.documents == 4'
curl -sf localhost:8000/aliases | jq -e '.aliases.library == "papers-v2"'

curl -sf -X DELETE localhost:8000/aliases/library
curl -sf -X DELETE localhost:8000/indexes/papers-v2
```

- **Reindexing** creates the target index and copies every document into it, text and metadata, embedding each again. Give it a `model`, a `search` (with `m`, `ef_construction` and `ef_search`) or a `precision`; anything left out is kept from the source.
- **Writes during a reindex** aren't lost. After the copy, the documents added, changed or deleted since are copied again, until a pass finds nothing new. Only then does the alias move. If the source never stops changing (five passes), the request is a 503, and the alias stays where it was.
- **Big indexes:** the request lasts as long as the copy, about the time a bulk upload of the whole index takes. The [CLI's `reindex`](cli.md#aliases-and-reindexing) shows progress as it goes.
- **Other workers** see an alias move within a second.
- **Names:** aliases and indexes share one set of names, so neither can take the other's. An alias points to an index, not to another alias. An index with aliases pointing to it can't be deleted until they're moved or deleted (409). `GET /indexes` lists the aliases too.
- **Backups** keep the aliases. A restore puts back those whose index it restores.

## Long documents

The default model reads at most 256 tokens (roughly 150–200 words) at a time; other [models](#embedding-models) have their own window. A longer text is split into chunks that fit, each sharing 32 tokens with the one before (`S3VAH_CHUNK_OVERLAP`) and never cutting a word in half, and every chunk gets its own vector. The document is still one document: getting, listing, counting, replacing and deleting work on the whole of it.

- **Scoring:** a document scores as its best-matching chunk, and appears at most once in the results. `top_k` counts documents, not chunks.
- **Passages:** add `"passages": true` to a search, and each result also has `passage`, the text of that best chunk, and `span`, its `[start, end)` character offsets in the document's text. For a document that wasn't split, the passage is the whole text.

```bash
curl -sf -X POST localhost:8000/indexes -H 'content-type: application/json' -d '{"name": "manuals"}'
filler=$(for i in $(seq 1 60); do printf 'Section %s covers invoicing, tax codes and ledger reconciliation. ' "$i"; done)
jq -n --arg f "$filler" '{docs: [
  {doc_id: "handbook", text: ($f + "The lighthouse keeper feeds the seagulls sardines at dawn. " + $f)},
  {doc_id: "ledger",   text: ($f + $f)}]}' \
  | curl -sf -X POST localhost:8000/indexes/manuals/upload/bulk -H 'content-type: application/json' -d @-

curl -sf -X POST localhost:8000/indexes/manuals/search -H 'content-type: application/json' \
  -d '{"query": "lighthouse keeper feeding seagulls", "top_k": 1, "passages": true}' \
  | jq -e '.matches == ["handbook"] and (.results[0].passage | contains("feeds the seagulls"))'
curl -sf localhost:8000/indexes/manuals/status | jq -e '.document_count == 2 and .vector_count > 2'
curl -sf -X DELETE localhost:8000/indexes/manuals
```

```json
{"matches": ["handbook"], "results": [{"doc_id": "handbook", "score": 0.2221, "metadata": {},
  "passage": "invoicing, tax codes and ledger reconciliation. Section 53 … The lighthouse keeper feeds the seagulls sardines at dawn. Section 1 … Section 10 covers invoicing, tax codes",
  "span": [3375, 4633]}]}
{"status": "ok", "index": "manuals", "document_count": 2, "vector_count": 14, "search": "exact", "precision": "float32", "graph_ready": false, "segments": 1, "storage_bytes": 37620, "embedding_model": "all-MiniLM-L6-v2", "cache": {...}}
```

The fact is in the middle of the handbook, far past its first 256 tokens. It's found in the chunk that contains it, which scores 0.22, while the best chunk of `ledger`, the same text without the fact, scores −0.09. Without chunking, both documents would have been embedded from the same opening and scored alike. (The passage is shortened here with `…`.)

`S3VAH_CHUNK_OVERLAP` sets the overlap, or turns chunking off (see [Configuration](configuration.md#server)). The setting applies to documents as they are written: documents written earlier keep the vectors they have until they are written again.

## Batch search

Up to 100 searches of one index in one request. Each takes the same fields as `/search`, and the results come back in the same order. It's faster than one search at a time, because all the queries are embedded in one call. Every query is validated first, so one bad query rejects the whole batch.

```bash
curl -sf -X POST localhost:8000/indexes/papers/search/batch -H 'content-type: application/json' -d '{"queries": [
  {"query": "neural networks for pictures", "top_k": 1},
  {"query": "graph learning", "top_k": 1, "filter": {"year": {"$lt": 2018}}}
]}' | jq -e '[.results[].matches] == [["resnet"], ["gcn"]]'
```

```json
{"results": [{"matches": ["resnet"], "results": [...]}, {"matches": ["gcn"], "results": [...]}]}
```

## Updating metadata

`PATCH /document/{doc_id}` changes a document's metadata and keeps its text. Nothing is embedded again, so it's much cheaper than uploading the document again.

```bash
# Replace the metadata:
curl -sf -X PATCH localhost:8000/indexes/papers/document/gcn -H 'content-type: application/json' \
  -d '{"metadata": {"year": 2016, "tags": ["graphs", "semi-supervised"]}}' | jq -e '.metadata.tags | length == 2'
# Or merge into it: listed keys are set, a null removes one.
curl -sf -X PATCH localhost:8000/indexes/papers/document/gcn -H 'content-type: application/json' \
  -d '{"metadata": {"cited": true, "tags": null}, "merge": true}' | jq -e '.metadata == {"year": 2016, "cited": true}'
```

```json
{"doc_id": "gcn", "metadata": {"year": 2016, "cited": true}}
```

- **Rules:** the result must follow the same metadata rules as an upload. A missing document is a 404.
- **Concurrent writes:** if another writer changes the document at the same moment, the update is applied on top of their version, so a merge never loses their change to other keys.

## Reading, listing and deleting

```bash
curl -sf localhost:8000/indexes/papers/document/gcn | jq -e '.metadata.year == 2016'
curl -sf 'localhost:8000/indexes/papers/documents?skip=0&limit=2' | jq -e '.documents | length == 2'
curl -sf -X DELETE localhost:8000/indexes/papers/document/gcn
```

```json
{"doc_id": "gcn", "text": "Semi-supervised classification with graph convolutional networks.", "metadata": {"year": 2016, "tags": ["graphs"]}}
{"documents": [{"doc_id": "attention", "text_preview": "Attention is all you need: the Transformer, built on self-attent", "metadata": {...}}, ...]}
{"status": "deleted"}
```

- `GET /documents` lists in `doc_id` order (by code point). `text_preview` is the first 64 characters.
- `skip` (≥ 0) and `limit` (0–1000, default 100) page through the list.
- Getting or deleting a missing document is a 404.

**Deleting by filter.** `POST /documents/delete` deletes every document whose metadata matches a [filter](filters.md), as one write, and says how many it deleted.

```bash
curl -sf -X POST localhost:8000/indexes/papers/upload -H 'content-type: application/json' \
  -d '{"doc_id": "draft", "text": "an unfinished idea", "metadata": {"draft": true}}'
curl -sf -X POST localhost:8000/indexes/papers/documents/delete -H 'content-type: application/json' \
  -d '{"filter": {"draft": true}}' | jq -e '.deleted == 1'
```

- **Empty filters** are refused with a 400. To delete everything, delete the index.
- **Concurrent writes:** a document that another writer changes at the same moment is deleted only if its new version still matches.

## Expiring documents

A document uploaded with `ttl_seconds` (from now) or `expires_at` (an ISO 8601 time, UTC if it has no zone, or unix seconds) is deleted when that time comes. Use it for sessions, caches or anything else that shouldn't pile up.

```bash
curl -sf -X POST localhost:8000/indexes/papers/upload -H 'content-type: application/json' \
  -d '{"doc_id": "note", "text": "reading list for this week", "ttl_seconds": 604800}'
curl -sf localhost:8000/indexes/papers/document/note | jq -e '.expires_at | endswith("Z")'
curl -sf -X POST localhost:8000/indexes/papers/upload/bulk -H 'content-type: application/json' \
  -d '{"docs": [{"doc_id": "event", "text": "workshop on graph networks", "expires_at": "2099-06-30T18:00:00Z"}]}'
curl -sf -X DELETE localhost:8000/indexes/papers/document/note
curl -sf -X DELETE localhost:8000/indexes/papers/document/event
```

- **When it's gone:** at its expiry, every worker stops returning it: searches, facets, gets, lists and counts. Storage keeps it until the next [compaction](#status-and-compaction) that reaches its segment, which then drops it for good.
- **Shown:** `GET /document` and `GET /documents` give `expires_at` (UTC) for a document that has one. It isn't part of the metadata, and can't be filtered on.
- **Changing it:** uploading the document again sets a new expiry, or none. Updating its metadata keeps it.
- **Clocks:** each worker uses its own clock, so keep them in sync (NTP).
- **Reindexing and backups** keep expiries. `s3vah_expired_documents_total` counts expired documents as each worker drops them.

## Embedding models

Each index embeds with one model, chosen when the index is created. The `default` index and older indexes use the default model, which is `all-MiniLM-L6-v2` unless the server sets `S3VAH_DEFAULT_MODEL`. `GET /models` lists the choices, built-in and remote, with the default in `default`:

| Model | Languages | Window | Dimensions |
|---|---|---|---|
| `all-MiniLM-L6-v2` (default) | English | 256 tokens | 384 |
| `paraphrase-multilingual-MiniLM-L12-v2` | 50+ languages | 128 tokens | 384 |
| any [remote model](configuration.md#remote-models) the server is configured with | the model's | the model's | the model's |

<!-- docs-test: skip -->
```bash
curl -sf -X POST localhost:8000/indexes -H 'content-type: application/json' \
  -d '{"name": "mixed-languages", "model": "paraphrase-multilingual-MiniLM-L12-v2"}'
```

- **Across languages:** with the multilingual model, a query in one language finds documents in another; "Äpfel im Herbst" finds "Apples and pears taste best in autumn."
- **Chunking** follows the model: longer texts are split into chunks of its window.
- **Download size:** each model is downloaded on first use. The multilingual one is ~470 MB, and takes about that much memory in every worker once an index uses it.
- **In Docker,** only the default model is built in, because the image runs offline. Add others when building it: `docker build --build-arg S3VAH_EXTRA_MODELS=paraphrase-multilingual-MiniLM-L12-v2 .` Creating an index with a model the server can't load is a 503 that says so.

## Status and compaction

```bash
curl -sf localhost:8000/indexes/papers/status | jq -e '.document_count == 3'
curl -sf -X POST localhost:8000/indexes/papers/compact | jq -e '.segments == 1'
```

```json
{"status": "ok", "index": "papers", "document_count": 3, "vector_count": 3, "search": "exact", "precision": "float32",
 "graph_ready": false, "segments": 6, "storage_bytes": 10094, "embedding_model": "all-MiniLM-L6-v2",
 "cache": {"indexes": 2, "bytes": 13938, "max_bytes": null, "evictions": 0}}
{"status": "ok", "index": "papers", "document_count": 3, "segments": 1, "storage_bytes": 5008}
```

`search` is `exact` or `approximate`, and `precision` how the vectors are held in memory. `graph_ready` says whether an approximate index's graph is built; until it is, its searches are exact. `cache` is this worker process's memory for loaded indexes, all of them; see [Operations](operations.md#memory).

Each write adds a small segment: eleven so far here, counting uploads, metadata updates and deletes. Compaction normally runs by itself in the background, once there are enough segments to be worth merging, which is why there are six, not eleven. Calling it merges everything into one segment and reclaims the space held by overwritten and deleted documents. See [Operations](operations.md#compaction).

## From Python

Any HTTP client works. With `httpx`, which the package already depends on:

```python
import httpx

api = httpx.Client(base_url="http://localhost:8000/indexes/papers", timeout=30)

api.post("/upload/bulk", json={"docs": [
    {"doc_id": "bert", "text": "BERT: pre-training of deep bidirectional transformers for language understanding.",
     "metadata": {"year": 2018, "tags": ["nlp", "transformers"]}},
]}).raise_for_status()

hits = api.post("/search", json={
    "query": "language model pre-training",
    "top_k": 3,
    "filter": {"tags": "nlp"},
}).json()["results"]

for hit in hits:
    print(f'{hit["score"]:.3f}  {hit["doc_id"]}  {hit["metadata"]["year"]}')
assert hits[0]["doc_id"] == "bert"
```

```bash
# Clean up the example index.
curl -sf -X DELETE localhost:8000/indexes/papers
```

## Errors

Errors come back as `{"detail": ...}` with these status codes:

| Status | When |
|---|---|
| 400 | invalid input (a [streamed upload](#adding-documents) also says how far it got): a bad `doc_id`, metadata or filter (`{"detail": "unknown operator '$regex' for 'year'"}`); a bad index name; deleting `default`; an expiry not in the future; a search with neither `query` nor `like`, or `like` naming a missing document |
| 404 | an unknown index, alias or document |
| 409 | creating an index that already exists; a name taken by an index or an alias; deleting an index that aliases point to |
| 422 | a malformed body or a parameter out of range, such as `top_k: 0` (FastAPI's validation format) |
| 500 | the stored data is unreadable (`IndexCorruptError`); this is a server-side problem, not a bad request |
| 503 | an embedding model or reranker this server can't load (see [Embedding models](#embedding-models) and [Re-ranking](#re-ranking)); a [remote model](configuration.md#remote-models) whose endpoint keeps failing, or whose settings changed since the index was created; a reindex whose source kept changing; or a write lost to concurrent writers for 30 seconds, which wasn't applied, so retry after `Retry-After` seconds. |
