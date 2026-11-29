# s3-vectors-at-home

> "Mom, can I have S3 Vectors?" "We have S3 Vectors at home."

A self-hosted vector store: **MinIO + FAISS + FastAPI**. One server, two APIs:

- **A text API.** Send text, search by meaning, by keyword (BM25), or both (hybrid). Embeddings are built in (`all-MiniLM-L6-v2` on ONNX Runtime), or come from any OpenAI-compatible endpoint: Ollama, vLLM, OpenAI.
- **The [Amazon S3 Vectors](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors.html) API.** Point `boto3` or any AWS SDK at it and bring your own vectors. Full-text and hybrid `QueryVectors` work too.

Search is exact by default, metadata filters included, and an index can opt into approximate (HNSW) search when it's big enough to need it, and into float16 or int8 vectors to fit in less memory. Text searches can be re-ranked with a cross-encoder, and aliases let you rebuild an index under a new model with no downtime. Searches page with `offset` and cut off at `min_score`, can find documents like one you have, keep one result per source and push near-duplicates down, and `s3-vectors-cli eval` measures their quality on your own data. Facets count metadata values, and documents can expire. Any number of processes can safely write to the same bucket at once. And a write costs the same whether an index holds 50 documents or 50,000.

## Quick start

<!-- docs-test: skip -->
```bash
docker compose up -d --build        # MinIO on :9000, the API on http://localhost:8000
```

```bash
curl -X POST localhost:8000/upload/bulk -H 'content-type: application/json' -d '{"docs": [
  {"doc_id": "cat",    "text": "a cat sat on the mat", "metadata": {"kind": "pet"}},
  {"doc_id": "rocket", "text": "rocket engine thrust", "metadata": {"kind": "space"}}]}'

curl -X POST localhost:8000/search -H 'content-type: application/json' \
  -d '{"query": "kitten on a rug", "top_k": 1}'
# {"matches": ["cat"], "results": [{"doc_id": "cat", "score": 0.6022, "metadata": {"kind": "pet"}}]}
```

With your own vectors, through the AWS SDK:

<!-- docs-test: skip -->
```python
import boto3

s3v = boto3.client("s3vectors", endpoint_url="http://localhost:8000", region_name="us-east-1",
                   aws_access_key_id="any", aws_secret_access_key="any")
s3v.create_vector_bucket(vectorBucketName="media")
s3v.create_index(vectorBucketName="media", indexName="movies", dataType="float32",
                 dimension=4, distanceMetric="cosine")
s3v.put_vectors(vectorBucketName="media", indexName="movies", vectors=[
    {"key": "star-wars", "data": {"float32": [0.1, 0.9, 0.2, 0.0]}, "metadata": {"year": 1977}}])
s3v.query_vectors(vectorBucketName="media", indexName="movies", topK=3,
                  queryVector={"float32": [0.1, 0.8, 0.2, 0.1]}, filter={"year": {"$lt": 1980}},
                  returnDistance=True)
```

Also available: `pip install s3-vectors-at-home`, which installs the server and the `s3-vectors-cli` command, and the image `ghcr.io/muratcanozdemir/s3-vectors-at-home:0.3`.

## Documentation

| | |
|---|---|
| [Getting started](docs/getting-started.md) | Docker, pip or source; your first index |
| [Text API](docs/text-api.md) | every route, with examples and errors |
| [Filters](docs/filters.md) | the metadata filter language |
| [S3 Vectors API](docs/s3-vectors.md) | boto3 examples, limits, differences from AWS |
| [CLI](docs/cli.md) | `s3-vectors-cli` commands and exit codes |
| [Index a bucket of files](docs/index-a-bucket.md) | a script that indexes the text files in a MinIO bucket, and keeps the index in sync |
| [Configuration](docs/configuration.md) | environment variables |
| [Operations](docs/operations.md) | deploying, storage, concurrency, performance, metrics and logs, backups, upgrading |
| [Development](docs/development.md) | tests, docs examples, releasing |

Every example in the docs (and the `curl` quick start above) runs in CI against the real stack. The boto3 snippet is a short version of the tested one in [S3 Vectors API](docs/s3-vectors.md).

The server doesn't authenticate requests. Run it on a network you trust.

## License

[MIT](LICENSE)
