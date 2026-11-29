# Development

## Running the tests

<!-- docs-test: skip -->
```bash
docker compose -f minio/docker-compose.yaml up -d
export MINIO_ENDPOINT=localhost:9000 MINIO_ACCESS_KEY=minioadmin MINIO_SECRET_KEY=minioadmin123
uv sync --all-extras
uv run pytest
```

**Fast tests.** Almost every test needs no MinIO and no model: they use a fake MinIO client and a fake embedder, and touch the network only to talk to servers they start on localhost.

| File | Covers |
|---|---|
| `tests/test_vectorstore_golden.py` | the store's core behaviour |
| `tests/test_segments.py`, `tests/test_cache.py` | segment storage and compaction; the memory budget |
| `tests/test_filters.py`, `tests/test_filter_index.py` | the filter language, and its in-memory index |
| `tests/test_edge_cases.py` | boundaries and odd inputs |
| `tests/test_properties.py` | randomized checks against a dict + numpy brute-force model |
| `tests/test_chunking.py` | long documents split into chunks |
| `tests/test_approximate.py`, `tests/test_graph_save.py`, `tests/test_precision.py` | HNSW search, saved graphs, float16 and int8 vectors |
| `tests/test_hybrid.py` | keyword (BM25) and hybrid search, in both APIs |
| `tests/test_remote_embedding.py` | remote models, against a fake OpenAI-compatible endpoint it serves itself |
| `tests/test_rerank.py`, `tests/test_aliases_reindex.py` | re-ranking (with a fake reranker), aliases and reindexing |
| `tests/test_search_quality.py` | search by example, grouping, diversifying; the `eval` command |
| `tests/test_qol.py`, `tests/test_api_additions.py` | facets, paging, expiry, index modes; metadata updates, batch search, per-index models, tags |
| `tests/test_backup.py` | backups and restores, incremental ones and ones in a bucket included |
| `tests/test_ingest.py`, `tests/test_query_cache.py` | streamed JSON Lines uploads; the query embedding cache |
| `tests/test_api.py`, `tests/test_cli.py`, `tests/test_observability.py` | the HTTP API, the CLI, metrics and logs |
| `tests/test_s3vectors_api.py` | boto3 against an in-process server |
| `tests/test_docs_consistency.py` | the docs against the code: every setting, metric, CLI command and flag |

**Tests with the real models,** which download the pinned files from Hugging Face on first run: `tests/test_embedding.py` (every embedding model) and `test_the_reranker_matches_sentence_transformers` in `tests/test_rerank.py`.

**Tests against real MinIO:**

- `tests/test_concurrency_minio.py` runs several writer processes at once. Set `CAS_WORKERS=16` for a heavier run.
- `tests/test_vectorstore.py` checks the whole thing end to end, with the real MinIO and embedding model.

## Documentation

The docs are these Markdown files under `docs/`, published with Backstage TechDocs (`mkdocs.yml`). Every `bash` and `python` block in them is run in CI against the Docker stack, so the examples can't go stale. To run them yourself:

<!-- docs-test: skip -->
```bash
docker compose up -d --build
export MINIO_ENDPOINT=localhost:9000 MINIO_ACCESS_KEY=minioadmin MINIO_SECRET_KEY=minioadmin123
uv sync --all-extras
PATH=$PWD/.venv/bin:$PATH uv run python scripts/run_doc_examples.py docs/*.md
```

Write examples that check what they show: `curl -sf … | jq -e '…'` for HTTP, and `assert` in Python. Put `<!-- docs-test: skip -->` on the line before a block that shouldn't run, such as one that starts the stack. `<!-- docs-test: file NAME -->` there instead saves the block as `NAME` without running it, so later blocks can run it: a script a guide shows in full, say.

## Embeddings

Embeddings and re-ranking run on ONNX Runtime, with no PyTorch.

- **Compatibility:** `vectorstore/embedding.py` reproduces sentence-transformers' pipeline (Transformer plus mean pooling) from each model's files, pinned to an exact Hugging Face revision in `MODELS`. `tests/test_embedding.py` checks every model against reference vectors made by sentence-transformers, so new vectors stay compatible with ones stored earlier.
- **Adding a model, or changing a revision:**
  1. Add or edit its entry in `MODELS`: a sentence-transformers model with mean pooling and an `onnx/model.onnx` in its repo. Note its padding token and `max_seq_length`.
  2. Update the CI cache key, which names every pinned revision.
  3. Generate its reference vectors. A CPU-only PyTorch keeps the download small:

<!-- docs-test: skip -->
```bash
uv run --with sentence-transformers==6.0.0 --with "torch==2.*" --index https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match python scripts/make_embedding_fixture.py MODEL_NAME
```

- **The reranker** works the same way: `vectorstore/rerank.py` pins it in `RERANKERS`, and `tests/test_rerank.py` checks its scores against sentence-transformers' `CrossEncoder`. After changing its revision, update the CI cache key and regenerate the reference scores with `scripts/make_rerank_fixture.py`, run like the command above.

## Dependencies

Dependencies are locked in `uv.lock`, which is committed, so `uv sync` is reproducible. Dependabot proposes updates for GitHub Actions, the Docker base images and the pinned MinIO image. Python dependencies are bumped by hand with `uv lock --upgrade`.

## Releasing

Releases are automated with [release-please](https://github.com/googleapis/release-please).

1. **Give every commit a [Conventional Commit](https://www.conventionalcommits.org/) message,** such as `fix: …`, `feat: …` or `docs: …`. PRs are merged with merge commits, not squashed, so each commit of a PR lands on `main` as it is, and release-please reads every one. `feat:`, `fix:`, `perf:` and `deps:` appear in the changelog. `docs:`, `chore:`, `ci:`, `test:` and `refactor:` don't, and neither does a commit without a prefix.
    - **Merge commits repeat the PR title** in their body, and release-please reads that as one more commit. A PR titled `feat: …` therefore shows up twice in the release PR's changelog. Remove the duplicate lines from the release PR's `CHANGELOG.md` and description before merging it.
2. **Every push to `main` updates a release PR.** It bumps the version in `pyproject.toml`, `uv.lock` and `.release-please-manifest.json`, and adds the new entries to `CHANGELOG.md`.
3. **Merging the release PR ships it.** CI tags `v<version>` and creates the GitHub release. It then publishes the wheel to PyPI with Trusted Publishing, and pushes the image to `ghcr.io` as `<version>`, `<major.minor>` and `latest`, after the tests and the image smoke test pass.

Don't edit the version by hand: CI fails if the three files disagree.

### Before merging a release PR

release-please opens the release PR with GitHub's own token, so CI doesn't run on it. Check it by hand, at the release PR's head:

1. **The changelog:** every change once, under the right heading. Remove the lines that merge commits repeat (see step 1 above) from `CHANGELOG.md` and the PR description.
2. **The docs against the code.** `tests/test_docs_consistency.py` already checks, on every PR, that every setting, metric, CLI command and flag is documented and that the docs mention none that don't exist. Read the rest for each change in the changelog:
    - limits, defaults, error tables and the storage layout, against the code;
    - sample outputs (the JSON and CLI output shown after examples), against what the server and CLI print now;
    - image tags and versions in the README, Getting started and Operations, against the new version;
    - Upgrading in Operations, if stored data changed: what older versions can't read, and how to roll back.
3. **Everything, locally:** the whole test suite, including the real-model tests; `mkdocs build --strict`; the wheel installed in a clean virtualenv; the image built with `--no-cache` and `S3VAH_EXTRA_MODELS=ms-marco-MiniLM-L6-v2`; and every doc example run against that image.

**Changing a PR's changelog entries.** Add a commit override at the end of the PR description, one Conventional Commit per line. It also fixes a PR that's already merged: edit its description, and the next release PR picks it up.

```
BEGIN_COMMIT_OVERRIDE
fix(ci): tag images without the v
fix(compose): give MinIO the same credentials as the API
END_COMMIT_OVERRIDE
```
