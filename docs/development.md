# Development

## Running the tests

<!-- docs-test: skip -->
```bash
docker compose -f minio/docker-compose.yaml up -d
export MINIO_ENDPOINT=localhost:9000 MINIO_ACCESS_KEY=minioadmin MINIO_SECRET_KEY=minioadmin123
uv sync --all-extras
uv run pytest
```

**Fast tests.** These need no MinIO and no model: they use a fake MinIO client and a fake embedder, with no network access.

| File | Covers |
|---|---|
| `tests/test_vectorstore_golden.py` | the store's core behaviour |
| `tests/test_segments.py` | segment storage and compaction |
| `tests/test_filters.py` | the filter language |
| `tests/test_edge_cases.py` | boundaries and odd inputs |
| `tests/test_properties.py` | randomized checks against a dict + numpy brute-force model |
| `tests/test_s3vectors_api.py` | boto3 against an in-process server |

**Tests against real MinIO:**

- `tests/test_concurrency_minio.py` runs several writer processes at once. Set `CAS_WORKERS=16` for a heavier run.
- The rest are end-to-end checks with the real MinIO and embedding model.

## Documentation

The docs are these Markdown files under `docs/`, published with Backstage TechDocs (`mkdocs.yml`). Every `bash` and `python` block in them is run in CI against the Docker stack, so the examples can't go stale. To run them yourself:

<!-- docs-test: skip -->
```bash
docker compose up -d --build
export MINIO_ENDPOINT=localhost:9000 MINIO_ACCESS_KEY=minioadmin MINIO_SECRET_KEY=minioadmin123
uv sync --all-extras
PATH=$PWD/.venv/bin:$PATH uv run python scripts/run_doc_examples.py docs/*.md
```

Write examples that check what they show: `curl -sf … | jq -e '…'` for HTTP, and `assert` in Python. Put `<!-- docs-test: skip -->` on the line before a block that shouldn't run, such as one that starts the stack.

## Embeddings

Embeddings run on ONNX Runtime, with no PyTorch.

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

## Dependencies

Dependencies are locked in `uv.lock`, which is committed, so `uv sync` is reproducible. Dependabot proposes updates for GitHub Actions, the Docker base images and the pinned MinIO image. Python dependencies are bumped by hand with `uv lock --upgrade`.

## Releasing

Releases are automated with [release-please](https://github.com/googleapis/release-please).

1. **Give every PR a [Conventional Commit](https://www.conventionalcommits.org/) title,** such as `fix: …`, `feat: …` or `docs: …`. PRs are squash-merged, so the title becomes the one commit on `main` that release-please reads. `feat:`, `fix:`, `perf:` and `deps:` appear in the changelog. `docs:`, `chore:`, `ci:`, `test:` and `refactor:` don't. A title without a prefix is left out of the changelog, along with everything in that PR.
2. **Every push to `main` updates a release PR.** It bumps the version in `pyproject.toml`, `uv.lock` and `.release-please-manifest.json`, and adds the new entries to `CHANGELOG.md`.
3. **Merging the release PR ships it.** CI tags `v<version>` and creates the GitHub release. It then publishes the wheel to PyPI with Trusted Publishing, and pushes the image to `ghcr.io` as `<version>`, `<major.minor>` and `latest`, after the tests and the image smoke test pass.

Don't edit the version by hand: CI fails if the three files disagree.

**One PR, several changelog entries.** Add a commit override at the end of the PR description, one Conventional Commit per line. It also fixes a PR that's already merged: edit its description, and the next release PR picks it up.

```
BEGIN_COMMIT_OVERRIDE
fix(ci): tag images without the v
fix(compose): give MinIO the same credentials as the API
END_COMMIT_OVERRIDE
```
