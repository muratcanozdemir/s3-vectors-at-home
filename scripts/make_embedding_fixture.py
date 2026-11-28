"""Regenerate the reference vectors in tests/data/ for one embedding model.

The reference vectors come from sentence-transformers (PyTorch), which is
what produced every vector stored by earlier versions. The ONNX embedder
must reproduce them, or existing data would stop matching new queries;
tests/test_embedding.py checks it against these on every run. They only
need regenerating when a model's pinned revision changes, or a model is
added to vectorstore.embedding.MODELS.

    uv run --with sentence-transformers==6.0.0 python scripts/make_embedding_fixture.py [MODEL]

MODEL defaults to the default model. Its file is embedding_reference.npz;
other models' are embedding_reference_<MODEL>.npz.
"""

import json
import pathlib
import sys

import numpy as np
import sentence_transformers
import torch
from sentence_transformers import SentenceTransformer

from vectorstore.embedding import DEFAULT_MODEL, model_spec

long_words = " ".join(f"word{i} lorem ipsum dolor" for i in range(400))  # far past 256 tokens
mid_words = " ".join(f"token{i}" for i in range(70))  # between 128 and 256 tokens
short_mid_words = " ".join(f"word{i}" for i in range(40))  # between 64 and 128 tokens (multilingual model)
TEXTS = [
    "hello world",
    "",
    "   ",
    "a",
    "The quick brown fox jumps over the lazy dog.",
    "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG.",
    "Vector search with FAISS and MinIO",
    "Äpfel und Birnen schmecken im Herbst am besten.",
    "Elmalar ve armutlar sonbaharda en lezzetlidir.",
    "Les pommes et les poires sont meilleures en automne.",
    "東京は日本の首都です。",
    "emoji 🚀🔥 and symbols ∑∫√ ≠ ≤",
    "numbers 3.14159 2718 1e-9 -42 0x1F",
    "line one\nline two\n\ttabbed line three",
    "punctuation!!! ??? ... --- ;;; ''' \"\"\"",
    "https://example.com/path?query=1&b=2#frag",
    "def f(x):\n    return x * 2  # code",
    short_mid_words,
    mid_words,
    long_words,
    "short",
    "a slightly longer sentence about databases, storage and retrieval systems",
    " ".join(["repeat"] * 300),
]


def fixture_path(name: str) -> pathlib.Path:
    data = pathlib.Path(__file__).resolve().parent.parent / "tests" / "data"
    return data / ("embedding_reference.npz" if name == DEFAULT_MODEL else f"embedding_reference_{name}.npz")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    spec = model_spec(name)
    model = SentenceTransformer(spec.model_id, revision=spec.revision, device="cpu")
    assert model.max_seq_length == spec.max_seq_length, (model.max_seq_length, spec.max_seq_length)
    # Normalised: the ONNX embedder always returns unit vectors (a model
    # without a Normalize layer differs only in length, not direction).
    vectors = model.encode(TEXTS, normalize_embeddings=True, batch_size=8)
    tokens = [len(model.tokenizer(t, truncation=False)["input_ids"]) for t in TEXTS]
    out = fixture_path(name)
    meta = {
        "model": name,
        "model_id": spec.model_id,
        "model_revision": spec.revision,
        "max_seq_length": model.max_seq_length,
        "sentence_transformers": sentence_transformers.__version__,
        "torch": torch.__version__,
        "untruncated_token_counts": tokens,
    }
    np.savez_compressed(out, vectors=np.asarray(vectors, dtype=np.float32), texts=json.dumps(TEXTS), meta=json.dumps(meta))
    print(f"wrote {out} ({len(TEXTS)} texts)", json.dumps(meta))


if __name__ == "__main__":
    main()
