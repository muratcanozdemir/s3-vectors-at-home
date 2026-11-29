"""Regenerate tests/data/rerank_reference.npz: scores from sentence-transformers'
CrossEncoder (PyTorch) for the pinned reranker, which the ONNX reranker must
reproduce (tests/test_rerank.py). Regenerate when the pinned revision changes.

    uv run --with sentence-transformers==6.0.0 --with "torch==2.*" --index https://download.pytorch.org/whl/cpu \
      --index-strategy unsafe-best-match python scripts/make_rerank_fixture.py
"""

import json
import pathlib

import numpy as np
import sentence_transformers
import torch
from sentence_transformers import CrossEncoder

from vectorstore.rerank import DEFAULT_RERANKER, reranker_spec

LONG = " ".join(f"sentence {i} about storage engines and indexes." for i in range(200))  # far past 512 tokens
PAIRS = [
    ("how do vector databases work", "A vector database stores embeddings and finds the nearest ones to a query."),
    ("how do vector databases work", "Bananas are rich in potassium and easy to carry."),
    ("capital of france", "Paris is the capital and largest city of France."),
    ("capital of france", "Berlin is the capital of Germany."),
    ("capital of france", ""),
    ("", "Paris is the capital and largest city of France."),
    ("what is HNSW", "Hierarchical navigable small world graphs are used for approximate nearest neighbour search."),
    ("what is HNSW", LONG),
    ("LONG QUERY " * 300, "a short passage"),
    ("Äpfel im Herbst", "Äpfel und Birnen schmecken im Herbst am besten."),
    ("東京", "東京は日本の首都です。"),
    ("emoji 🚀", "rocket emoji 🚀 and fire 🔥"),
    ("numbers 3.14159", "pi is about 3.14159"),
    ("code: def f(x)", "def f(x):\n    return x * 2"),
]


def main():
    spec = reranker_spec(DEFAULT_RERANKER)
    model = CrossEncoder(spec.model_id, revision=spec.revision, device="cpu", max_length=spec.max_seq_length)
    logits = model.predict(PAIRS, batch_size=4, activation_fn=torch.nn.Identity(), convert_to_numpy=True)
    out = pathlib.Path(__file__).resolve().parent.parent / "tests" / "data" / "rerank_reference.npz"
    meta = {"model": spec.name, "model_id": spec.model_id, "model_revision": spec.revision,
            "max_seq_length": spec.max_seq_length, "sentence_transformers": sentence_transformers.__version__,
            "torch": torch.__version__}
    np.savez_compressed(out, logits=np.asarray(logits, dtype=np.float32).reshape(-1), pairs=json.dumps(PAIRS),
                        meta=json.dumps(meta))
    print(f"wrote {out} ({len(PAIRS)} pairs)", json.dumps(meta))


if __name__ == "__main__":
    main()
