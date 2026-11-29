"""Re-ranking search results with a cross-encoder, on ONNX Runtime.

An embedding model reads the query and each document apart, and compares
their vectors; a cross-encoder reads the two together and judges how well
the document answers the query. That's much better at ranking, and much
too slow to run over a whole index, so a search finds candidates the usual
way and the cross-encoder re-orders the best of them.

Reproduces sentence-transformers' CrossEncoder for the pinned model
(checked against its scores in tests/test_rerank.py): the query and
passage are tokenized as a pair, truncated longest-first to the model's
window, and the classifier's one logit is the score. It's reported as a
relevance from 0 to 1 (the logit's sigmoid), which orders results the same.
"""

import os
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from tokenizers import Tokenizer

from vectorstore.embedding import ModelUnavailableError


@dataclass(frozen=True)
class RerankerSpec:
    name: str
    model_id: str
    revision: str
    max_seq_length: int
    languages: str


RERANKERS = {
    spec.name: spec
    for spec in (
        RerankerSpec(
            "ms-marco-MiniLM-L6-v2",
            "cross-encoder/ms-marco-MiniLM-L6-v2",
            "233902d25c440f23af6f7d6e94d2946bac0bee0a",
            512,
            "English",
        ),
    )
}
DEFAULT_RERANKER = "ms-marco-MiniLM-L6-v2"
# Search results re-ranked when a search asks for it: the top this many (or
# top_k, if more) are scored by the cross-encoder. Each costs ~4 ms at 60
# tokens on a laptop CPU, ~20 ms at 260: S3VAH_RERANK_CANDIDATES trades
# latency for how deep re-ranking looks.
RERANK_CANDIDATES = 50
MAX_RERANK_CANDIDATES = 1000


def rerank_candidates_from_env() -> int:
    raw = os.environ.get("S3VAH_RERANK_CANDIDATES", "").strip()
    if not raw:
        return RERANK_CANDIDATES
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"S3VAH_RERANK_CANDIDATES must be a number, not {raw!r}") from None
    if not 1 <= value <= MAX_RERANK_CANDIDATES:
        raise ValueError(f"S3VAH_RERANK_CANDIDATES must be from 1 to {MAX_RERANK_CANDIDATES}")
    return value


def reranker_spec(name: str) -> RerankerSpec:
    spec = RERANKERS.get(name)
    if spec is None:
        raise ValueError(f"unknown reranker {name!r}; available: {', '.join(RERANKERS)}")
    return spec


class OnnxReranker:
    """Scores (query, passage) pairs. Thread-safe, like OnnxEmbedder."""

    def __init__(self, model_path: str, tokenizer_path: str, max_seq_length: int = 512, batch_size: int = 16,
                 threads: int | None = None, name: str = DEFAULT_RERANKER):
        self.name = name
        tok = Tokenizer.from_file(tokenizer_path)
        tok.enable_truncation(max_length=max_seq_length, strategy="longest_first")
        tok.enable_padding(pad_id=tok.token_to_id("[PAD]"), pad_token="[PAD]")
        self._tok = tok
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self._input_names = {i.name for i in self._session.get_inputs()}
        self._batch_size = batch_size

    @classmethod
    def from_hub(cls, name: str = DEFAULT_RERANKER, **kwargs) -> "OnnxReranker":
        """Download (or reuse from the Hugging Face cache) reranker `name`'s
        pinned files. S3VAH_EMBED_THREADS caps its threads too."""
        spec = reranker_spec(name)
        if "threads" not in kwargs and os.environ.get("S3VAH_EMBED_THREADS"):
            kwargs["threads"] = int(os.environ["S3VAH_EMBED_THREADS"])
        try:
            model = hf_hub_download(spec.model_id, "onnx/model.onnx", revision=spec.revision)
            tokenizer = hf_hub_download(spec.model_id, "tokenizer.json", revision=spec.revision)
        except LocalEntryNotFoundError:
            raise ModelUnavailableError(
                f"reranker {name!r} isn't downloaded, and downloading is off (HF_HUB_OFFLINE) or failed. "
                f"In Docker, build the image with --build-arg S3VAH_EXTRA_MODELS={name}"
            ) from None
        return cls(model, tokenizer, max_seq_length=spec.max_seq_length, name=name, **kwargs)

    def logits(self, query: str, passages: list[str]) -> np.ndarray:
        """The cross-encoder's raw score of each passage for `query`, as
        sentence-transformers' CrossEncoder.predict gives them."""
        out = np.empty(len(passages), dtype=np.float32)
        for start in range(0, len(passages), self._batch_size):
            batch = passages[start: start + self._batch_size]
            enc = self._tok.encode_batch([(query, p) for p in batch])
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            out[start: start + len(batch)] = self._session.run(None, feed)[0][:, 0]
        return out

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        """Relevance of each passage to `query`, from 0 to 1."""
        return 1.0 / (1.0 + np.exp(-self.logits(query, passages).astype(np.float64)))
