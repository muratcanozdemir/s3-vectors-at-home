"""Text embeddings with ONNX Runtime -- no PyTorch.

Reproduces sentence-transformers' all-MiniLM-L6-v2 pipeline exactly
(tokenize -> BERT -> mean pooling over real tokens -> L2 normalise), so
vectors match the ones earlier versions stored with sentence-transformers
(checked against reference vectors in tests/test_embedding.py). Compared
with sentence-transformers on PyTorch it starts ~9x faster, uses about half
the memory, embeds a query ~5x faster and a bulk upload ~25% faster, and
drops PyTorch (~700 MB) from the install.

The model files are pinned to an exact Hugging Face revision, so a change
upstream can't silently change the vectors.
"""

import os
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from tokenizers import Tokenizer


@dataclass(frozen=True)
class ModelSpec:
    """A text-embedding model the server can run: a sentence-transformers
    model whose pipeline is a Transformer plus mean pooling, with ONNX
    weights in its Hugging Face repo, pinned to an exact revision.
    `max_seq_length` is sentence-transformers' setting for it, and
    `pad_token` its tokenizer's padding token."""

    name: str
    model_id: str
    revision: str
    max_seq_length: int
    pad_token: str
    languages: str


# Models an index can be created with. Each is checked against reference
# vectors made by sentence-transformers (tests/test_embedding.py). Adding one
# means pinning its revision and generating its fixture
# (scripts/make_embedding_fixture.py).
MODELS = {
    spec.name: spec
    for spec in (
        ModelSpec(
            "all-MiniLM-L6-v2",
            "sentence-transformers/all-MiniLM-L6-v2",
            "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            # The repo's tokenizer.json defaults to truncating *and padding*
            # to 128 tokens; both are overridden to match sentence-transformers.
            256,
            "[PAD]",
            "English",
        ),
        ModelSpec(
            "paraphrase-multilingual-MiniLM-L12-v2",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
            128,
            "<pad>",
            "50+ languages",
        ),
    )
}
DEFAULT_MODEL = "all-MiniLM-L6-v2"
# The default model's, kept for callers of earlier versions.
MODEL_NAME = DEFAULT_MODEL
MODEL_ID = MODELS[DEFAULT_MODEL].model_id
MODEL_REVISION = MODELS[DEFAULT_MODEL].revision
MAX_SEQ_LENGTH = MODELS[DEFAULT_MODEL].max_seq_length


class ModelUnavailableError(RuntimeError):
    """The model's files aren't in the local Hugging Face cache and can't be
    downloaded (HF_HUB_OFFLINE=1, as in the Docker image, or no network)."""


def model_spec(name: str, models: dict | None = None):
    """The ModelSpec (or, for a configured remote model, RemoteModelSpec) of
    model `name` in `models` (default: the built-in MODELS)."""
    models = MODELS if models is None else models
    spec = models.get(name)
    if spec is None:
        raise ValueError(f"unknown embedding model {name!r}; available: {', '.join(models)}")
    return spec


def available_models(remote: str | None = None) -> dict:
    """{name: spec} of the built-in models plus the remote ones configured in
    `remote` (default: S3VAH_REMOTE_MODELS; see vectorstore.remote_embedding).
    Raises ValueError for a bad configuration, or a remote name that's taken."""
    from vectorstore.remote_embedding import parse_remote_models

    models = dict(MODELS)
    for spec in parse_remote_models(os.environ.get("S3VAH_REMOTE_MODELS") if remote is None else remote):
        if spec.name in models:
            raise ValueError(f"S3VAH_REMOTE_MODELS: {spec.name!r} is the name of a built-in model; pick another")
        models[spec.name] = spec
    return models


def default_model_from_env(models: dict) -> str:
    """The model new text indexes use: S3VAH_DEFAULT_MODEL, else all-MiniLM-L6-v2."""
    name = os.environ.get("S3VAH_DEFAULT_MODEL", "").strip() or DEFAULT_MODEL
    if name not in models:
        raise ValueError(f"S3VAH_DEFAULT_MODEL: unknown embedding model {name!r}; available: {', '.join(models)}")
    return name


def describe_model(spec) -> dict:
    """A model as GET /models lists it. A remote model's URL isn't shown."""
    from vectorstore.remote_embedding import RemoteModelSpec

    out = {"name": spec.name, "model_id": spec.model_id, "max_tokens": spec.max_seq_length,
           "languages": spec.languages}
    if isinstance(spec, RemoteModelSpec):
        out["provider"] = "remote"
        if spec.dimensions is not None:
            out["dimensions"] = spec.dimensions
    else:
        out["provider"] = "built-in"
        out["revision"] = spec.revision
    return out


def load_embedder(spec):
    """An embedder for `spec`: a built-in model on ONNX Runtime, or a remote one."""
    from vectorstore.remote_embedding import RemoteEmbedder, RemoteModelSpec

    if isinstance(spec, RemoteModelSpec):
        return RemoteEmbedder(spec)
    return OnnxEmbedder.from_hub(spec.name)
DEFAULT_BATCH_SIZE = 32
# Tokens consecutive chunks of a long text share (see `chunk_spans`).
DEFAULT_CHUNK_OVERLAP = 32


class OnnxEmbedder:
    """Drop-in for the subset of SentenceTransformer that VectorStore uses.

    Thread-safe: ONNX Runtime sessions and `tokenizers` encoders may be
    used from several threads at once (FastAPI runs sync endpoints on a
    thread pool).
    """

    def __init__(
        self,
        model_path: str,
        tokenizer_path: str,
        max_seq_length: int = MAX_SEQ_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
        threads: int | None = None,
        pad_token: str = "[PAD]",
        name: str = DEFAULT_MODEL,
    ):
        self.name = name
        tok = Tokenizer.from_file(tokenizer_path)
        tok.enable_truncation(max_length=max_seq_length)
        pad_id = tok.token_to_id(pad_token)
        if pad_id is None:
            raise ValueError(f"the tokenizer has no padding token {pad_token!r}")
        tok.enable_padding(pad_id=pad_id, pad_token=pad_token)  # pad to the batch's longest
        self._tok = tok
        # A second, untruncated tokenizer to measure and split long texts.
        self._splitter = Tokenizer.from_file(tokenizer_path)
        self._splitter.no_truncation()
        self._splitter.no_padding()
        # Room for the text in one model input, after [CLS] and [SEP].
        self._window = max_seq_length - 2
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads
        # Idle ORT threads would otherwise spin between calls, stealing CPU
        # from FAISS and request handling; costs nothing measurable per call.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self._input_names = {i.name for i in self._session.get_inputs()}
        self._batch_size = batch_size
        self._dim = int(self._session.get_outputs()[0].shape[-1])

    @classmethod
    def from_hub(cls, name: str = DEFAULT_MODEL, **kwargs) -> "OnnxEmbedder":
        """Download (or reuse from the Hugging Face cache) model `name`'s
        pinned files (see MODELS).

        S3VAH_EMBED_THREADS caps ONNX Runtime's threads per process; set it to
        roughly cores / workers when running several API workers.
        """
        spec = model_spec(name)
        if "threads" not in kwargs and os.environ.get("S3VAH_EMBED_THREADS"):
            kwargs["threads"] = int(os.environ["S3VAH_EMBED_THREADS"])
        try:
            model = hf_hub_download(spec.model_id, "onnx/model.onnx", revision=spec.revision)
            tokenizer = hf_hub_download(spec.model_id, "tokenizer.json", revision=spec.revision)
        except LocalEntryNotFoundError:
            raise ModelUnavailableError(
                f"embedding model {name!r} isn't downloaded, and downloading is off (HF_HUB_OFFLINE) or failed. "
                f"In Docker, build the image with --build-arg S3VAH_EXTRA_MODELS={name}"
            ) from None
        kwargs.setdefault("max_seq_length", spec.max_seq_length)
        return cls(model, tokenizer, pad_token=spec.pad_token, name=name, **kwargs)

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def chunk_spans(self, text: str, overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[tuple[int, int]]:
        """Character spans [start, end) of `text` that each fit the model's window.

        A text that fits is one span covering all of it. A longer one is cut
        into windows of up to max_seq_length - 2 tokens, each sharing about
        `overlap` tokens with the one before, and never splitting a word
        (unless one word alone is longer than a window).
        """
        enc = self._splitter.encode(text, add_special_tokens=False)
        n = len(enc.ids)
        if n <= self._window:
            return [(0, len(text))]
        offsets, words = enc.offsets, enc.word_ids
        overlap = max(0, min(overlap, self._window // 2))

        def word_start(i: int, floor: int) -> int:
            # Move i back to the first token of its word, but not to or below floor.
            while i > floor + 1 and words[i] is not None and words[i] == words[i - 1]:
                i -= 1
            return i

        spans, start = [], 0
        while True:
            end = min(start + self._window, n)
            if end < n:
                end = word_start(end, start)  # the next chunk starts the word instead
            spans.append((offsets[start][0], offsets[end - 1][1]))
            if end >= n:
                return spans
            start = max(word_start(end - overlap, start), start + 1)

    def encode(self, texts, normalize_embeddings: bool = True, batch_size: int | None = None) -> np.ndarray:
        """Embed `texts` -> float32 array of shape (len(texts), dim), in input order.

        Vectors are always unit length: like the sentence-transformers model
        (whose pipeline ends in a Normalize layer), normalising is part of the
        model. `normalize_embeddings` is accepted for compatibility.
        """
        texts = list(texts)
        out = np.empty((len(texts), self._dim), dtype=np.float32)
        if not texts:
            return out
        batch_size = batch_size or self._batch_size
        # Batch similar lengths together so little compute goes on padding.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(order), batch_size):
            idx = order[start: start + batch_size]
            out[idx] = self._encode_batch([texts[i] for i in idx])
        return out

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        encodings = self._tok.encode_batch(texts)
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
        hidden = self._session.run(["last_hidden_state"], feed)[0]
        # Mean over real tokens only (padding masked out), as
        # sentence-transformers' Pooling(mean) does, then L2-normalise.
        m = mask[..., None].astype(np.float32)
        pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled / np.clip(norms, 1e-12, None)
