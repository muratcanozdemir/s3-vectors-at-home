"""Full-text (BM25) search over a changing set of documents, and Reciprocal
Rank Fusion of several rankings into one (hybrid search).

`TextIndex` indexes one text field: a text index's document text, or one
metadata key of an S3 Vectors index. Like the filter index, it is built
the first time a search needs it (one pass over the documents), then kept
up to date as documents change, so a field nobody searches costs nothing.

The analyzer is the same for every language: Unicode normalisation (NFKC)
and case folding, then words of letters and digits. Chinese, Japanese and
Korean characters, which aren't separated by spaces, are indexed as
overlapping pairs (bigrams). There's no stemming and there are no stop
words: "runs" doesn't match "run", and common words count for little
anyway, through BM25's inverse document frequency.
"""

import heapq
import math
import re
import unicodedata
from collections import Counter

# BM25's parameters, as Lucene and Elasticsearch default them.
BM25_K1 = 1.2
BM25_B = 0.75
# Reciprocal Rank Fusion: a document's fused score is the sum over the
# rankings it's in of 1 / (RRF_K + its rank there), rank counted from 1.
RRF_K = 60
# How far down each ranking hybrid search looks: the top max(top_k, this)
# of the vector search and of the full-text search are fused.
HYBRID_CANDIDATES = 100
# A token longer than this is cut to it (a URL or a hash isn't a word).
MAX_TOKEN_CHARS = 64

_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff"  # kana, CJK ideographs, Hangul
_TOKEN = re.compile(rf"[{_CJK}]+|(?:(?![{_CJK}])[^\W_])+")
_CJK_RUN = re.compile(rf"[{_CJK}]")
_ASCII_TOKEN = re.compile(r"[a-z0-9]+")


def analyze(text: str) -> list[str]:
    """The terms of `text`, in order, repeats kept (see the module docstring)."""
    if not text:
        return []
    if text.isascii():  # the common case, 3x faster: NFKC changes nothing, casefold is lower
        return [t if len(t) <= MAX_TOKEN_CHARS else t[:MAX_TOKEN_CHARS]
                for t in _ASCII_TOKEN.findall(text.lower())]
    out = []
    for tok in _TOKEN.findall(unicodedata.normalize("NFKC", text).casefold()):
        if _CJK_RUN.match(tok):
            if len(tok) == 1:
                out.append(tok)
            else:
                out.extend(tok[i: i + 2] for i in range(len(tok) - 1))
        else:
            out.append(tok[:MAX_TOKEN_CHARS])
    return out


def metadata_text(value) -> str:
    """The searchable text of a metadata value: a string, or a list's strings
    joined; anything else (numbers, booleans) has none."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(v for v in value if isinstance(v, str))
    return ""


class TextIndex:
    """BM25 over one field of a set of documents identified by int ids.

    The owner calls `add` and `remove` (with the text the document had) as
    documents change, and serialises all calls (it holds a lock).
    """

    __slots__ = ("_lengths", "_postings", "_total_length", "entries")

    def __init__(self):
        self._postings: dict[str, dict[int, int]] = {}  # term -> {doc: term frequency}
        self._lengths: dict[int, int] = {}  # doc -> its number of terms (docs with at least one)
        self._total_length = 0
        self.entries = 0  # (term, document) pairs, for memory estimates

    @property
    def documents(self) -> int:
        return len(self._lengths)

    def add(self, doc: int, text: str) -> None:
        terms = analyze(text)
        if not terms:
            return
        if doc in self._lengths:
            raise ValueError(f"document {doc} is already indexed; remove it first")
        self._lengths[doc] = len(terms)
        self._total_length += len(terms)
        counts = Counter(terms)
        self.entries += len(counts)
        postings = self._postings
        for term, tf in counts.items():
            p = postings.get(term)
            if p is None:
                postings[term] = {doc: tf}
            else:
                p[doc] = tf

    def remove(self, doc: int, text: str) -> None:
        """Remove `doc`, which was added with `text` (its terms say which
        postings to drop it from)."""
        length = self._lengths.pop(doc, None)
        if length is None:
            return
        self._total_length -= length
        postings = self._postings
        for term in set(analyze(text)):
            p = postings.get(term)
            if p is not None and p.pop(doc, None) is not None:
                self.entries -= 1
                if not p:
                    del postings[term]

    def scores(self, terms: list[str], allowed: set[int] | None = None) -> dict[int, float]:
        """{doc: BM25 score} of every document containing at least one of
        `terms` (and in `allowed`, if given). A term repeated in the query
        counts once."""
        n = len(self._lengths)
        if not n or not terms:
            return {}
        lengths = self._lengths
        # tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average length))
        k_base = BM25_K1 * (1.0 - BM25_B)
        k_per_length = BM25_K1 * BM25_B * n / self._total_length
        out: dict[int, float] = {}
        for term in dict.fromkeys(terms):
            p = self._postings.get(term)
            if not p:
                continue
            idf = math.log(1.0 + (n - len(p) + 0.5) / (len(p) + 0.5))
            if allowed is None:
                hits = p.items()
            elif len(allowed) < len(p):  # walk the smaller side
                hits = ((d, p[d]) for d in allowed if d in p)
            else:
                hits = ((d, tf) for d, tf in p.items() if d in allowed)
            for doc, tf in hits:
                out[doc] = out.get(doc, 0.0) + idf * tf * (BM25_K1 + 1.0) / (tf + k_base + k_per_length * lengths[doc])
        return out


def top(scores: dict[int, float], k: int) -> list[tuple[float, int]]:
    """The k highest [(score, doc)], highest first; ties broken by doc id."""
    return [(-s, d) for s, d in heapq.nsmallest(k, ((-s, d) for d, s in scores.items()))]


def fuse(rankings: list[list[int]], k: int) -> list[tuple[float, int]]:
    """Reciprocal Rank Fusion of `rankings` (each a list of doc ids, best
    first): the k best [(fused score, doc)], best first."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (RRF_K + rank)
    return top(fused, k)
