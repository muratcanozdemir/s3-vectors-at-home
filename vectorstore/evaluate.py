"""Measuring search quality on your own data: `s3-vectors-cli eval`.

A *judgment* is a query and the documents that should come back for it:
{"query": "...", "relevant": ["doc-a", "doc-b"]}, or with graded relevance,
{"query": "...", "relevant": {"doc-a": 2, "doc-b": 1}} (higher is more
relevant; a list grades every document 1). A judgment may also have a
"filter". Each search configuration (index, mode, re-ranking) runs every
query, and is scored with the usual retrieval measures at k (top_k):

- recall@k: the share of the relevant documents found in the top k;
- MRR@k: 1 / the rank of the first relevant result (0 if none in the top k),
  averaged over queries;
- nDCG@k: the discounted cumulative gain of the ranking, divided by that of
  the best possible one, with gains 2^grade - 1.
"""

import json
import math
import time

from vectorstore.core import MAX_BATCH_QUERIES

MEASURES = ("recall", "mrr", "ndcg")


def load_judgments(lines) -> list[dict]:
    """Judgments from JSON Lines (an iterable of lines), validated: each
    [{"query", "relevant": {doc_id: grade}, "filter"}]. Blank lines are skipped."""
    judgments = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"line {n}: not valid JSON: {e}") from None
        if not isinstance(item, dict) or not isinstance(item.get("query"), str):
            raise ValueError(f"line {n}: expected an object with a \"query\" string")  # noqa: TRY004 -- the CLI reports ValueError
        relevant = item.get("relevant")
        if isinstance(relevant, list) and all(isinstance(d, str) for d in relevant):
            relevant = dict.fromkeys(relevant, 1)
        if not isinstance(relevant, dict) or not relevant or not all(
            isinstance(d, str) and isinstance(g, (int, float)) and not isinstance(g, bool) and g > 0
            for d, g in relevant.items()
        ):
            raise ValueError(f"line {n}: \"relevant\" must be a non-empty list of doc_ids, "
                             "or an object of doc_id: grade (a number above 0)")
        judgments.append({"query": item["query"], "relevant": relevant, "filter": item.get("filter")})
    if not judgments:
        raise ValueError("no judgments: expected one JSON object per line")
    return judgments


def recall(found: list[str], relevant: dict, k: int) -> float:
    return len(set(found[:k]) & relevant.keys()) / len(relevant)


def reciprocal_rank(found: list[str], relevant: dict, k: int) -> float:
    for rank, doc_id in enumerate(found[:k], 1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg(found: list[str], relevant: dict, k: int) -> float:
    def dcg(grades):
        return sum((2.0**g - 1) / math.log2(rank + 1) for rank, g in enumerate(grades, 1))

    ideal = dcg(sorted(relevant.values(), reverse=True)[:k])
    return dcg([relevant.get(d, 0) for d in found[:k]]) / ideal


def score(found: list[str], relevant: dict, k: int) -> dict:
    """{measure: value} of one ranking (doc_ids, best first)."""
    return {"recall": recall(found, relevant, k), "mrr": reciprocal_rank(found, relevant, k),
            "ndcg": ndcg(found, relevant, k)}


def evaluate(store, judgments: list[dict], index: str, top_k: int = 10, mode: str = "vector",
             rerank: bool = False, exact: bool = False) -> dict:
    """Run every judgment's query on `index` one way, and score the results:
    {"index", "mode", "rerank", "queries", "recall", "mrr", "ndcg" (means
    over the queries), "ms_per_query"}. Queries go in batches, as
    VectorStore.search_many takes them; the time includes embedding them."""
    totals = dict.fromkeys(MEASURES, 0.0)
    started = time.perf_counter()
    for start in range(0, len(judgments), MAX_BATCH_QUERIES):
        batch = judgments[start:start + MAX_BATCH_QUERIES]
        results = store.search_many([{"query": j["query"], "top_k": top_k, "filter": j["filter"], "mode": mode,
                                      "rerank": rerank, "exact": exact} for j in batch], index=index)
        for j, hits in zip(batch, results):
            for measure, value in score([h["doc_id"] for h in hits], j["relevant"], top_k).items():
                totals[measure] += value
    seconds = time.perf_counter() - started
    n = len(judgments)
    return {"index": index, "mode": mode, "rerank": bool(rerank), "queries": n,
            **{m: totals[m] / n for m in MEASURES}, "ms_per_query": 1000 * seconds / n}
