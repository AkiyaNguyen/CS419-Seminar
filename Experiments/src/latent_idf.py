"""Paired, full-collection exact MaxSim on nonnegative SSR-tok codes."""

from dataclasses import dataclass
from time import perf_counter

from numba import njit
import numpy as np

from .ssr_posting_search import Postings, PostingSearch, top_ids


@dataclass(frozen=True)
class TokenCodes:
    indices: np.ndarray
    values: np.ndarray
    n_latents: int


def combine_postings(shards, sizes, n_latents):
    """Concatenate each latent's runs in ascending document order."""
    starts = np.r_[0, np.cumsum(sizes)]
    counts = np.zeros(n_latents, dtype=np.int64)
    for shard in shards:
        counts += np.diff(shard.offsets)
    offsets = np.r_[0, counts.cumsum()]
    docs = np.empty(offsets[-1], dtype=np.int32)
    tokens = np.empty(offsets[-1], dtype=np.int16)
    values = np.empty(offsets[-1], dtype=np.float32)
    cursor = offsets[:-1].copy()
    for shard, start in zip(shards, starts):
        _copy_runs(shard.offsets, shard.docs, shard.tokens, shard.values,
                   start, cursor, docs, tokens, values)
    return Postings(offsets, docs, tokens, values)


@njit(cache=True)
def _copy_runs(offsets, src_docs, src_tokens, src_values, start, cursor, docs, tokens, values):
    for latent in range(len(cursor)):
        target = cursor[latent]
        for i in range(offsets[latent], offsets[latent + 1]):
            docs[target] = src_docs[i] + start
            tokens[target] = src_tokens[i]
            values[target] = src_values[i]
            target += 1
        cursor[latent] = target


@njit(cache=True)
def _distinct_docs(offsets, docs):
    counts = np.zeros(len(offsets) - 1, dtype=np.int64)
    for latent in range(len(counts)):
        prev = -1
        for i in range(offsets[latent], offsets[latent + 1]):
            if docs[i] != prev:
                counts[latent] += 1
                prev = docs[i]
    return counts


def document_frequency(postings):
    """Count each (latent, document) once, irrespective of matching token count."""
    return _distinct_docs(postings.offsets, postings.docs)


def idf_weights(df, n_docs):
    if np.any((df < 0) | (df > n_docs)):
        raise ValueError("invalid corpus document frequency")
    return (1 + np.log((n_docs + 1) / (df + 1))).astype(np.float32)


def weight_query(query, weights):
    values = query.values.copy()
    active = values > 0
    values[active] *= weights[query.indices[active]]
    return TokenCodes(query.indices, values, query.n_latents)


def make_search(postings, n_docs, max_tokens):
    return PostingSearch(postings, n_docs, max_tokens, impacts=None)


def posting_work(postings, query):
    lids = query.indices[query.values > 0]
    return int(np.sum(postings.offsets[lids + 1] - postings.offsets[lids]))


def rank(scores, doc_ids, k):
    """Return external IDs with lexicographic agreement at the cutoff."""
    doc_ids = np.asarray(doc_ids)
    lexical = np.argsort(doc_ids, kind="stable")
    return doc_ids[lexical[top_ids(scores[lexical], k)]].tolist()


def query_metrics(ranking, qrels):
    discounts = 1 / np.log2(np.arange(2, 12))

    def ndcg(gains, ideal):
        def dcg(values):
            return float(np.dot(values, discounts[:len(values)]))

        denom = dcg(sorted(ideal, reverse=True)[:10])
        return dcg(gains) / denom if denom else 0.0

    found = [qrels.get(doc, 0) for doc in ranking[:10]]
    n_relevant = sum(rel > 0 for rel in qrels.values())
    return {
        "ndcg10": ndcg(found, qrels.values()),
        "binary_ndcg10": ndcg([rel > 0 for rel in found],
                              [rel > 0 for rel in qrels.values()]),
        "recall100": (sum(qrels.get(doc, 0) > 0 for doc in ranking[:100]) / n_relevant
                      if n_relevant else 0.0),
    }


def paired_summary(deltas, *, seed=42, n_boot=10_000):
    deltas = np.asarray(deltas, dtype=np.float64)
    draws = np.random.default_rng(seed).integers(len(deltas), size=(n_boot, len(deltas)))
    means = deltas[draws].mean(axis=1)
    return {"mean": float(deltas.mean()), "ci95": np.quantile(means, [.025, .975]).tolist(),
            "positive": int(np.count_nonzero(deltas > 0)), "tied": int(np.count_nonzero(deltas == 0)),
            "negative": int(np.count_nonzero(deltas < 0))}


def score_pairs(search, doc_ids, query_rows, weights, qrels, *, warmups=2):
    """Interleave scoring order; exclude query weighting, ranking and metrics from timing."""
    for _, query in query_rows[:warmups]:
        search.exact(query)
        search.exact(weight_query(query, weights))
    per_query = {}
    for i, (qid, query) in enumerate(query_rows):
        if i % 25 == 0:
            print(f"score query {i + 1}/{len(query_rows)}", flush=True)
        arms = [("base", query), ("idf", weight_query(query, weights))]
        paired = {}
        for arm, code in (arms if i % 2 == 0 else reversed(arms)):
            t = perf_counter()
            scores = search.exact(code)
            elapsed_ms = (perf_counter() - t) * 1000
            ranked = rank(scores, doc_ids, 100)
            paired[arm] = {**query_metrics(ranked, qrels[qid]),
                           "ms": elapsed_ms, "top10": ranked[:10]}
        paired["postings"] = posting_work(search.postings, query)
        per_query[qid] = paired
    return per_query


def summarize(per_query):
    queries = list(per_query.values())
    scores = {}
    for metric in ("ndcg10", "binary_ndcg10", "recall100"):
        base, idf = (np.array([row[arm][metric] for row in queries]) for arm in ("base", "idf"))
        scores[metric] = {"base": float(base.mean()), "idf": float(idf.mean()),
                          "delta": paired_summary(idf - base)}
    for arm in ("base", "idf"):
        times = [row[arm]["ms"] for row in queries]
        scores[f"{arm}_warm_ms"] = {"mean": float(np.mean(times)), "p50": float(np.median(times)),
                                    "p95": float(np.quantile(times, .95))}
    scores["mean_postings_per_query"] = float(np.mean([row["postings"] for row in queries]))
    return scores
