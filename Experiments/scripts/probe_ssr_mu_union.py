"""Time full-K μ-union plus exact MaxSim against exhaustive PostingSearch.exact.

The candidate set is every document with μ_{D,u}>0 on any positive query latent.
It does not apply the SSR++ top-4 cut or the 2000-document cap.
"""

import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from Experiments.src.ssr_benchmark_artifact import get_impacts, get_postings, open_array, read_json
from Experiments.src.ssr_posting_search import PostingSearch, top_ids

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "Experiments/cache/msmarco-benchmark-real-smoke-restored"
OUT = ROOT / "Experiments/results/ssr-mu-union-probe.json"
QUERY_LIMIT_S = 120
TOP_K = 10
SCORE_RTOL = 1e-5
SCORE_ATOL = 1e-5


def load_query(starts, indices, values, row, n_latents):
    begin, end = int(starts[row]), int(starts[row + 1])
    return SimpleNamespace(indices=np.array(indices[begin:end]),
                           values=np.array(values[begin:end]), n_latents=n_latents)


def timed(fn):
    clock = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - clock


def summarize(values):
    data = np.asarray(values, dtype=np.float64)
    return {"mean": float(data.mean()), "median": float(np.median(data)), "max": float(data.max())}


def placed_scores(n_docs, union, candidate_scores):
    placed = np.zeros(n_docs, dtype=np.float32)
    placed[union] = candidate_scores
    return placed


def rank_match(full, union, candidate_scores):
    placed = placed_scores(len(full), union, candidate_scores)
    exhaustive_ids = top_ids(full, TOP_K)
    candidate_ids = top_ids(placed, TOP_K)
    ids_match = np.array_equal(exhaustive_ids, candidate_ids)
    score_gap = np.max(np.abs(placed[exhaustive_ids] - full[exhaustive_ids])) if len(exhaustive_ids) else 0.0
    scores_match = bool(np.allclose(placed[exhaustive_ids], full[exhaustive_ids],
                                    rtol=SCORE_RTOL, atol=SCORE_ATOL))
    return ids_match, scores_match, float(score_gap)


def ndcg10(ranking, qrels):
    """Same graded nDCG@10 as Experiments.scripts.benchmark_ssr_msmarco.ndcg10."""
    def dcg(values):
        return sum((2 ** grade - 1) / np.log2(i + 2) for i, grade in enumerate(values[:10]))
    ideal = dcg(sorted(qrels.values(), reverse=True))
    return dcg([qrels.get(doc, 0) for doc in ranking]) / ideal if ideal else 0.0


def passage_ids(root, manifest):
    ids = []
    for name, count in manifest["shards"]:
        data = read_json(root / name / "shard.json")
        if len(data["ids"]) != count:
            raise ValueError(f"shard ID count mismatch: {name}")
        ids.extend(data["ids"])
    if len(ids) != manifest["n_docs"] or len(set(ids)) != manifest["n_docs"]:
        raise ValueError("invalid native passage ID mapping")
    return ids


def open_index(root):
    manifest = read_json(root / "manifest.json")
    if manifest.get("layout") != "ssr-tok-four-arm-v1" or not isinstance(manifest.get("n_docs"), int):
        raise ValueError(f"{root} is not an SSR-tok four-arm bundle")
    global_dir = root / "global"
    postings = get_postings(global_dir, "full")
    impacts = get_impacts(global_dir)
    if int(postings.offsets[-1]) != manifest["n_postings"] or len(impacts.docs) != manifest["n_impacts"]:
        raise ValueError(f"{root} posting or impact geometry does not match its manifest")
    query_dir = root / "queries"
    starts = open_array(query_dir, "starts")
    indices = open_array(query_dir, "indices")
    values = open_array(query_dir, "forward_values")
    n_queries = len(manifest["queries"])
    if starts.shape != (n_queries + 1,):
        raise ValueError(f"{root} query row count does not match the manifest")
    search = PostingSearch(postings, manifest["n_docs"], manifest["max_tokens"], impacts)
    queries = [load_query(starts, indices, values, i, manifest["n_latents"]) for i in range(n_queries)]
    return manifest, search, queries


def measure(search, queries, native_ids, qrels, query_ids, query_limit_s):
    warmup = queries[0]
    search.exact(warmup, search.mu_union(warmup))
    search.exact(warmup)
    rows = []
    partial = False
    for i, query in enumerate(queries):
        union, mu_s = timed(lambda q=query: search.mu_union(q))
        if mu_s > query_limit_s:
            partial = True
            break
        candidate_scores, exact_s = timed(lambda q=query, docs=union: search.exact(q, docs))
        if exact_s > query_limit_s:
            partial = True
            break
        full, exhaustive_s = timed(lambda q=query: search.exact(q))
        if exhaustive_s > query_limit_s:
            partial = True
            break
        positive = np.flatnonzero(full > 0).astype(np.int32)
        ids_match, scores_match, score_gap = rank_match(full, union, candidate_scores)
        placed = placed_scores(search.n_docs, union, candidate_scores)
        exhaustive_top = top_ids(full, TOP_K)
        union_top = top_ids(placed, TOP_K)
        grades = qrels[query_ids[i]]
        rows.append({
            "query_index": i,
            "union": int(len(union)),
            "union_over_n_docs": float(len(union) / search.n_docs),
            "mu_pass_ms": mu_s * 1e3,
            "exact_on_candidates_ms": exact_s * 1e3,
            "two_step_ms": (mu_s + exact_s) * 1e3,
            "exhaustive_ms": exhaustive_s * 1e3,
            "union_equals_positive": bool(np.array_equal(union, positive)),
            "top10_ids_match": bool(ids_match),
            "top10_scores_match": bool(scores_match),
            "max_abs_top10_score_gap": score_gap,
            "exhaustive_ndcg10": ndcg10([native_ids[slot] for slot in exhaustive_top], grades),
            "union_ndcg10": ndcg10([native_ids[slot] for slot in union_top], grades),
        })
        if i == 0 or (i + 1) % 25 == 0:
            print(f"scored {i + 1}/{len(queries)} queries", flush=True)
    return rows, partial


def report(manifest, rows, partial, index, output):
    n = len(rows)
    fractions = [row["union_over_n_docs"] for row in rows]
    counts = [row["union"] for row in rows]

    def mean(key):
        return float(np.mean([row[key] for row in rows])) if n else None

    def percentile(key, q):
        return float(np.percentile([row[key] for row in rows], q)) if n else None

    payload = {
        "index": str(index),
        "n_docs": int(manifest["n_docs"]),
        "n_queries_in_index": len(manifest["queries"]),
        "n_queries_timed": n,
        "warmup_excluded": 1,
        "partial": partial,
        "union_count": summarize(counts) if n else None,
        "union_over_n_docs": summarize(fractions) if n else None,
        "mu_pass_ms_mean": mean("mu_pass_ms"),
        "exact_on_candidates_ms_mean": mean("exact_on_candidates_ms"),
        "two_step_ms_mean": mean("two_step_ms"),
        "exhaustive_ms_mean": mean("exhaustive_ms"),
        "exhaustive_ndcg10": {"mean": mean("exhaustive_ndcg10"), "p50": percentile("exhaustive_ndcg10", 50)},
        "union_ndcg10": {"mean": mean("union_ndcg10"), "p50": percentile("union_ndcg10", 50)},
        "union_equals_positive_score_docs": all(row["union_equals_positive"] for row in rows) if n else None,
        "top10_ids_match": all(row["top10_ids_match"] for row in rows) if n else None,
        "top10_scores_match": all(row["top10_scores_match"] for row in rows) if n else None,
        "rankings_matched": all(row["top10_ids_match"] and row["top10_scores_match"] for row in rows) if n else None,
        "score_tolerance": {"rtol": SCORE_RTOL, "atol": SCORE_ATOL},
        "max_abs_top10_score_gap": max(row["max_abs_top10_score_gap"] for row in rows) if n else None,
        "per_query": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--query-limit-s", type=float, default=QUERY_LIMIT_S)
    args = parser.parse_args(argv)
    manifest, search, queries = open_index(args.index)
    native_ids = passage_ids(args.index, manifest)
    qrels = manifest["selection"]["qrels"]
    rows, partial = measure(search, queries, native_ids, qrels, manifest["queries"], args.query_limit_s)
    payload = report(manifest, rows, partial, args.index, args.output)
    print(json.dumps({k: payload[k] for k in (
        "n_docs", "n_queries_timed", "union_count", "union_over_n_docs",
        "mu_pass_ms_mean", "exact_on_candidates_ms_mean", "two_step_ms_mean",
        "exhaustive_ms_mean", "exhaustive_ndcg10", "union_ndcg10",
        "union_equals_positive_score_docs", "rankings_matched", "partial")}, indent=2))


if __name__ == "__main__":
    main()
