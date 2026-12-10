"""Compare exact MaxSim in SSR sparse, decoded, and pre-SAE spaces.

All three arms score the full NFCorpus collection. No inverted-index candidate
filter or SSR++ pruning is used. Sparse rows are the L2-normalized rows emitted
by the released SSR checkpoint. Decoded rows apply the checkpoint decoder to
those same normalized sparse rows. The pre-SAE arm uses the centered,
preprocessed vectors consumed by the SAE encoder and L2-normalizes each row.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SSR_ROOT = REPO_ROOT / "external" / "SSR"
ATOL = 1e-8


def l2_normalize_rows(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32)
    if rows.ndim != 2:
        raise ValueError(f"expected a 2D array, got {rows.shape}")
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.maximum(norms, 1e-12)


def as_score_rows(rows: np.ndarray) -> np.ndarray:
    return np.asarray(rows, dtype=np.float32)


def dense_maxsim_pair(query: np.ndarray, document: np.ndarray) -> float:
    query = np.asarray(query, dtype=np.float32)
    document = np.asarray(document, dtype=np.float32)
    if query.ndim != 2 or document.ndim != 2:
        raise ValueError("query and document must both be 2D")
    if query.shape[1] != document.shape[1]:
        raise ValueError(f"dimension mismatch: {query.shape} vs {document.shape}")
    if query.shape[0] == 0 or document.shape[0] == 0:
        return 0.0
    return float((query @ document.T).max(axis=1).sum())


def compact_sparse_maxsim_pair(
    query_indices: np.ndarray,
    query_values: np.ndarray,
    document_indices: np.ndarray,
    document_values: np.ndarray,
) -> float:
    if query_indices.shape != query_values.shape:
        raise ValueError("query index/value shapes differ")
    if document_indices.shape != document_values.shape:
        raise ValueError("document index/value shapes differ")
    total = 0.0
    for q_idx, q_val in zip(query_indices, query_values):
        best = 0.0
        q_map = {
            int(latent): float(value)
            for latent, value in zip(q_idx, q_val)
            if int(latent) >= 0 and abs(float(value)) > ATOL
        }
        for d_idx, d_val in zip(document_indices, document_values):
            score = sum(
                q_map.get(int(latent), 0.0) * float(value)
                for latent, value in zip(d_idx, d_val)
                if int(latent) >= 0
            )
            best = max(best, score)
        total += best
    return float(total)


def decode_compact_rows(
    indices: np.ndarray,
    values: np.ndarray,
    decoder_rows: np.ndarray,
    *,
    normalize: bool = True,
) -> np.ndarray:
    indices = np.asarray(indices)
    values = np.asarray(values, dtype=np.float32)
    decoder_rows = np.asarray(decoder_rows, dtype=np.float32)
    if indices.shape != values.shape:
        raise ValueError("index/value shapes differ")
    decoded = np.zeros((indices.shape[0], decoder_rows.shape[1]), dtype=np.float32)
    for row_i, (row_idx, row_val) in enumerate(zip(indices, values)):
        valid = row_idx >= 0
        if np.any(valid):
            decoded[row_i] = (
                row_val[valid, None] * decoder_rows[row_idx[valid].astype(np.int64)]
            ).sum(axis=0)
    return l2_normalize_rows(decoded) if normalize else decoded


def _dcg(relevances: Sequence[int], k: int) -> float:
    return sum(
        float(rel) / math.log2(rank + 2.0)
        for rank, rel in enumerate(relevances[:k])
        if rel > 0
    )


def compute_metrics(
    query_ids: Sequence[str],
    ranked_results: Sequence[Sequence[tuple[str, float]]],
    qrels: Mapping[str, Mapping[str, int]],
) -> dict[str, float]:
    """Return graded linear-gain nDCG plus binary MRR/recall cutoffs."""
    ndcg_graded: list[float] = []
    ndcg_binary: list[float] = []
    reciprocal_ranks: list[float] = []
    recalls_10: list[float] = []
    recalls_100: list[float] = []
    for query_id, hits in zip(query_ids, ranked_results):
        rels = qrels.get(query_id, {})
        ordered = sorted(hits, key=lambda item: item[1], reverse=True)
        observed_graded = [int(rels.get(doc_id, 0)) for doc_id, _ in ordered[:10]]
        ideal_graded = sorted((int(value) for value in rels.values() if value > 0), reverse=True)[:10]
        graded_idcg = _dcg(ideal_graded, 10)
        ndcg_graded.append(_dcg(observed_graded, 10) / graded_idcg if graded_idcg else 0.0)

        relevant = {doc_id for doc_id, value in rels.items() if value > 0}
        observed_binary = [1 if doc_id in relevant else 0 for doc_id, _ in ordered[:10]]
        binary_idcg = _dcg([1] * min(len(relevant), 10), 10)
        ndcg_binary.append(_dcg(observed_binary, 10) / binary_idcg if binary_idcg else 0.0)

        reciprocal = 0.0
        for rank, (doc_id, _) in enumerate(ordered[:10], start=1):
            if doc_id in relevant:
                reciprocal = 1.0 / rank
                break
        reciprocal_ranks.append(reciprocal)
        denom = max(len(relevant), 1)
        recalls_10.append(sum(doc_id in relevant for doc_id, _ in ordered[:10]) / denom)
        recalls_100.append(sum(doc_id in relevant for doc_id, _ in ordered[:100]) / denom)

    mean = lambda values: float(np.mean(values)) if values else 0.0
    return {
        "ndcg@10_graded": mean(ndcg_graded),
        "ndcg@10_binary": mean(ndcg_binary),
        "mrr@10": mean(reciprocal_ranks),
        "recall@10": mean(recalls_10),
        "recall@100": mean(recalls_100),
    }


def load_graded_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            query_id, _, document_id, relevance = line.rstrip("\n").split("\t")
            value = int(relevance)
            if value > 0:
                qrels.setdefault(query_id, {})[document_id] = value
    return qrels


def apply_limit(values: Sequence, limit: int):
    return values if limit <= 0 else values[:limit]


def _top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, int(scores.shape[0]))
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    chosen = np.argpartition(-scores, k - 1)[:k]
    return chosen[np.argsort(-scores[chosen], kind="stable")].astype(np.int64)


def _ranked(corpus_ids: Sequence[str], scores: np.ndarray, depth: int = 100):
    return [(corpus_ids[int(i)], float(scores[int(i)])) for i in _top_indices(scores, depth)]


def topk_overlap(left: set[int], right: set[int], *, depth: int) -> float:
    return len(left & right) / max(depth, 1)


def _capture_batch(model, texts: Sequence[str], *, is_query: bool, device: str):
    """Run one PyLate batch and capture the exact vectors entering the SAE."""
    import torch

    captures: list[dict[str, torch.Tensor]] = []

    def pre_hook(_module, args):
        features = args[0]
        captures.append(
            {
                key: value.detach().cpu()
                for key, value in features.items()
                if key in {"token_embeddings", "input_ids", "attention_mask", "sae_token_mask"}
                and isinstance(value, torch.Tensor)
            }
        )

    handle = model.sae_module.register_forward_pre_hook(pre_hook)
    try:
        sparse_output = model.encode(
            list(texts),
            batch_size=len(texts),
            is_query=is_query,
            show_progress_bar=False,
            convert_to_tensor=True,
            normalize_embeddings=True,
            device=device,
        )
    finally:
        handle.remove()
    if len(captures) != 1:
        raise RuntimeError(f"expected one SAE forward for one batch, captured {len(captures)}")
    if not isinstance(sparse_output, list):
        sparse_output = [sparse_output]

    sorted_indices = np.argsort([-model._text_length(text) for text in texts])
    restore = np.argsort(sorted_indices)
    capture = captures[0]
    sae = model.sae_module
    core = sae.sae
    decoder_rows = core.encoder.weight.detach().float().cpu().numpy()
    dense_sorted: list[np.ndarray] = []

    for batch_i in range(len(texts)):
        token_embeddings = capture["token_embeddings"][batch_i]
        input_ids = capture["input_ids"][batch_i]
        attention = capture.get("sae_token_mask", capture.get("attention_mask"))
        active = (
            attention[batch_i].bool()
            if attention is not None and attention.ndim == 2
            else attention.bool()
            if attention is not None
            else torch.ones(token_embeddings.shape[0], dtype=torch.bool)
        )
        if sae.token_scope != "all":
            cls_mask = input_ids.eq(int(sae.cls_token_id))
            active = active & (cls_mask if sae.token_scope == "cls" else ~cls_mask)
        if is_query:
            final_mask = (
                torch.ones_like(input_ids, dtype=torch.bool)
                if model.do_query_expansion
                else capture["attention_mask"][batch_i].bool()
            )
        else:
            final_mask = model.skiplist_mask(
                input_ids=input_ids.unsqueeze(0), skiplist=model.skiplist
            )[0] & capture["attention_mask"][batch_i].bool()
        selected = token_embeddings[active & final_mask]
        processed, _ = core.preprocess(selected.to(core.pre_bias.device))
        centered = processed - core.pre_bias
        dense_sorted.append(as_score_rows(l2_normalize_rows(centered.detach().float().cpu().numpy())))

    dense_input = [dense_sorted[int(i)] for i in restore]
    sparse_rows = []
    decoded_rows = []
    from ssr.retrieval.sparse_repr import dense_tokens_to_sparse

    for output in sparse_output:
        output_np = output.detach().float().cpu().numpy()
        output_np = output_np[np.linalg.norm(output_np, axis=1) > ATOL]
        compact = dense_tokens_to_sparse(
            output_np,
            n_latents=int(sae.n_latents),
            topk=int(sae.topk),
        )
        sparse_rows.append(compact)
        decoded_rows.append(
            as_score_rows(
                decode_compact_rows(
                    compact.indices,
                    compact.values,
                    decoder_rows,
                    normalize=True,
                )
            )
        )
    return sparse_rows, decoded_rows, dense_input


def encode_representations(
    model,
    texts: Sequence[str],
    *,
    is_query: bool,
    device: str,
    batch_size: int,
):
    sparse_rows, decoded_rows, input_rows = [], [], []
    label = "queries" if is_query else "documents"
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        sparse, decoded, dense_input = _capture_batch(
            model, batch, is_query=is_query, device=device
        )
        sparse_rows.extend(sparse)
        decoded_rows.extend(decoded)
        input_rows.extend(dense_input)
        if start == 0 or start + len(batch) == len(texts) or (start // batch_size + 1) % 25 == 0:
            print(f"encoded {label} {start + len(batch)}/{len(texts)}", flush=True)
    return sparse_rows, decoded_rows, input_rows


def dense_scores_torch(
    query: np.ndarray,
    documents: Sequence[np.ndarray],
    *,
    device: str,
    batch_size: int,
) -> np.ndarray:
    import torch

    scores = np.zeros(len(documents), dtype=np.float32)
    if len(query) == 0:
        return scores
    query_tensor = torch.as_tensor(query, dtype=torch.float32, device=device)
    for start in range(0, len(documents), batch_size):
        batch = documents[start : start + batch_size]
        max_tokens = max((len(document) for document in batch), default=0)
        if max_tokens == 0:
            continue
        padded = torch.zeros(
            (len(batch), max_tokens, query.shape[1]),
            dtype=torch.float32,
            device=device,
        )
        mask = torch.zeros((len(batch), max_tokens), dtype=torch.bool, device=device)
        for row, document in enumerate(batch):
            if len(document):
                length = len(document)
                padded[row, :length] = torch.as_tensor(
                    document, dtype=torch.float32, device=device
                )
                mask[row, :length] = True
        similarities = torch.einsum("qd,bld->bql", query_tensor, padded)
        similarities.masked_fill_(~mask[:, None, :], -torch.inf)
        batch_scores = similarities.max(dim=2).values.sum(dim=1)
        scores[start : start + len(batch)] = batch_scores.detach().cpu().numpy()
    return scores


def _support_diagnostics(query, documents, decoded_query, decoded_documents, decoded_top10):
    zero_pairs = 0
    total_pairs = 0
    overlap_sizes: list[int] = []
    for document_i in decoded_top10:
        document_i = int(document_i)
        if len(decoded_query) == 0 or len(decoded_documents[document_i]) == 0:
            continue
        winners = (decoded_query.astype(np.float32) @ decoded_documents[document_i].astype(np.float32).T).argmax(axis=1)
        document = documents[document_i]
        for query_token, document_token in enumerate(winners):
            q_support = set(int(x) for x in query.indices[query_token] if int(x) >= 0)
            d_support = set(int(x) for x in document.indices[int(document_token)] if int(x) >= 0)
            overlap = len(q_support & d_support)
            overlap_sizes.append(overlap)
            zero_pairs += int(overlap == 0)
            total_pairs += 1
    return zero_pairs, total_pairs, overlap_sizes


def score_full_corpus(
    queries,
    corpus,
    query_decoded,
    corpus_decoded,
    query_input,
    corpus_input,
    corpus_ids,
    *,
    device: str,
    dense_batch_size: int,
):
    from compare_index_maxsim import exact_scores_from_postings
    from ssr.retrieval.inverted_index import build_chunk_index

    rankings = {"sparse": [], "decoded": [], "sae_input": []}
    top10_ids = {name: [] for name in rankings}
    zero_pairs = total_pairs = 0
    overlap_sizes: list[int] = []
    sparse_index = build_chunk_index(
        corpus,
        n_latents=int(corpus[0].n_latents),
        block_size=512,
    )
    max_tokens = max(document.n_tokens for document in corpus)
    started = time.perf_counter()
    for query_i, query in enumerate(queries):
        sparse_scores = exact_scores_from_postings(
            query,
            sparse_index,
            len(corpus),
            max_tokens,
        )
        decoded_scores = dense_scores_torch(
            query_decoded[query_i],
            corpus_decoded,
            device=device,
            batch_size=dense_batch_size,
        )
        input_scores = dense_scores_torch(
            query_input[query_i],
            corpus_input,
            device=device,
            batch_size=dense_batch_size,
        )
        score_map = {
            "sparse": np.asarray(sparse_scores, dtype=np.float32),
            "decoded": decoded_scores,
            "sae_input": input_scores,
        }
        for name, scores in score_map.items():
            rankings[name].append(_ranked(corpus_ids, scores, 100))
            top10_ids[name].append(set(_top_indices(scores, 10).tolist()))
        z, n, overlaps = _support_diagnostics(
            query,
            corpus,
            query_decoded[query_i],
            corpus_decoded,
            _top_indices(decoded_scores, 10),
        )
        zero_pairs += z
        total_pairs += n
        overlap_sizes.extend(overlaps)
        if query_i == 0 or (query_i + 1) % 10 == 0 or query_i + 1 == len(queries):
            print(f"scored queries {query_i + 1}/{len(queries)}", flush=True)

    pairwise_overlap = {}
    overlap_depth = min(10, len(corpus))
    for left, right in (("sparse", "decoded"), ("decoded", "sae_input"), ("sparse", "sae_input")):
        pairwise_overlap[f"{left}_vs_{right}"] = float(
            np.mean(
                [
                    topk_overlap(left_ids, right_ids, depth=overlap_depth)
                    for left_ids, right_ids in zip(top10_ids[left], top10_ids[right])
                ]
            )
        )
    diagnostics = {
        "decoded_top10_winner_zero_sparse_overlap_rate": zero_pairs / max(total_pairs, 1),
        "decoded_top10_winner_mean_sparse_overlap": float(np.mean(overlap_sizes)) if overlap_sizes else 0.0,
        "decoded_top10_winner_pairs": total_pairs,
        "top10_overlap": pairwise_overlap,
        "score_seconds": time.perf_counter() - started,
    }
    return rankings, diagnostics


def run_synthetic_gate() -> dict[str, float]:
    decoder_rows = np.asarray(
        [[1.0, 0.0], [0.9, math.sqrt(0.19)]], dtype=np.float32
    )
    q_i = np.asarray([[0]], dtype=np.int32)
    q_v = np.asarray([[1.0]], dtype=np.float32)
    p_i = np.asarray([[1]], dtype=np.int32)
    p_v = np.asarray([[1.0]], dtype=np.float32)
    n_i = np.asarray([[0]], dtype=np.int32)
    n_v = np.asarray([[0.6]], dtype=np.float32)
    sparse_positive = compact_sparse_maxsim_pair(q_i, q_v, p_i, p_v)
    sparse_negative = compact_sparse_maxsim_pair(q_i, q_v, n_i, n_v)
    decoded_query = decode_compact_rows(q_i, q_v, decoder_rows, normalize=False)
    decoded_positive = dense_maxsim_pair(
        decoded_query, decode_compact_rows(p_i, p_v, decoder_rows, normalize=False)
    )
    decoded_negative = dense_maxsim_pair(
        decoded_query, decode_compact_rows(n_i, n_v, decoder_rows, normalize=False)
    )
    if not (
        sparse_positive < sparse_negative
        and decoded_positive > decoded_negative
        and math.isclose(decoded_positive, 0.9, rel_tol=1e-6)
    ):
        raise SystemExit("synthetic decoder-geometry gate failed")
    return {
        "sparse_positive": sparse_positive,
        "sparse_negative": sparse_negative,
        "decoded_positive": decoded_positive,
        "decoded_negative": decoded_negative,
    }


def write_report(
    path: Path,
    *,
    model_note: str,
    metrics: Mapping[str, Mapping[str, float]],
    diagnostics: Mapping[str, object],
    synthetic: Mapping[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Exact MaxSim across SSR representations",
        "",
        model_note,
        "All arms score the full NFCorpus corpus; no candidate filter or SSR++ is used.",
        "Graded nDCG uses the original integer qrels with linear gain `rel/log2(rank+1)`.",
        "MRR and recall treat every qrel with `rel > 0` as relevant.",
        "",
        "## Retrieval metrics",
        "",
    ]
    for name in ("sparse", "decoded", "sae_input"):
        row = metrics[name]
        lines.extend(
            [
                f"### {name}",
                f"- graded nDCG@10: {row['ndcg@10_graded']:.4f}",
                f"- binary nDCG@10: {row['ndcg@10_binary']:.4f}",
                f"- MRR@10: {row['mrr@10']:.4f}",
                f"- Recall@10: {row['recall@10']:.4f}",
                f"- Recall@100: {row['recall@100']:.4f}",
                "",
            ]
        )
    lines.extend(
        [
            "## Sparse-overlap diagnostics",
            "",
            f"- decoded-top-10 winning token pairs: {diagnostics['decoded_top10_winner_pairs']}",
            (
                "- zero sparse-support overlap rate among decoded-top-10 winners: "
                f"{diagnostics['decoded_top10_winner_zero_sparse_overlap_rate']:.4f}"
            ),
            (
                "- mean shared neurons among decoded-top-10 winners: "
                f"{diagnostics['decoded_top10_winner_mean_sparse_overlap']:.4f}"
            ),
        ]
    )
    for pair, value in diagnostics["top10_overlap"].items():
        lines.append(f"- mean top-10 overlap {pair}: {value:.4f}")
    lines.extend(
        [
            f"- full scoring time: {diagnostics['score_seconds']:.1f} seconds",
            "",
            "## Synthetic gate",
            "",
            f"- sparse positive / negative: {synthetic['sparse_positive']:.4f} / {synthetic['sparse_negative']:.4f}",
            f"- decoded positive / negative: {synthetic['decoded_positive']:.4f} / {synthetic['decoded_negative']:.4f}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    payload = {
        "model_note": model_note,
        "metrics": metrics,
        "diagnostics": diagnostics,
        "synthetic": synthetic,
    }
    path.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "all"), default="all")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--encode-batch-size", type=int, default=8)
    parser.add_argument("--dense-batch-size", type=int, default=64)
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--max-docs", type=int, default=0)
    parser.add_argument(
        "--results",
        type=Path,
        default=REPO_ROOT / "Experiments" / "results" / "representation_maxsim_nfcorpus.md",
    )
    args = parser.parse_args()
    synthetic = run_synthetic_gate()
    print("synthetic gate PASS", synthetic)
    if args.stage == "smoke":
        return

    import torch

    if str(SSR_ROOT) not in sys.path:
        sys.path.insert(0, str(SSR_ROOT))
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from compare_index_maxsim import (
        _default_cache_dir,
        prepare_checkpoint,
        prepare_nfcorpus,
    )
    from ssr.retrieval.eval_mteb import load_ssr
    from ssr.retrieval.mteb_io import load_mteb_split

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = (args.cache_dir or _default_cache_dir()).resolve()
    data_dir = (args.data_dir or cache_dir / "mteb").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    prepare_nfcorpus(data_dir)
    split = load_mteb_split(data_dir, "nfcorpus", "test")
    query_ids = apply_limit(split.query_ids, args.max_queries)
    query_texts = apply_limit(split.query_texts, args.max_queries)
    corpus_ids = apply_limit(split.corpus_ids, args.max_docs)
    corpus_texts = apply_limit(split.corpus_texts, args.max_docs)
    model_dir = prepare_checkpoint(cache_dir)
    model = load_ssr(model_dir, device)
    if model.sae_module.token_scope != "non-cls":
        raise SystemExit(f"expected token_scope=non-cls, got {model.sae_module.token_scope}")

    query_sparse, query_decoded, query_input = encode_representations(
        model,
        query_texts,
        is_query=True,
        device=device,
        batch_size=args.encode_batch_size,
    )
    corpus_sparse, corpus_decoded, corpus_input = encode_representations(
        model,
        corpus_texts,
        is_query=False,
        device=device,
        batch_size=args.encode_batch_size,
    )
    rankings, diagnostics = score_full_corpus(
        query_sparse,
        corpus_sparse,
        query_decoded,
        corpus_decoded,
        query_input,
        corpus_input,
        corpus_ids,
        device=device,
        dense_batch_size=args.dense_batch_size,
    )
    qrels_path = data_dir / "nfcorpus" / "qrels" / "test.tsv"
    graded_qrels = load_graded_qrels(qrels_path)
    metrics = {
        name: compute_metrics(query_ids, ranked, graded_qrels)
        for name, ranked in rankings.items()
    }
    model_note = (
        "Checkpoint `Y-Research-Group/SSR/SSR-tok`; "
        f"topk={model.sae_module.topk}, n_latents={model.sae_module.n_latents}, "
        f"normalize={model.sae_module.normalize}, query_length={model.query_length}, "
        f"document_length={model.document_length}, device={device}."
    )
    write_report(
        args.results,
        model_note=model_note,
        metrics=metrics,
        diagnostics=diagnostics,
        synthetic=synthetic,
    )
    print(json.dumps({"metrics": metrics, "diagnostics": diagnostics}, indent=2))
    print(f"report: {args.results}")


if __name__ == "__main__":
    main()
