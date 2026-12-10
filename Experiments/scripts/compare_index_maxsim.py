"""Compare SSR index scores with exact token MaxSim on a fixed case and on NFCorpus.

The index arm calls ``exact_maxsim_via_index`` (max of each latent product per
query token and document). The exact arm is ColBERT MaxSim: sum the shared
latents on one document token, then take the max over document tokens.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

REPO_ROOT = Path(__file__).resolve().parents[2]
SSR_ROOT = REPO_ROOT / "external" / "SSR"
if str(SSR_ROOT) not in sys.path:
    sys.path.insert(0, str(SSR_ROOT))

from ssr.retrieval.exact_retriever import verify_exact_equals_torch  # noqa: E402
from ssr.retrieval.inverted_index import (  # noqa: E402
    build_chunk_index,
    exact_maxsim_via_index,
)
from ssr.retrieval.maxsim import (  # noqa: E402
    maxsim_pair,
    maxsim_query_vs_documents,
)
from ssr.retrieval.metrics import RetrievalMetrics, compute_retrieval_metrics  # noqa: E402
from ssr.retrieval.mteb_io import load_mteb_split  # noqa: E402
from ssr.retrieval.sparse_repr import SparseTokenEmbeddings  # noqa: E402

N_LATENTS = 16
ATOL = 1e-4
SAE_CONFIG_KEYS = {
    "in_features",
    "n_latents",
    "topk",
    "auxk",
    "normalize",
    "dead_threshold",
    "token_scope",
    "cls_token_id",
}


def _pack(rows: list[list[tuple[int, float]]], n_latents: int = N_LATENTS) -> SparseTokenEmbeddings:
    width = max(len(row) for row in rows)
    indices = np.full((len(rows), width), -1, dtype=np.int32)
    values = np.zeros((len(rows), width), dtype=np.float32)
    for token_i, row in enumerate(rows):
        for slot, (latent, value) in enumerate(row):
            indices[token_i, slot] = latent
            values[token_i, slot] = value
    return SparseTokenEmbeddings(indices=indices, values=values, n_latents=n_latents)


def _index_score(query: SparseTokenEmbeddings, document: SparseTokenEmbeddings, *, use_vectorized: bool) -> float:
    index = build_chunk_index([document], n_latents=query.n_latents, block_size=512)
    doc_ids, scores = exact_maxsim_via_index(
        query,
        index,
        top_docs=0,
        use_vectorized=use_vectorized,
        index_accum_device="cpu",
    )
    if doc_ids.size == 0:
        return 0.0
    return float(scores[int(np.where(doc_ids == 0)[0][0])])


def run_cpu_smoke() -> list[str]:
    """Four hand-built documents. Index score, exact pair score, then pool rerank.

    The 0.7 / 0.4 overlap is checked again before the other documents are scored.
    Expected scores use one query token with latents (0, 0.8) and (1, 0.6):

    doc 0, one token (0.5, 0.5): index 0.4, exact 0.7
    doc 1, latent 0 = 0.6: both 0.48
    doc 2, latent 1 = 0.5: both 0.30
    doc 3, tokens (0, 0.25) and (1, 0.25): both 0.20

    Index top-1 is doc 1. Exact top-1 is doc 0. Reranking the index top-2 by the
    exact score restores doc 0. A second query with those latents on separate
    tokens scores 0.7 on both paths against doc 0.
    """
    query = _pack([[(0, 0.8), (1, 0.6)]])
    overlap = _pack([[(0, 0.5), (1, 0.5)]])
    pair = maxsim_pair(query, overlap)
    index_score = _index_score(query, overlap, use_vectorized=True)
    if abs(pair - 0.7) > ATOL or abs(index_score - 0.4) > ATOL:
        raise SystemExit(
            f"smoke gate failed before the small corpus: pair={pair} index={index_score}"
        )

    docs = [
        overlap,
        _pack([[(0, 0.6)]]),
        _pack([[(1, 0.5)]]),
        _pack([[(0, 0.25)], [(1, 0.25)]]),
    ]
    expected_index = np.array([0.4, 0.48, 0.3, 0.2], dtype=np.float32)
    expected_exact = np.array([0.7, 0.48, 0.3, 0.2], dtype=np.float32)
    index = build_chunk_index(docs, n_latents=query.n_latents, block_size=512)
    index_scores = index_score_vector(query, index, len(docs))
    pair_scores = np.asarray([maxsim_pair(query, doc) for doc in docs], dtype=np.float32)
    batch_scores = maxsim_query_vs_documents(query, docs, device="cpu")
    if not np.allclose(index_scores, expected_index, atol=ATOL):
        raise SystemExit(f"index_score_vector={index_scores.tolist()} expected {expected_index.tolist()}")
    if not np.allclose(pair_scores, expected_exact, atol=ATOL):
        raise SystemExit(f"maxsim_pair={pair_scores.tolist()} expected {expected_exact.tolist()}")
    if not np.allclose(batch_scores, pair_scores, atol=ATOL):
        raise SystemExit(
            f"maxsim_query_vs_documents={batch_scores.tolist()} vs pair={pair_scores.tolist()}"
        )

    pool2 = _pool_order(index_scores, batch_scores, 2)
    pool1 = _pool_order(index_scores, batch_scores, 1)
    if pool2.tolist() != [0, 1]:
        raise SystemExit(f"index top-2 then exact rerank = {pool2.tolist()}, expected [0, 1]")
    if pool1.tolist() != [1]:
        raise SystemExit(f"index top-1 then exact rerank = {pool1.tolist()}, expected [1]")

    split_query = _pack([[(0, 0.8)], [(1, 0.6)]])
    split_index = float(index_score_vector(split_query, index, len(docs))[0])
    split_pair = maxsim_pair(split_query, docs[0])
    split_batch = float(maxsim_query_vs_documents(split_query, docs[:1], device="cpu")[0])
    if abs(split_index - 0.7) > ATOL or abs(split_pair - 0.7) > ATOL or abs(split_batch - 0.7) > ATOL:
        raise SystemExit(
            f"split query tokens diverged: index={split_index} pair={split_pair} batch={split_batch}"
        )

    return [
        (
            "gate again: "
            f"S_pair={pair:.4f} S_index={index_score:.4f}"
        ),
        (
            "four docs index="
            + " ".join(f"{value:.4f}" for value in index_scores)
            + " exact="
            + " ".join(f"{value:.4f}" for value in pair_scores)
        ),
        f"index top-2 then exact rerank={pool2.tolist()} index top-1 then exact rerank={pool1.tolist()}",
        f"split query tokens on doc 0: S_pair={split_pair:.4f} S_index={split_index:.4f}",
    ]


def run_synthetic() -> list[str]:
    """Fixed sparse vectors. Overlap must score 0.7 exact and 0.4 on the index."""
    lines: list[str] = []
    query = _pack([[(0, 0.8), (1, 0.6)]])
    overlap_doc = _pack([[(0, 0.5), (1, 0.5)]])
    single_query = _pack([[(0, 0.8)]])
    single_doc = _pack([[(0, 0.5)]])

    pair = maxsim_pair(query, overlap_doc)
    if abs(pair - 0.7) > ATOL:
        raise SystemExit(f"maxsim_pair overlap = {pair}, expected 0.7")

    for use_vectorized in (False, True):
        index_score = _index_score(query, overlap_doc, use_vectorized=use_vectorized)
        if abs(index_score - 0.4) > ATOL:
            raise SystemExit(
                f"exact_maxsim_via_index overlap use_vectorized={use_vectorized} "
                f"= {index_score}, expected 0.4"
            )
        same = verify_exact_equals_torch(
            query,
            [overlap_doc],
            n_latents=N_LATENTS,
            block_size=512,
        )
        if same:
            raise SystemExit(
                f"verify_exact_equals_torch returned True on the two-latent overlap "
                f"(use_vectorized path inside that helper is the default)"
            )
        lines.append(
            f"overlap use_vectorized={use_vectorized}: S_pair={pair:.4f} S_index={index_score:.4f}"
        )

    single_pair = maxsim_pair(single_query, single_doc)
    single_index = _index_score(single_query, single_doc, use_vectorized=True)
    if abs(single_pair - single_index) > ATOL or abs(single_pair - 0.4) > ATOL:
        raise SystemExit(
            f"single-latent scores diverged: pair={single_pair} index={single_index}"
        )
    if not verify_exact_equals_torch(
        single_query, [single_doc], n_latents=N_LATENTS, block_size=512
    ):
        raise SystemExit("verify_exact_equals_torch returned False on the single-latent case")
    lines.append(f"single latent: S_pair={single_pair:.4f} S_index={single_index:.4f}")
    return lines


def _default_cache_dir() -> Path:
    drive = Path("/content/drive/MyDrive")
    if drive.is_dir():
        return drive / "IR_Seminar" / "ssr_nfcorpus"
    return REPO_ROOT / "Experiments" / "cache" / "ssr_nfcorpus"


def _patch_checkpoint(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    modules_path = dst / "modules.json"
    modules = json.loads(modules_path.read_text(encoding="utf-8"))
    rewritten = False
    for item in modules:
        type_name = str(item.get("type", ""))
        if type_name.endswith("SparseAutoencoder") and type_name != "ssr.sparse_autoencoder.SparseAutoencoder":
            item["type"] = "ssr.sparse_autoencoder.SparseAutoencoder"
            rewritten = True
    if not rewritten and not any(
        item.get("type") == "ssr.sparse_autoencoder.SparseAutoencoder" for item in modules
    ):
        raise SystemExit(f"No SparseAutoencoder module in {modules_path}")
    modules_path.write_text(json.dumps(modules, indent=2), encoding="utf-8")

    patched_sae = False
    for config_path in dst.rglob("config.json"):
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "in_features" not in payload or "topk" not in payload:
            continue
        payload.pop("center_inputs", None)
        payload.pop("l2_normalize_inputs", None)
        payload["token_scope"] = "non-cls"
        cleaned = {key: payload[key] for key in SAE_CONFIG_KEYS if key in payload}
        config_path.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
        patched_sae = True
    if not patched_sae:
        raise SystemExit(f"No SAE config.json with in_features under {dst}")


def prepare_checkpoint(cache_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    raw_root = cache_dir / "hf" / "Y-Research-Group-SSR"
    snapshot_download(
        "Y-Research-Group/SSR",
        allow_patterns=["SSR-tok/**"],
        local_dir=str(raw_root),
    )
    src = raw_root / "SSR-tok"
    if not (src / "modules.json").is_file():
        raise SystemExit(f"SSR-tok download missing modules.json: {src}")
    patched = cache_dir / "SSR-tok-patched"
    stamp = patched / ".patch_stamp"
    stamp_text = "token_scope=non-cls;drop=center_inputs,l2_normalize_inputs"
    if stamp.is_file() and stamp.read_text(encoding="utf-8") == stamp_text:
        return patched
    _patch_checkpoint(src, patched)
    stamp.write_text(stamp_text, encoding="utf-8")
    return patched


def prepare_nfcorpus(data_dir: Path) -> None:
    split = load_ready(data_dir)
    if split is not None:
        return
    from prepare_mteb_eval import organize_mteb_dataset

    organize_mteb_dataset(
        slug="nfcorpus",
        task_name="NFCorpus",
        out_dir=data_dir,
        splits=["test"],
    )


def load_ready(data_dir: Path):
    try:
        return load_mteb_split(data_dir, "nfcorpus", "test")
    except FileNotFoundError:
        return None


def _save_sparse(path: Path, rows: list[SparseTokenEmbeddings]) -> None:
    max_tokens = max(row.n_tokens for row in rows)
    width = max(row.k for row in rows)
    n_latents = int(rows[0].n_latents)
    indices = np.full((len(rows), max_tokens, width), -1, dtype=np.int32)
    values = np.zeros((len(rows), max_tokens, width), dtype=np.float32)
    lengths = np.zeros(len(rows), dtype=np.int32)
    for i, row in enumerate(rows):
        n_tok = row.n_tokens
        lengths[i] = n_tok
        indices[i, :n_tok, : row.k] = row.indices
        values[i, :n_tok, : row.k] = row.values
    np.savez_compressed(
        path,
        indices=indices,
        values=values,
        lengths=lengths,
        n_latents=np.int32(n_latents),
    )


def _load_sparse(path: Path) -> list[SparseTokenEmbeddings]:
    payload = np.load(path)
    indices = payload["indices"]
    values = payload["values"]
    lengths = payload["lengths"]
    n_latents = int(payload["n_latents"])
    rows: list[SparseTokenEmbeddings] = []
    for i, n_tok in enumerate(lengths.tolist()):
        rows.append(
            SparseTokenEmbeddings(
                indices=np.ascontiguousarray(indices[i, :n_tok]),
                values=np.ascontiguousarray(values[i, :n_tok]),
                n_latents=n_latents,
            )
        )
    return rows


def encode_split(model, split, device: str, cache_dir: Path) -> tuple[list, list]:
    from ssr.retrieval.retriever import RetrieverConfig, SparseMaxSimRetriever

    query_path = cache_dir / "nfcorpus_queries.npz"
    corpus_path = cache_dir / "nfcorpus_corpus.npz"
    if query_path.is_file() and corpus_path.is_file():
        return _load_sparse(query_path), _load_sparse(corpus_path)

    n_latents = int(model.sae_module.n_latents)
    retriever = SparseMaxSimRetriever(RetrieverConfig(encode_batch_size=4))
    queries = retriever.encode_queries(
        model,
        split.query_texts,
        n_latents=n_latents,
        device=device,
        cls_encoder=None,
    )
    corpus = retriever.encode_corpus(
        model,
        split.corpus_texts,
        n_latents=n_latents,
        device=device,
        cls_encoder=None,
    )
    _save_sparse(query_path, queries)
    _save_sparse(corpus_path, corpus)
    return queries, corpus


def index_score_vector(query: SparseTokenEmbeddings, index, n_docs: int) -> np.ndarray:
    doc_ids, scores = exact_maxsim_via_index(
        query,
        index,
        top_docs=0,
        use_vectorized=True,
        index_two_phase=False,
        index_accum_device="cpu",
    )
    out = np.zeros(n_docs, dtype=np.float32)
    if doc_ids.size:
        out[doc_ids.astype(np.int64)] = scores
    return out


@njit(parallel=True, cache=False)
def _exact_maxsim_query(
    doc_idx: np.ndarray,
    token_idx: np.ndarray,
    values: np.ndarray,
    offsets: np.ndarray,
    latent_row: np.ndarray,
    q_indices: np.ndarray,
    q_values: np.ndarray,
    max_tokens: int,
    scores: np.ndarray,
) -> None:
    """Merge each query token's latent lists and max the per-token sums."""
    n_qt = q_indices.shape[0]
    width = q_indices.shape[1]
    n_docs = scores.shape[0]
    partial = np.zeros((n_qt, n_docs), dtype=np.float32)
    for qt in prange(n_qt):
        acc = np.zeros(max_tokens, dtype=np.float32)
        stamp = np.zeros(max_tokens, dtype=np.int32)
        touched = np.empty(max_tokens, dtype=np.int32)
        ptrs = np.empty(width, dtype=np.int64)
        ends = np.empty(width, dtype=np.int64)
        weights = np.empty(width, dtype=np.float32)
        n_active = 0
        for slot in range(width):
            latent = int(q_indices[qt, slot])
            weight = np.float32(q_values[qt, slot])
            if latent < 0 or weight == 0.0 or latent >= latent_row.shape[0]:
                continue
            row = int(latent_row[latent])
            if row < 0:
                continue
            start = int(offsets[row])
            end = int(offsets[row + 1])
            if end <= start:
                continue
            ptrs[n_active] = start
            ends[n_active] = end
            weights[n_active] = weight
            n_active += 1
        if n_active == 0:
            continue
        generation = 1
        current_doc = -1
        n_touched = 0
        while True:
            best_doc = 2147483647
            pending = False
            for lane in range(n_active):
                ptr = ptrs[lane]
                if ptr < ends[lane]:
                    pending = True
                    doc = int(doc_idx[ptr])
                    if doc < best_doc:
                        best_doc = doc
            if not pending:
                break
            if current_doc != best_doc:
                if current_doc >= 0:
                    best = np.float32(0.0)
                    for touch_i in range(n_touched):
                        tok = touched[touch_i]
                        value = acc[tok]
                        if value > best:
                            best = value
                    partial[qt, current_doc] = best
                    n_touched = 0
                    generation += 1
                current_doc = best_doc
            for lane in range(n_active):
                ptr = ptrs[lane]
                end = ends[lane]
                weight = weights[lane]
                while ptr < end and int(doc_idx[ptr]) == best_doc:
                    tok = int(token_idx[ptr])
                    contrib = np.float32(values[ptr]) * weight
                    if stamp[tok] != generation:
                        stamp[tok] = generation
                        touched[n_touched] = tok
                        n_touched += 1
                        acc[tok] = contrib
                    else:
                        acc[tok] += contrib
                    ptr += 1
                ptrs[lane] = ptr
        if current_doc >= 0:
            best = np.float32(0.0)
            for touch_i in range(n_touched):
                value = acc[touched[touch_i]]
                if value > best:
                    best = value
            partial[qt, current_doc] = best
    for doc in range(n_docs):
        total = np.float32(0.0)
        for qt in range(n_qt):
            total += partial[qt, doc]
        scores[doc] = total


def exact_maxsim_from_index(
    query: SparseTokenEmbeddings,
    index,
    n_docs: int,
    max_tokens: int,
) -> np.ndarray:
    """Exact token MaxSim from postings sorted by document.

    Each query token opens its active latent lists. Those lists are already
    ordered by ``doc_idx``. While the current document stays the same, products
    add into that document token. When the document changes, the max of those
    token sums is kept and the buffer is dropped.
    """
    scores = np.zeros(n_docs, dtype=np.float32)
    if n_docs == 0 or max_tokens <= 0 or query.n_tokens == 0:
        return scores
    compact = index.compact
    latent_row = index.latent_row_index
    if latent_row is None:
        latent_row = np.full(int(index.n_latents), -1, dtype=np.int32)
        if compact.latent_ids.size:
            latent_row[compact.latent_ids] = np.arange(compact.latent_ids.shape[0], dtype=np.int32)
    _exact_maxsim_query(
        np.ascontiguousarray(compact.doc_idx),
        np.ascontiguousarray(compact.token_idx),
        np.ascontiguousarray(compact.values),
        np.ascontiguousarray(compact.offsets),
        np.ascontiguousarray(latent_row),
        np.ascontiguousarray(query.indices, dtype=np.int32),
        np.ascontiguousarray(query.values, dtype=np.float32),
        int(max_tokens),
        scores,
    )
    return scores


def exact_scores_from_postings(query: SparseTokenEmbeddings, index, n_docs: int, max_tokens: int) -> np.ndarray:
    """Sum latent products on the same document token, then max over tokens."""
    compact = index.compact
    buffer = np.zeros((n_docs, max_tokens), dtype=np.float32)
    total = np.zeros(n_docs, dtype=np.float32)
    for token_i in range(query.n_tokens):
        buffer.fill(0.0)
        hit = False
        for slot in range(query.k):
            latent = int(query.indices[token_i, slot])
            if latent < 0:
                continue
            weight = np.float32(query.values[token_i, slot])
            if weight == 0.0:
                continue
            latent_i = compact.latent_index(latent)
            if latent_i < 0:
                continue
            start = int(compact.offsets[latent_i])
            end = int(compact.offsets[latent_i + 1])
            if end <= start:
                continue
            docs = compact.doc_idx[start:end]
            tokens = compact.token_idx[start:end].astype(np.int64, copy=False)
            np.add.at(buffer, (docs, tokens), compact.values[start:end] * weight)
            hit = True
        if hit:
            total += buffer.max(axis=1)
    return total


def _check_posting_exact(queries, corpus, index, max_tokens: int, n_pairs: int = 20) -> None:
    rng = np.random.default_rng(0)
    q_ids = rng.integers(0, len(queries), size=min(4, len(queries)))
    checked = 0
    for q_i in q_ids:
        doc_ids = rng.choice(len(corpus), size=min(5, len(corpus)), replace=False)
        posting_scores = exact_scores_from_postings(queries[q_i], index, len(corpus), max_tokens)
        streaming_scores = exact_maxsim_from_index(
            queries[q_i], index, len(corpus), max_tokens
        )
        for doc_i in doc_ids:
            pair = maxsim_pair(queries[q_i], corpus[int(doc_i)])
            if abs(pair - float(streaming_scores[int(doc_i)])) > ATOL:
                raise SystemExit(
                    f"posting merge diverged from maxsim_pair at query {q_i} doc {doc_i}: "
                    f"{streaming_scores[int(doc_i)]} vs {pair}"
                )
            if abs(pair - float(posting_scores[int(doc_i)])) > ATOL:
                raise SystemExit(
                    f"posting exact diverged from maxsim_pair at query {q_i} doc {doc_i}: "
                    f"{posting_scores[int(doc_i)]} vs {pair}"
                )
            checked += 1
            if checked >= n_pairs:
                return


def top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, int(scores.shape[0]))
    if k <= 0:
        return np.array([], dtype=np.int64)
    picked = np.argpartition(-scores, k - 1)[:k]
    return picked[np.argsort(-scores[picked])].astype(np.int64)


def _ranked(corpus_ids: list[str], order: np.ndarray, scores: np.ndarray, depth: int = 100):
    return [(corpus_ids[int(i)], float(scores[int(i)])) for i in order[:depth]]


def _pool_order(index_scores: np.ndarray, exact_scores: np.ndarray, pool: int) -> np.ndarray:
    chosen = top_indices(index_scores, pool)
    return chosen[np.argsort(-exact_scores[chosen])]


def summarize_rank(index_scores: np.ndarray, exact_scores: np.ndarray) -> dict[str, float]:
    index_top = top_indices(index_scores, 10)
    exact_top = top_indices(exact_scores, 10)
    overlap = len(set(index_top.tolist()) & set(exact_top.tolist())) / 10.0
    gaps = exact_scores[exact_top] - index_scores[exact_top]
    return {
        "top1_changed": float(int(index_top[0]) != int(exact_top[0])),
        "top10_recall": float(overlap),
        "gap_mean": float(gaps.mean()),
        "gap_max": float(gaps.max()),
        "gap_rate": float(np.mean(gaps > ATOL)),
    }


def score_nfcorpus(queries, corpus, corpus_ids, query_ids, relevant, device: str, index=None) -> dict:
    n_docs = len(corpus)
    n_latents = int(corpus[0].n_latents)
    max_tokens = max(row.n_tokens for row in corpus)
    if index is None:
        index = build_chunk_index(corpus, n_latents=n_latents, block_size=512)
    _check_posting_exact(queries, corpus, index, max_tokens)

    index_scores = np.zeros((len(queries), n_docs), dtype=np.float32)
    exact_scores = np.zeros((len(queries), n_docs), dtype=np.float32)

    _ = index_score_vector(queries[0], index, n_docs)
    index_t0 = time.perf_counter()
    for q_i, query in enumerate(queries):
        index_scores[q_i] = index_score_vector(query, index, n_docs)
        if q_i == 0 or (q_i + 1) % 20 == 0 or q_i + 1 == len(queries):
            print(f"index {q_i + 1}/{len(queries)}", flush=True)
    index_seconds = time.perf_counter() - index_t0

    _ = exact_maxsim_from_index(queries[0], index, n_docs, max_tokens)
    exact_t0 = time.perf_counter()
    for q_i, query in enumerate(queries):
        exact_scores[q_i] = exact_maxsim_from_index(query, index, n_docs, max_tokens)
        if q_i == 0 or (q_i + 1) % 20 == 0 or q_i + 1 == len(queries):
            print(f"exact {q_i + 1}/{len(queries)}", flush=True)
    exact_seconds = time.perf_counter() - exact_t0
    exact_backend = "posting token merge"

    metrics = RetrievalMetrics(ndcg_at_k=(10,))
    arms = {
        "index": [],
        "exact": [],
        "pool100": [],
        "pool1000": [],
    }
    rank_rows = []
    for q_i in range(len(queries)):
        idx_order = top_indices(index_scores[q_i], 100)
        exact_order = top_indices(exact_scores[q_i], 100)
        arms["index"].append(_ranked(corpus_ids, idx_order, index_scores[q_i]))
        arms["exact"].append(_ranked(corpus_ids, exact_order, exact_scores[q_i]))
        pool100 = _pool_order(index_scores[q_i], exact_scores[q_i], 100)
        pool1000 = _pool_order(index_scores[q_i], exact_scores[q_i], 1000)
        arms["pool100"].append(_ranked(corpus_ids, pool100, exact_scores[q_i]))
        arms["pool1000"].append(_ranked(corpus_ids, pool1000, exact_scores[q_i]))
        rank_rows.append(summarize_rank(index_scores[q_i], exact_scores[q_i]))

    ndcg = {}
    for name, ranked in arms.items():
        stats = compute_retrieval_metrics(
            query_ids=query_ids,
            ranked_results=ranked,
            relevant_docs=relevant,
            metrics=metrics,
        )
        ndcg[name] = float(stats["ndcg@10"])

    def _mean(key: str) -> float:
        return float(np.mean([row[key] for row in rank_rows]))

    return {
        "n_queries": len(queries),
        "n_docs": n_docs,
        "ndcg": ndcg,
        "top1_changed": _mean("top1_changed"),
        "top10_recall": _mean("top10_recall"),
        "gap_mean": _mean("gap_mean"),
        "gap_max": float(max(row["gap_max"] for row in rank_rows)),
        "gap_rate": _mean("gap_rate"),
        "index_ms": 1000.0 * index_seconds / max(len(queries), 1),
        "posting_exact_ms": 1000.0 * exact_seconds / max(len(queries), 1),
        "exact_backend": exact_backend,
    }


def _gpu_name(device: str) -> str:
    if not str(device).startswith("cuda"):
        return "cpu"
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    return torch.cuda.get_device_name(0)


def write_report(
    path: Path,
    synthetic_lines: list[str],
    model_note: str,
    device_name: str,
    stats: dict | None,
    smoke_lines: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Index score vs exact MaxSim",
        "",
        (
            "Local check only. The SSR-tok checkpoint was not downloaded."
            if stats is None
            else "Checkpoint: `Y-Research-Group/SSR` `SSR-tok`, patched `token_scope=non-cls`."
        ),
        "Qrels are binary (`rel > 0`), the same definition as `load_qrels_tsv`.",
        "This is not the BEIR average 52.9 from the paper. No CLS SAE.",
        "",
        "## Fixed vectors",
        "",
    ]
    lines.extend(f"- {line}" for line in synthetic_lines)
    lines.append("")
    if smoke_lines:
        lines.extend(["## CPU smoke", ""])
        lines.extend(f"- {line}" for line in smoke_lines)
        lines.append("")
    if stats is None:
        lines.append("NFCorpus was not run. This file has no nDCG.")
    else:
        ndcg = stats["ndcg"]
        lines.extend(
            [
                "## NFCorpus test",
                "",
                model_note,
                f"Device recorded for the exact library timing: {device_name}.",
                "Index scores use the CPU accumulator inside `exact_maxsim_via_index`.",
                f"Queries: {stats['n_queries']}. Documents: {stats['n_docs']}.",
                f"Exact scores used for nDCG: {stats['exact_backend']}.",
                "",
                f"- nDCG@10 index: {ndcg['index']:.4f}",
                f"- nDCG@10 exact: {ndcg['exact']:.4f}",
                f"- nDCG@10 index top-100 then exact: {ndcg['pool100']:.4f}",
                f"- nDCG@10 index top-1000 then exact: {ndcg['pool1000']:.4f}",
                f"- Queries whose top-1 id changes: {stats['top1_changed']:.4f}",
                f"- Mean recall of exact top-10 inside index top-10: {stats['top10_recall']:.4f}",
                f"- Mean S_pair - S_index on exact top-10: {stats['gap_mean']:.6f}",
                f"- Max S_pair - S_index on exact top-10: {stats['gap_max']:.6f}",
                f"- Fraction of those pairs with gap > {ATOL}: {stats['gap_rate']:.4f}",
                f"- Index latency: {stats['index_ms']:.2f} ms/query over all queries",
                (
                    f"- Posting exact latency: {stats['posting_exact_ms']:.2f} ms/query "
                    "over all queries"
                ),
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")
    if stats is not None:
        stats_path = path.with_suffix(".json")
        payload = dict(stats)
        payload["model_note"] = model_note
        payload["device_name"] = device_name
        payload["synthetic"] = synthetic_lines
        stats_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def publish_embeddings(cache_dir: Path, dest: Path) -> None:
    """Copy the encoded NFCorpus codes so a later notebook can skip the encoder."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("nfcorpus_queries.npz", "nfcorpus_corpus.npz"):
        src = cache_dir / name
        if not src.is_file():
            raise SystemExit(f"missing embedding cache: {src}")
        shutil.copy2(src, dest / name)
    print(f"embeddings: {dest}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("synthetic", "smoke", "encode", "all"), default="all")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--publish-dir", type=Path, default=None)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument(
        "--results",
        type=Path,
        default=REPO_ROOT / "Experiments" / "results" / "index_vs_pair_maxsim.md",
    )
    args = parser.parse_args()

    synthetic_lines = run_synthetic()
    print("\n".join(synthetic_lines))
    if args.stage in ("synthetic", "smoke"):
        smoke_lines = run_cpu_smoke() if args.stage == "smoke" else None
        if smoke_lines:
            print("\n".join(smoke_lines))
            print("smoke PASS")
        write_report(
            args.results,
            synthetic_lines,
            "",
            "cpu" if smoke_lines else "not run",
            None,
            smoke_lines=smoke_lines,
        )
        return

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.index_dir is not None:
        from nfcorpus_index import load_scoring_inputs

        queries, corpus, index, corpus_ids, query_ids, relevant, model_note = load_scoring_inputs(
            args.index_dir
        )
        stats = score_nfcorpus(
            queries,
            corpus,
            corpus_ids,
            query_ids,
            relevant,
            device,
            index=index,
        )
        device_name = _gpu_name(device)
        write_report(args.results, synthetic_lines, model_note, device_name, stats)
        print(args.results)
        return

    cache_dir = (args.cache_dir or _default_cache_dir()).resolve()
    data_dir = (args.data_dir or (cache_dir / "mteb")).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    if str(SSR_ROOT) not in sys.path:
        sys.path.insert(0, str(SSR_ROOT))
    sys.path.insert(0, str(SSR_ROOT))

    prepare_nfcorpus(data_dir)
    split = load_mteb_split(data_dir, "nfcorpus", "test")
    model_dir = prepare_checkpoint(cache_dir)

    from ssr.retrieval.eval_mteb import load_ssr

    model = load_ssr(model_dir, device)
    model_note = (
        f"Lengths from the checkpoint: query {model.query_length}, "
        f"document {model.document_length}, query expansion {model.do_query_expansion}, "
        f"SAE token_scope {model.sae_module.token_scope}, topk {model.sae_module.topk}, "
        f"n_latents {model.sae_module.n_latents}."
    )
    print(model_note)
    queries, corpus = encode_split(model, split, device, cache_dir)
    if args.publish_dir is not None:
        publish_embeddings(cache_dir, args.publish_dir.resolve())
    if args.stage == "encode":
        return
    stats = score_nfcorpus(
        queries,
        corpus,
        split.corpus_ids,
        split.query_ids,
        split.relevant_docs,
        device,
    )
    device_name = _gpu_name(device)
    write_report(args.results, synthetic_lines, model_note, device_name, stats)
    print(args.results)


if __name__ == "__main__":
    main()
