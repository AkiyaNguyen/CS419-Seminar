"""Adapters around the pinned SSR release; no replacement scoring implementations."""

from contextlib import nullcontext
from unittest.mock import patch

import numpy as np

from . import ssr_benchmark_artifact as disk


class ShardedCorpus:
    """Access native forward rows and native chunk indexes without rebuilding on search."""

    def __init__(self, shards, n_latents, n_docs):
        self.n_docs = n_docs
        self.shards = {}
        self.starts = []
        self.candidates = None
        start = 0
        for path, count in shards:
            self.starts.append(start)
            self.shards[start] = (count, disk.read_rows(path, n_latents),
                                  disk.to_native(disk.get_postings(path, "full"), count))
            start += count
        self.starts = np.array(self.starts)

    def __len__(self):
        return self.n_docs

    def __getitem__(self, key):
        if isinstance(key, slice):
            count, row, index = self.shards[key.start]
            assert (key.stop - key.start, key.step) == (count, None)
            return Chunk(count, row, index)
        if self.candidates is not None:
            self.candidates.append(key)
        start = self.starts[np.searchsorted(self.starts, key, side="right") - 1]
        return self.shards[start][1](key - start)


class Chunk:
    def __init__(self, count, row, index):
        self.count, self.row, self.index = count, row, index

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return self.row(index)


def sparse_cache(query, corpus, ids, chunk_size, k, *, capture_candidates=True):
    from ssr.retrieval import retriever as release
    from ssr.retrieval.sparse_repr import prune_sparse_rows

    cfg = release.RetrieverConfig(corpus_chunk_size=chunk_size)
    retriever = release.SparseMaxSimRetriever(cfg)
    candidates = [] if capture_candidates else None
    corpus.candidates = candidates
    try:
        # Only supply the existing chunk index; candidate selection, global
        # merging, native tie rules and the sparse.mm rank all remain upstream.
        with patch.object(release, "build_chunk_index", lambda c, **_: c.index):
            results, = retriever.retrieve(
                query_sparse=[prune_sparse_rows(query, cfg.prune_topk)], query_sparse_fine=[query],
                corpus_sparse=corpus, corpus_ids=ids, top_k=k, device="cpu", show_progress=False)
    finally:
        corpus.candidates = None
    return results, np.asarray(candidates, dtype=np.int32) if capture_candidates else None


def e2e_index(query, index, ids, pool, k, *, capture_candidates=True):
    from ssr.retrieval import index_pruning
    from ssr.retrieval.exact_retriever import ExactSparseMaxSimRetriever
    from ssr.retrieval.retriever import RetrieverConfig

    cfg = RetrieverConfig(mode="exact", index_two_phase=True, two_phase_pool_size=pool,
                          score_backend="index", index_accum_device="cpu", index_then_gpu=False,
                          latent_reorder_mode="none")
    retriever = ExactSparseMaxSimRetriever(cfg)
    captured = []
    capture = index_pruning.build_doc_to_slot_from_candidates

    def record(*args, **kwargs):
        doc_ids, slots = capture(*args, **kwargs)
        captured.append(doc_ids)
        return doc_ids, slots

    observe_pool = capture_candidates and 0 < pool < len(ids)
    context = patch.object(index_pruning, "build_doc_to_slot_from_candidates", record) if observe_pool else nullcontext()
    with context:
        result, = retriever.retrieve_from_e2e_index(
            queries=[query], index=index, latent_remap=np.arange(index.n_latents, dtype=np.int32),
            corpus_ids=ids, top_k=k, score_device="cpu", show_progress=False)
    if not capture_candidates:
        candidates = None
    elif not observe_pool:
        candidates = np.arange(len(ids), dtype=np.int32)  # upstream no-prune fallback
    else:
        candidates = captured[0] if captured else np.empty(0, dtype=np.int32)
    return result, candidates
