"""Parity and defect probes for CPU SSR at 423d617 on the shared artifact.

Preflight true e2e two-phase runs (0 < pool < n_docs): upstream
build_maxsim_work_from_plan addresses coarse offsets through the *full* index's
latent_row_index. Missing coarse rows can alias later rows or raise IndexError.
Compare sorted compact latent IDs outside timing; flag incompatible raw runs.
Empty-range alignment preserves top-8 posting masks, but is not raw parity.

The CPU stamp cache keys doc totals by (query_tokens, scan_size). The work
builder or candidate-range filter can leave no work, so
accumulate_maxsim_from_plan exits without clearing a reused total. This leaks
across e2e queries and between equal-sized sparse-cache chunks in one query.
Keep raw outputs flagged; scratch reset is a separate, untimed diagnostic,
not a native rerank or a fix for the within-query sparse-cache case.
"""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from Experiments.scripts import benchmark_ssr_msmarco as bench
from Experiments.src import ssr_benchmark_artifact as disk
from Experiments.src import ssr_released_arms as released


N_LATENTS = 24
CHUNK_DOCS = 3
IDS = ["501", "7", "912", "63", "601", "80", "12"]


def _embedding(*tokens):
    from ssr.retrieval.sparse_repr import SparseTokenEmbeddings

    indices = np.full((len(tokens), 12), -1, dtype=np.int32)
    values = np.zeros_like(indices, dtype=np.float32)
    for token, entries in enumerate(tokens):
        for slot, (latent, value) in enumerate(entries):
            indices[token, slot] = latent
            values[token, slot] = value
    return SparseTokenEmbeddings(indices, values, N_LATENTS)


def _fixture():
    # Latent 9 misses query top-8. Latent 0 misses doc 912's top-8 only.
    query = _embedding([(0, .75), (1, .625), (2, .5625), (3, .5), (4, .4375),
                        (5, .375), (6, .3125), (7, .25), (9, .1875)])
    documents = [
        _embedding([(0, .625), (1, .625)], [(7, .25)]),
        _embedding([(0, 1.)]),
        _embedding([(0, .5), *[(j, .75) for j in range(10, 18)]]),
        _embedding([(9, 1.)]),
        _embedding([(1, .5), (9, 2.)]),
        _embedding(),
        _embedding([(0, .625), (1, .625)]),
    ]
    return query, documents


def _cli_config(backend, *overrides):
    from ssr.retrieval import eval_mteb

    score_backend = "cpu" if backend == "sparse-cache" else "index"
    args = eval_mteb.parse_args([
        "--variant", "ssr++", "--corpus-backend", backend, "--score-device", score_backend,
        *overrides,
    ])
    eval_mteb.apply_variant_defaults(args)
    return eval_mteb._retriever_config_from_args(args, score_backend)


def _build_shards(path, documents):
    shards = []
    for start in range(0, len(documents), CHUNK_DOCS):
        shard = path / f"shard-{start}"
        rows = documents[start:start + CHUNK_DOCS]
        disk.build_shard(shard, rows, IDS[start:start + len(rows)], N_LATENTS, 0)
        shards.append((shard, len(rows)))
    return shards


def _native_global(documents, config):
    import torch
    from ssr.retrieval.global_index import GlobalIndexBuildState

    state = GlobalIndexBuildState(
        N_LATENTS, block_size=config.block_size, reorder_mode=config.latent_reorder_mode,
        coarse_topk=config.coarse_topk,
    )
    # The release ingests coalesced (doc * token_stride + token, latent) COO.
    # Assemble it directly from the same codes; no artifact builder in this reference.
    stride = max(doc.n_tokens for doc in documents)
    for start in range(0, len(documents), CHUNK_DOCS):
        group = documents[start:start + CHUNK_DOCS]
        rows, latents, activations = [], [], []
        for local, doc in enumerate(group):
            token, slot = np.nonzero(doc.values > 0)
            rows.extend(local * stride + token)
            latents.extend(doc.indices[token, slot])
            activations.extend(doc.values[token, slot])
        coo = torch.sparse_coo_tensor(
            [rows, latents], activations, (len(group) * stride, N_LATENTS), dtype=torch.float32,
        ).coalesce()
        state.ingest_coo(coo, global_doc_start=start, tokens_per_doc=stride)
    index, remap, _ = state.finalize(n_docs=len(documents), show_progress=False)
    return index, remap


class ReleasedArmsParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bench.connect_upstream(smoke=True)

    def test_ssrpp_cli_defaults_select_different_retrievers(self):
        from ssr.retrieval.exact_retriever import ExactSparseMaxSimRetriever
        from ssr.retrieval.retriever import SparseMaxSimRetriever, build_retriever

        sparse = _cli_config("sparse-cache")
        self.assertIsInstance(build_retriever(sparse), SparseMaxSimRetriever)
        self.assertFalse(sparse.index_two_phase)
        self.assertTrue(sparse.use_fine_rerank)
        self.assertEqual((sparse.prune_topk, sparse.n_candidates, sparse.corpus_chunk_size,
                          sparse.block_size, sparse.fine_batch_size), (8, 2000, 5000, 512, 64))

        e2e = _cli_config("e2e-index")
        self.assertIsInstance(build_retriever(e2e), ExactSparseMaxSimRetriever)
        self.assertTrue(e2e.index_two_phase)
        self.assertTrue(e2e.use_index_first)
        self.assertFalse(e2e.index_then_gpu)
        self.assertEqual((e2e.two_phase_pool_size, e2e.coarse_topk, e2e.index_accum_device,
                          e2e.query_latent_top_k, e2e.latent_reorder_mode),
                         (32768, 8, "cpu", 0, "frequency"))

    def test_sparse_cache_reuses_chunks_and_matches_native_sparse_mm_rerank(self):
        with tempfile.TemporaryDirectory() as work:
            self._check_sparse_cache(Path(work))

    def _check_sparse_cache(self, path):
        from ssr.retrieval import retriever as native
        from ssr.retrieval.sparse_repr import prune_sparse_rows

        query, docs = _fixture()
        shards = _build_shards(path, docs)
        corpus = released.ShardedCorpus(shards, N_LATENTS, len(docs))
        config = _cli_config("sparse-cache", "--corpus-chunk-size", str(CHUNK_DOCS))
        # Spy on the actual fine scorer without replacing it. The direct path
        # rebuilds each chunk from the original in-memory fixture codes.
        with patch.object(native, "maxsim_query_vs_documents",
                          wraps=native.maxsim_query_vs_documents) as fine:
            expected, = native.build_retriever(config).retrieve(
                query_sparse=[prune_sparse_rows(query, config.prune_topk)],
                query_sparse_fine=[query], corpus_sparse=docs, corpus_ids=IDS,
                top_k=3, device="cpu", show_progress=False,
            )
        fine.assert_called_once()
        full_query, fine_docs = fine.call_args.args
        self.assertIs(full_query, query)
        ordinals = {id(doc): i for i, doc in enumerate(docs)}
        expected_candidates = [ordinals[id(doc)] for doc in fine_docs]

        actual, candidates = released.sparse_cache(query, corpus, IDS, CHUNK_DOCS, 3)
        self.assertEqual(actual, expected)
        np.testing.assert_array_equal(candidates, expected_candidates)
        self.assertEqual(set(candidates), {0, 1, 2, 4, 6})
        # The strongest individual product wins coarse, before the sparse.mm
        # dot makes the multi-latent documents win the final ranking.
        self.assertEqual(candidates[0], 1)
        self.assertEqual({doc for doc, _ in actual[:2]}, {IDS[0], IDS[6]})
        self.assertEqual(dict(actual)[IDS[0]], .859375)
        self.assertEqual(actual[2], (IDS[1], .75))

    def test_e2e_matches_native_index_build_and_both_posting_phases(self):
        with tempfile.TemporaryDirectory() as work:
            self._check_e2e(Path(work))

    def _check_e2e(self, path):
        from ssr.retrieval import inverted_index, retriever

        query, docs = _fixture()
        global_dir = path / "global"
        disk.build_global(global_dir, _build_shards(path, docs), N_LATENTS)
        # Force the pool below corpus size so the upstream two-phase path
        # actually executes; shared codes stay in original latent ID space.
        pool = 4
        config = _cli_config(
            "e2e-index", "--latent-reorder", "none", "--two-phase-pool-size", str(pool),
        )
        reference, remap = _native_global(docs, config)
        index = disk.to_native(
            disk.get_postings(global_dir, "full"), len(docs),
            coarse=disk.get_postings(global_dir, "coarse8"), block_size=config.block_size,
        )
        for actual, expected in ((index.compact, reference.compact),
                                 (index.compact_coarse, reference.compact_coarse)):
            for column in ("latent_ids", "offsets", "doc_idx", "token_idx", "values"):
                np.testing.assert_array_equal(getattr(actual, column), getattr(expected, column))

        coarse = inverted_index._maxsim_via_index_impl
        with patch.object(inverted_index, "_maxsim_via_index_impl", wraps=coarse) as phase_one:
            expected, = retriever.build_retriever(config).retrieve_from_e2e_index(
                queries=[query], index=reference, latent_remap=remap, corpus_ids=IDS,
                top_k=pool, score_device="cpu", show_progress=False,
            )
        phase_one.assert_called_once()
        self.assertIs(phase_one.call_args.kwargs["scan_postings"], reference.compact_coarse)
        coarse_query = phase_one.call_args.args[0]
        self.assertEqual(coarse_query.k, 8)
        self.assertNotIn(9, coarse_query.indices[0])
        expected_candidates, coarse_scores = coarse(*phase_one.call_args.args, **phase_one.call_args.kwargs)

        actual, candidates = released.e2e_index(query, index, IDS, pool, pool)
        self.assertEqual(actual, expected)
        np.testing.assert_array_equal(candidates, expected_candidates)
        self.assertEqual(set(candidates), {0, 1, 4, 6})
        self.assertEqual(actual[0], (IDS[1], .75))
        # Full postings restore query latent 9 in refinement, but taking the
        # maximum product across latents still differs from sparse.mm's dot.
        self.assertEqual(coarse_scores[list(candidates).index(4)], .3125)
        self.assertEqual(dict(actual)[IDS[4]], .375)
        self.assertEqual(dict(actual)[IDS[0]], .46875)

        # A pool covering the collection must use the release's full-index
        # fallback, including matches removed by either side's top-8 prune.
        exhaustive = _cli_config(
            "e2e-index", "--latent-reorder", "none", "--two-phase-pool-size", str(len(docs)),
        )
        expected, = retriever.build_retriever(exhaustive).retrieve_from_e2e_index(
            queries=[query], index=reference, latent_remap=remap, corpus_ids=IDS,
            top_k=len(docs), score_device="cpu", show_progress=False,
        )
        actual, candidates = released.e2e_index(query, index, IDS, len(docs), len(docs))
        self.assertEqual(actual, expected)
        np.testing.assert_array_equal(candidates, np.arange(len(docs)))
        self.assertEqual(dict(actual)[IDS[2]], .375)
        self.assertEqual(dict(actual)[IDS[3]], .1875)

    def test_e2e_missing_coarse_row_aliases_then_overruns(self):
        from ssr.retrieval import index_accumulate_fast as fast, index_pruning, retriever

        config = _cli_config(
            "e2e-index", "--latent-reorder", "none", "--two-phase-pool-size", "1",
        )
        docs = [
            _embedding([(j, 1. - j / 16) for j in range(9)]),
            _embedding([(9, 1.)]),
            _embedding([(10, .875)]),
        ]
        raw, remap = _native_global(docs, config)
        coarse = raw.compact_coarse
        full_latents = raw.compact.latent_ids
        self.assertEqual(set(full_latents) - set(coarse.latent_ids), {8})

        # Test-only metadata view: use full row IDs, but reuse the very same
        # top-8 posting columns with a zero-length range where a row is absent.
        rows = np.searchsorted(coarse.latent_ids, full_latents)
        aligned_coarse = replace(
            coarse, latent_ids=full_latents, offsets=coarse.offsets[np.r_[rows, len(coarse.latent_ids)]],
        )
        for column in ("doc_idx", "token_idx", "values"):
            self.assertIs(getattr(coarse, column), getattr(aligned_coarse, column))
        for latent in full_latents:
            self.assertEqual(list(coarse.iter_latent_rows(latent)),
                             list(aligned_coarse.iter_latent_rows(latent)))
        aligned = replace(raw, compact_coarse=aligned_coarse)
        # Independent native reference: no full lookup, so the same kernel
        # resolves each phase's row via that phase's CompactPostings.
        per_scan = replace(raw, latent_row_index=None)
        ranker = retriever.build_retriever(config)

        def rank(index, query):
            with patch.object(index_pruning, "build_doc_to_slot_from_candidates",
                              wraps=index_pruning.build_doc_to_slot_from_candidates) as pool:
                result, = ranker.retrieve_from_e2e_index(
                    queries=[query], index=index, latent_remap=remap, corpus_ids=IDS[:len(docs)],
                    top_k=1, score_device="cpu", show_progress=False,
                )
                return result, pool.call_args.args[0].tolist()

        def cold_rank(index, query):
            with patch.object(fast, "_STAMP_STATE", {}):
                return rank(index, query)

        unaffected = _embedding([(0, 1.)])
        alias = _embedding([(0, .5), (8, 1.)])
        overrun = _embedding([(10, 1.)])
        self.assertEqual(cold_rank(raw, unaffected), cold_rank(aligned, unaffected))
        self.assertEqual(cold_rank(raw, alias), ([], [1]))
        with self.assertRaises(IndexError):
            cold_rank(raw, overrun)
        self.assertEqual(cold_rank(aligned, alias), ([(IDS[0], .5)], [0]))
        self.assertEqual(cold_rank(aligned, overrun), ([(IDS[2], .875)], [2]))
        self.assertEqual(cold_rank(aligned, alias), cold_rank(per_scan, alias))
        self.assertEqual(cold_rank(aligned, overrun), cold_rank(per_scan, overrun))

        with patch.object(fast, "_STAMP_STATE", {}):
            self.assertEqual(rank(raw, unaffected), ([(IDS[0], 1.)], [0]))
            # The wrong coarse candidate makes phase 2 drop all posting
            # segments by candidate range; the stale pool score now maps to
            # a different native document despite real overlap elsewhere.
            self.assertEqual(rank(raw, alias), ([(IDS[1], 1.)], [1]))

    def test_e2e_no_work_reuses_prior_total_but_overlap_overwrites_it(self):
        from ssr.retrieval import index_accumulate_fast as fast, retriever

        docs = [_embedding([(0, 1.)]), _embedding([(1, .75)]), _embedding([(2, .5)])]
        absent = _embedding([(23, 1.)])
        for pool in (1, len(docs)):
            with self.subTest(pool=pool), patch.object(fast, "_STAMP_STATE", {}):
                config = _cli_config(
                    "e2e-index", "--latent-reorder", "none", "--two-phase-pool-size", str(pool),
                )
                index, remap = _native_global(docs, config)
                ranker = retriever.build_retriever(config)

                def rank(query):
                    result, = ranker.retrieve_from_e2e_index(
                        queries=[query], index=index, latent_remap=remap, corpus_ids=IDS[:len(docs)],
                        top_k=1, score_device="cpu", show_progress=False,
                    )
                    return result

                self.assertEqual(rank(absent), [])
                self.assertEqual(rank(_embedding([(0, 1.)])), [(IDS[0], 1.)])
                self.assertEqual(rank(_embedding([(23, 1.)], [(23, 1.)])), [])
                self.assertEqual(rank(absent), [(IDS[0], 1.)])
                next_query = _embedding([(1, 1.)])
                self.assertEqual(rank(next_query), [(IDS[1], .75)])
                self.assertEqual(rank(absent), [(IDS[1], .75)])

                # Diagnosis only: clear doc totals for this query geometry,
                # including both corpus and pool sizes, outside any timing.
                for (n_tokens, _), (_, _, totals, _) in fast._STAMP_STATE.items():
                    if n_tokens == absent.n_tokens:
                        totals.fill(0.)
                self.assertEqual(rank(absent), [])
                self.assertEqual(rank(next_query), [(IDS[1], .75)])

    def test_sparse_cache_leaks_between_chunks_even_with_fresh_query_state(self):
        from ssr.retrieval import index_accumulate_fast as fast, retriever
        from ssr.retrieval.sparse_repr import prune_sparse_rows

        config = _cli_config("sparse-cache", "--corpus-chunk-size", "1")
        query = _embedding([(j, 1. - j / 16) for j in range(8)] + [(9, .25)])
        coarse_query = prune_sparse_rows(query, config.prune_topk)
        docs = [_embedding([(0, 1.)]), _embedding([(9, 1.)])]

        def fresh_rank(documents, ids):
            with patch.object(fast, "_STAMP_STATE", {}):
                result, = retriever.build_retriever(config).retrieve(
                    query_sparse=[coarse_query], query_sparse_fine=[query],
                    corpus_sparse=documents, corpus_ids=ids, top_k=2,
                    device="cpu", show_progress=False,
                )
                return result

        self.assertEqual(fresh_rank(docs[1:], IDS[1:2]), [])
        # Chunk 2 has no coarse overlap but inherits chunk 1's positive; the
        # full-query sparse.mm then scores its valid tail match positively.
        self.assertEqual(fresh_rank(docs, IDS[:2]), [(IDS[0], 1.), (IDS[1], .25)])


if __name__ == "__main__":
    unittest.main()
