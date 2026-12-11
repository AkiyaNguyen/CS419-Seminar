"""Independent Eq. 4/Eq. 12 checks, including candidate seeking and pruning."""

import unittest
from types import SimpleNamespace

import numpy as np

from Experiments.src import ssr_posting_search as search


def codes(doc):
    indices = np.full((len(doc), 8), -1, dtype=np.int32)
    values = np.zeros_like(indices, dtype=np.float32)
    for token, row in enumerate(doc):
        for slot, (latent, value) in enumerate(row):
            indices[token, slot], values[token, slot] = latent, value
    return SimpleNamespace(indices=indices, values=values, n_latents=24)


def build(docs, block_size=64):
    index = search.compact(docs, 24)
    return search.PostingSearch(index, len(docs), max((len(d.indices) for d in docs), default=0),
                                search.make_impact_index(index, block_size))


def dense(code):
    out = np.zeros((len(code.indices), code.n_latents), dtype=np.float64)
    rows, slots = np.where(code.indices >= 0)
    out[rows, code.indices[rows, slots]] = code.values[rows, slots]
    return out


class PostingSearchTest(unittest.TestCase):
    def test_same_token_sums_and_zero_fills(self):
        docs = [codes([[(0, 0.5), (1, 0.5)]]), codes([[(0, 0.5)], [(1, 0.5)]]),
                codes([]), codes([[(2, 1)]]), codes([[]])]
        idx = build(docs)
        q = codes([[(0, 0.8), (1, 0.6)]])
        np.testing.assert_allclose(idx.exact(q), [0.7, 0.4, 0, 0, 0])
        np.testing.assert_allclose(idx.exact(q, [4, 0, 1, 0]), [0, 0.7, 0.4, 0.7])
        self.assertEqual(idx.exact(q, []).size, 0)
        self.assertEqual(build([]).exact(q).size, 0)
        np.testing.assert_array_equal(idx.exact(codes([])), np.zeros(5))
        np.testing.assert_array_equal(search.top_ids(idx.exact(q), 4), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            idx.exact(q, [-1])
        for bad in (codes([[(25, 1)]]), codes([[(0, -1)]])):
            with self.assertRaises(ValueError):
                idx.exact(bad)
            with self.assertRaises(ValueError):
                idx.coarse(bad, 4)

    def test_random_exact_and_coarse_reference(self):
        rng = np.random.default_rng(42)

        def random_code(n):
            return codes([list(zip(rng.choice(24, 8, replace=False), rng.integers(1, 9, 8) / 8))
                          for _ in range(n)])

        docs = [random_code(rng.integers(0, 8)) for _ in range(220)]
        matrices = [dense(d) for d in docs]
        mu = np.asarray([d.max(axis=0, initial=0) for d in matrices])
        idx = build(docs)
        for _ in range(4):
            q = random_code(4)
            qe = dense(q)
            expected = [(qe @ d.T).max(axis=1, initial=0).sum() for d in matrices]
            np.testing.assert_allclose(idx.exact(q), expected)
            picks = rng.choice(len(docs), 13, replace=False)
            np.testing.assert_allclose(idx.exact(q, picks), np.asarray(expected)[picks])
            # Stable strong-activation order with latent ID as tie-break.
            order = np.argsort(-qe, axis=1, kind="stable")[:, :4]
            q4 = np.zeros_like(qe)
            np.put_along_axis(q4, order, np.take_along_axis(qe, order, axis=1), axis=1)
            coarse = mu @ q4.sum(axis=0)
            for k in (0, 1, 25, 300):
                chosen, scores = idx.coarse(q, k)
                expected_ids = np.lexsort((np.arange(len(docs)), -coarse))[:k]
                np.testing.assert_array_equal(chosen, expected_ids)
                np.testing.assert_array_equal(scores, coarse[chosen])

    def test_combined_blocks_keep_cross_term_winner_and_skip_weak_ranges(self):
        q = codes([[(0, 1), (1, 1)]])
        docs = [codes([[(0, 0.75)]])] + [codes([[(0, 0.125)]])] * 70
        docs += [codes([[(0, 0.5), (1, 0.5)]])] * 2
        docs += [codes([[(1, 0.125)]])] * 190
        idx = build(docs, block_size=4)
        stats = {}
        chosen, scores = idx.coarse(q, 1, stats=stats)
        np.testing.assert_array_equal(chosen, [71])
        np.testing.assert_array_equal(scores, [1.0])
        self.assertGreater(stats["skipped_postings"], 0)
        self.assertEqual(idx.coarse(codes([]), 2)[0].tolist(), [0, 1])

    def test_coarse_pool_is_not_full_support_recall_guarantee(self):
        q = codes([[(0, 1), (1, 1), (2, 1), (3, 1), (4, 0.875)]])
        idx = build([codes([[(0, 0.5)]]), codes([[(4, 1)]])])
        self.assertEqual(search.top_ids(idx.exact(q), 1).tolist(), [1])
        self.assertEqual(idx.coarse(q, 1)[0].tolist(), [0])

    def test_mu_union_matches_exhaustive_and_drops_inactive_docs(self):
        # Five positive latents. Full-K keeps the weakest; SSR++ top-4 would drop it.
        q = codes([[(0, 1.0), (1, 0.9), (2, 0.8), (3, 0.7), (4, 0.1)],
                   [(5, 0.4)]])
        docs = [
            codes([[(0, 0.5)]]),
            codes([[(4, 1.0)]]),                 # only the weakest query latent
            codes([[(7, 1.0)]]),                 # no active query latent
            codes([[(1, 0.25)], [(5, 0.5)]]),
            codes([]),
        ]
        idx = build(docs)
        union = idx.mu_union(q)
        full = idx.exact(q)
        positive = np.flatnonzero(full > 0).astype(np.int32)
        self.assertNotIn(2, union.tolist())
        self.assertIn(1, union.tolist())
        np.testing.assert_array_equal(union, positive)
        got = idx.exact(q, union)
        np.testing.assert_allclose(got, full[union])
        placed = np.zeros_like(full)
        placed[union] = got
        np.testing.assert_array_equal(search.top_ids(placed, 10), search.top_ids(full, 10))
        np.testing.assert_allclose(placed[search.top_ids(full, 10)], full[search.top_ids(full, 10)])
