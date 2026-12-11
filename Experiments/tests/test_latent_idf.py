import unittest

import numpy as np

from Experiments.src import latent_idf as lidf
from Experiments.src.ssr_posting_search import compact


def codes(indices, values, n_latents=4):
    return lidf.TokenCodes(np.asarray(indices, np.int32), np.asarray(values, np.float32), n_latents)


class LatentIDFTests(unittest.TestCase):
    def test_df_counts_distinct_documents_across_shards(self):
        a = codes([[0, 1], [1, 0]], [[1, 1], [1, 1]])
        b = codes([[2, 0]], [[1, 0]])
        c = codes([[0, 3]], [[1, 0]])
        postings = lidf.combine_postings([compact([a, b], 4), compact([c], 4)], [2, 1], 4)
        df = lidf.document_frequency(postings)
        np.testing.assert_array_equal(df, [2, 1, 1, 0])
        np.testing.assert_allclose(lidf.idf_weights(df, 3), 1 + np.log([4 / 3, 2, 2, 4]))

    def test_factor_once_after_normalization_and_before_token_max(self):
        docs = [codes([[0, 1], [0, 1]], [[0.6, 0.8], [1, 0]]),
                codes([[2, -1]], [[1, 0]])]
        query = codes([[0, 1], [1, -1]], [[0.6, 0.8], [1, 0]])
        search = lidf.make_search(compact(docs, 4), 2, 2)
        weighted = lidf.weight_query(query, np.array([3, 2, 1, 1], np.float32))
        np.testing.assert_array_equal(weighted.indices, query.indices)
        np.testing.assert_allclose(search.exact(weighted), [3.96, 0], atol=1e-6)
        np.testing.assert_allclose(query.values[0], [0.6, 0.8])
        self.assertEqual(lidf.posting_work(search.postings, query), 4)

    def test_unit_and_seeded_weighted_scores_match_dense_oracle(self):
        rng = np.random.default_rng(42)
        arrays = rng.uniform(0, 1, (12, 4, 9)).astype(np.float32)
        arrays[arrays < 0.7] = 0
        arrays[0] = 0
        rows = [codes(np.tile(np.arange(9), (4, 1)), a, 9) for a in arrays]
        search = lidf.make_search(compact(rows[:-1], 9), 11, 4)
        for w in [np.ones(9, np.float32), rng.uniform(1, 5, 9).astype(np.float32)]:
            expected = np.einsum("tu,dsu->dts", arrays[-1] * w, arrays[:-1]).max(2).sum(1)
            actual = search.exact(lidf.weight_query(rows[-1], w))
            np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)
            if np.all(w == 1):
                np.testing.assert_array_equal(actual, search.exact(rows[-1]))

    def test_metrics_and_cutoff_ties(self):
        ranked = lidf.rank(np.array([1., 1., 0.]), ["b", "a", "c"], 2)
        self.assertEqual(ranked, ["a", "b"])
        actual = lidf.query_metrics(ranked, {"a": 1, "b": 2, "c": 2})
        self.assertAlmostEqual(actual["ndcg10"], (1 + 2 / np.log2(3)) /
                               (2 + 2 / np.log2(3) + 1 / np.log2(4)))
        self.assertAlmostEqual(actual["binary_ndcg10"], (1 + 1 / np.log2(3)) /
                               (1 + 1 / np.log2(3) + 1 / np.log2(4)))
        self.assertEqual(actual["recall100"], 2 / 3)

    def test_linear_gain_matches_trec_eval_for_a_distinct_score_ranking(self):
        try:
            import pytrec_eval
        except ImportError:
            self.skipTest("pytrec_eval not installed")
        judgments = {"q": {"a": 2, "b": 1, "c": 2}}
        ranking = ["d", "b", "a"]
        evaluator = pytrec_eval.RelevanceEvaluator(judgments, {"ndcg_cut.10"})
        run = {"q": {doc: float(10 - rank) for rank, doc in enumerate(ranking)}}
        expected = evaluator.evaluate(run)["q"]["ndcg_cut_10"]
        self.assertAlmostEqual(lidf.query_metrics(ranking, judgments["q"])["ndcg10"], expected)

    def test_paired_bootstrap_resamples_deltas_not_arms(self):
        one = np.array([1., 0., 0., 1.])
        two = one + 0.25
        effect = lidf.paired_summary(two - one)
        self.assertEqual(effect["mean"], 0.25)
        self.assertEqual(effect["ci95"], [0.25, 0.25])
        self.assertEqual(effect["positive"], 4)
        self.assertEqual(lidf.paired_summary(one - one)["tied"], 4)


if __name__ == "__main__":
    unittest.main()
