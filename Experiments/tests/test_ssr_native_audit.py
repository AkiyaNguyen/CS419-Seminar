"""Verify raw-search isolation and reject untrustworthy aggregate metrics."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from Experiments.scripts import benchmark_ssr_msmarco as bench
from Experiments.src import ssr_benchmark_artifact as disk
from Experiments.src import ssr_native_audit as audit
from Experiments.src import ssr_posting_search as search
from Experiments.src import ssr_released_arms as released
from Experiments.tests.test_ssr_released_arms import _embedding


class NativeAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bench.connect_upstream(smoke=True)

    def test_true_two_phase_guard_and_unpruned_bypass(self):
        full = np.array([0, 3, 5, 6])
        coarse = np.array([0, 2, 2, 3])
        mismatch = audit.coarse_row_preflight(full, coarse, 2, 4)
        self.assertEqual(mismatch["status"], "blocked_incompatible_coarse_rows")
        self.assertEqual(mismatch["full_only_count"], 1)
        self.assertEqual(mismatch["full_only_sample"], [1])
        fallback = audit.coarse_row_preflight(full, coarse, 4, 4)
        self.assertEqual(fallback["status"], "full_index_fallback")

    def test_replay_preserves_and_flags_real_stale_native_scores(self):
        from ssr.retrieval import index_accumulate_fast as fast

        p = search.compact([_embedding([(0, 1.)]), _embedding([(1, .5)])], 24)
        index = disk.to_native(p, 2)
        queries = [_embedding([(0, 1.)]), _embedding([(23, 1.)])]
        invocations = []
        outside = fast._STAMP_STATE

        def invoke(q, capture):
            invocations.append(capture)
            return released.e2e_index(q, index, ["p0", "p1"], 2, 10, capture_candidates=capture)

        result = audit.run_native_sequence(queries, ["hit", "absent"], 1, invoke)
        self.assertEqual(invocations, [False] * 3 + [True] * 3)
        self.assertIs(fast._STAMP_STATE, outside)
        self.assertEqual(result["status"], "invalid_native_stale_scores")
        self.assertEqual(result["audit_mismatches"], [])
        self.assertEqual(result["stale_query_ids"], ["absent"])
        self.assertEqual(result["rows"]["absent"]["ranked"], [("p0", 1.)])
        metrics = bench.native_metrics(result, {"hit": {"p0": 1}, "absent": {"p1": 1}},
                                       {"hit": {0}, "absent": {1}})
        self.assertIsNone(metrics["ndcg@10"])
        self.assertIsNone(metrics["candidate_count"])
        self.assertIsNone(metrics["ms"])
        self.assertIn("successful_raw_call_ms", metrics)

    def test_index_error_continues_and_replay_mismatch_is_not_clean(self):
        queries = [_embedding([(0, 1.)]), _embedding([(1, 1.)])]

        def invoke(q, capture):
            if q.indices[0, 0] == 0:
                raise IndexError("coarse offset out of bounds")
            return [("p", .75 if capture else 1.)], np.array([0]) if capture else None

        result = audit.run_native_sequence(queries, ["bad", "later"], 0, invoke)
        self.assertEqual(result["status"], "invalid_native_execution")
        self.assertEqual(result["errors"][0]["error"], "IndexError")
        self.assertEqual(result["errors"][0]["query_id"], "bad")
        self.assertEqual(result["audit_mismatches"], ["later"])
        self.assertEqual(result["rows"]["later"]["ranked"], [("p", 1.)])
        self.assertIsNone(result["rows"]["later"]["candidates"])

    def test_sparse_cache_replay_observes_stale_scores_within_one_query(self):
        q = _embedding([(j, 1. - j / 16) for j in range(8)] + [(9, .25)])
        docs = [_embedding([(0, 1.)]), _embedding([(9, 1.)])]
        ids = ["first", "tail"]
        with tempfile.TemporaryDirectory() as work:
            shards = []
            for i, doc in enumerate(docs):
                path = Path(work) / f"part-{i}"
                disk.build_shard(path, [doc], ids[i:i+1], 24, 0)
                shards.append((path, 1))
            corpus = released.ShardedCorpus(shards, 24, 2)

            def invoke(query, capture):
                return released.sparse_cache(query, corpus, ids, 1, 10, capture_candidates=capture)

            result = audit.run_native_sequence([q], ["q"], 0, invoke)
            del corpus
        self.assertEqual(result["status"], "invalid_native_stale_scores")
        self.assertEqual(result["rows"]["q"]["stale_scans"], {"unmasked_postings": 1})
        self.assertEqual(result["rows"]["q"]["ranked"], [("first", 1.), ("tail", .25)])
        np.testing.assert_array_equal(result["rows"]["q"]["candidates"], [0, 1])
