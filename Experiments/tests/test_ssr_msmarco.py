import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from Experiments.scripts import benchmark_ssr_msmarco as bench
from Experiments.src import ssr_benchmark_artifact as disk


class BenchmarkTest(unittest.TestCase):
    def test_seeded_slice_keeps_all_selected_judgments(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path / "collection").write_text("".join(f"{i}\ttext {i}\n" for i in range(50)))
            (path / "queries").write_text("10\tquery\n20\tother\n")
            (path / "qrels").write_text("10 0 49 1\n10 0 48 0\n20 0 47 1\n")
            args = [path / f for f in ("collection", "queries", "qrels")]
            ids, selected, report = bench.sample_slice(*args, n_docs=8, n_queries=2, seed=2)
            self.assertEqual(len(ids), 8)
            self.assertTrue({"47", "48", "49"}.issubset(ids))
            self.assertEqual(selected, {"10": "query", "20": "other"})
            self.assertEqual(report["positive_coverage"], 1.)
            self.assertEqual(ids, bench.sample_slice(*args, n_docs=8, n_queries=2, seed=2)[0])
            self.assertNotEqual(ids, bench.sample_slice(*args, n_docs=8, n_queries=2, seed=3)[0])
            (path / "qrels").write_text("10 0 999 1\n20 0 47 1\n")
            with self.assertRaisesRegex(ValueError, "judged"):
                bench.sample_slice(*args, n_docs=8, n_queries=2, seed=2)

    def test_cli_build_and_read_only_reuse(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            cmd = [sys.executable, "-m", "Experiments.scripts.benchmark_ssr_msmarco",
                   "--cache-dir", str(path / "artifact"), "--results", str(path / "report.json"),
                   "--threads", "2"]
            result = subprocess.run([*cmd, "--stage", "smoke"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            first = json.loads((path / "report.json").read_text())
            self.assertEqual(set(first["arms"]), {"exhaustive", "paper_ssrpp", "sparse_cache", "e2e_index"})
            self.assertTrue(first["pair_parity"])
            self.assertTrue(first["released_rank_parity"])
            self.assertEqual(first["arms"]["paper_ssrpp"]["candidate_count"]["mean"], 3)
            self.assertGreater(first["arms"]["e2e_index"]["candidate_count"]["mean"], 0)
            manifest = path / "artifact" / "manifest.json"
            timestamp = manifest.stat().st_mtime_ns
            # Task 2's production layout retains forward shards and global
            # postings, not a second copy of the collection's full postings.
            for name, _ in first["manifest"]["shards"]:
                folder = path / "artifact" / name
                metadata = json.loads((folder / "shard.json").read_text())
                for table in sorted(folder.glob("full_*.npy")) + sorted(folder.glob("coarse8_*.npy")):
                    table.unlink()
                    del metadata["files"][table.name]
                (folder / "shard.json").write_text(json.dumps(metadata))
            query_dir = path / "artifact" / "queries"
            (query_dir / "queries.json").rename(query_dir / "shard.json")
            result = subprocess.run([*cmd, "--stage", "score"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            second = json.loads((path / "report.json").read_text())
            self.assertEqual(first["query_ids"], second["query_ids"])
            self.assertEqual(first["per_query_rankings"], second["per_query_rankings"])
            self.assertEqual(manifest.stat().st_mtime_ns, timestamp)
            self.assertGreater(second["sparse_cache_scratch_bytes"], 0)
            for arm in ("sparse_cache", "e2e_index"):
                self.assertEqual(second["arms"][arm]["status"], "ok")
                self.assertEqual(second["arms"][arm]["audit_mismatches"], [])
            m = json.loads(manifest.read_text())
            global_dir = manifest.parent / "global"
            offsets = np.load(global_dir / "coarse8_offsets.npy")
            lo, hi = offsets[11:13]
            self.assertGreater(hi, lo)
            offsets[12:] -= hi - lo
            disk.save_array(global_dir, "coarse8_offsets", offsets)
            for column in disk.POSTING_COLUMNS:
                data = np.load(global_dir / f"coarse8_{column}.npy")
                disk.save_array(global_dir, f"coarse8_{column}", np.delete(data, np.s_[lo:hi]))
            disk.write_json(global_dir / "global.json", {"files": disk.inventory(global_dir)})
            m["n_coarse8_postings"] = int(offsets[-1])
            disk.write_json(manifest, m)
            result = subprocess.run([*cmd, "--stage", "score"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            blocked = json.loads((path / "report.json").read_text())
            self.assertEqual(blocked["arms"]["e2e_index"]["index_preflight"]["full_only_sample"], [11])
            self.assertEqual(blocked["arms"]["e2e_index"]["status"], "blocked_incompatible_coarse_rows")
            self.assertIsNone(blocked["arms"]["e2e_index"]["ndcg@10"])
            self.assertIsNone(blocked["per_query_rankings"]["q0"]["e2e_index"])
            for arm in ("exhaustive", "paper_ssrpp", "sparse_cache"):
                self.assertIsNotNone(blocked["arms"][arm]["ndcg@10"])
            m["identity"]["block_size"] = 63
            with self.assertRaisesRegex(ValueError, "incompatible artifact"):
                bench.validate_manifest(m)
            m["identity"]["block_size"] = 64
            m["identity"]["ssr_rev"] = "wrong"
            with self.assertRaisesRegex(ValueError, "incompatible artifact"):
                bench.validate_manifest(m)

    def test_metric_graded_and_missing(self):
        self.assertEqual(bench.ndcg10(["x", "d"], {"d": 1}), 1 / np.log2(3))
        self.assertEqual(bench.ndcg10([], {}), 0)
        self.assertEqual(bench.ndcg10(["great", "good"], {"good": 1, "great": 2}), 1)
