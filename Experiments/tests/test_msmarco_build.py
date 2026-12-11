"""Preparation, resumable builds, and portable private artifact validation."""

import importlib.util
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Experiments/cache/ssr-release-423d617"))


class BuildTests(unittest.TestCase):
    def setUp(self):
        names = ("prepare_msmarco_ssr", "build_msmarco_ssr", "package_msmarco_ssr")
        for name in names:
            self.assertIsNotNone(importlib.util.find_spec(f"Experiments.scripts.{name}"), name)
        from Experiments.scripts import build_msmarco_ssr, package_msmarco_ssr, prepare_msmarco_ssr

        self.prep, self.build, self.package = prepare_msmarco_ssr, build_msmarco_ssr, package_msmarco_ssr
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.collection = self.root / "collection.tsv"
        self.collection.write_text("".join(f"{pid}\tdoc {pid}\n" for pid in range(20)), encoding="utf-8")
        self.archive = self.root / "collection.tar.gz"
        with tarfile.open(self.archive, "w:gz") as tar:
            tar.add(self.collection, arcname="collection.tsv")
        self.queries = self.root / "queries.dev.tsv"
        self.queries.write_text("101\tone\n102\ttwo\n103\tno positive\n", encoding="utf-8")
        self.qrels = self.root / "qrels.dev.tsv"
        self.qrels.write_text("101 0 0 1\n101 0 1 0\n102 0 2 2\n102 0 2 1\n103 0 3 0\n", encoding="utf-8")

    def prepare(self, name="slice"):
        return self.prep.prepare(
            self.root / name, self.archive, self.queries, self.qrels,
            n_docs=8, n_queries=2, seed=42, collection_count=20,
        )

    def test_exact_slice_reproducibility_and_judgment_coverage(self):
        info = self.prepare()
        self.assertEqual(info, self.prepare())
        self.assertEqual(info, self.prepare("copy"))
        docs = list(self.prep.read_passages(self.root / "slice/corpus.tsv"))
        pids = [pid for pid, _ in docs]
        self.assertEqual(len(set(pids)), 8)
        self.assertEqual(sorted(pids, key=int), pids)
        self.assertTrue({"0", "1", "2"}.issubset(pids))
        self.assertEqual(info["selection"]["qrels"], {"101": {"0": 1, "1": 0}, "102": {"2": 2}})
        self.assertEqual(info["query_texts"], {"101": "one", "102": "two"})
        (self.root / "slice/corpus.tsv").write_text("corrupted", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.prepare()

    def test_reject_duplicate_even_if_not_selected(self):
        with self.collection.open("a", encoding="utf-8") as file:
            file.write("19\tduplicate\n")
        with tarfile.open(self.archive, "w:gz") as tar:
            tar.add(self.collection, arcname="collection.tsv")
        with self.assertRaisesRegex(ValueError, "duplicate native passage"):
            self.prepare()

    def test_roundtrip_resume_and_upstream_native_compatibility(self):
        from ssr.retrieval.sparse_repr import SparseTokenEmbeddings
        from Experiments.src import ssr_benchmark_artifact as disk

        self.prepare()
        calls = []

        def encode(texts, *, query):
            calls.append((len(texts), query))
            return [
                SparseTokenEmbeddings(
                    np.array([list(range(12)), [3, 5] + [-1] * 10], dtype=np.int32),
                    np.array([[x / 16 for x in range(1, 13)], [.5, .25] + [0.] * 10], dtype=np.float32),
                    16,
                )
                for _ in texts
            ]

        dest = self.root / "artifact"
        opts = dict(encoding={"checkpoint_revision": "fixture", "value_dtype": "float32"},
                    n_latents=16, support=12, shard_docs=3)

        def interrupted(texts, *, query):
            if calls:
                raise RuntimeError("interrupted")
            return encode(texts, query=query)

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.build.build(dest, self.root / "slice", interrupted, **opts)
        self.assertFalse((dest / "manifest.json").exists())
        result = self.build.build(dest, self.root / "slice", encode, **opts)
        self.assertEqual(calls, [(3, False), (3, False), (2, False), (2, True)])
        self.assertEqual(result["n_postings"], 8 * 14)
        self.assertEqual(result["n_coarse8_postings"], 8 * 10)
        self.assertEqual(result["queries"], ["101", "102"])
        self.assertEqual(result, self.build.build(dest, self.root / "slice", interrupted, **opts))
        p = disk.get_postings(dest / "global", "full")
        c = disk.get_postings(dest / "global", "coarse8")
        native = disk.to_native(p, result["n_docs"], coarse=c)
        np.testing.assert_array_equal(native.compact.values, p.values)
        np.testing.assert_array_equal(native.compact_coarse.token_idx, c.tokens)
        retained = disk.read_rows(dest / "shard-0000000", 16)(0)
        np.testing.assert_array_equal(retained.indices[0], np.arange(12))
        packages = self.root / "package"
        self.package.pack(dest, packages, target_part_bytes=1024)
        restore = self.root / "restored"
        self.package.restore(packages, restore)
        self.assertEqual(result, self.build.verify(restore))
        tamper = restore / "global/full_values.npy"
        with tamper.open("r+b") as file:
            file.seek(-1, 2)
            file.write(b"\xff")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.build.verify(restore)

    def test_kaggle_stage_is_private_and_full_needs_verified_smoke(self):
        from Experiments.scripts import stage_msmarco_kaggle as submission

        with self.assertRaisesRegex(ValueError, "smoke package SHA-256"):
            submission.stage(self.root / "full", "example-owner", "full")
        smoke = self.root / "smoke"
        ref = submission.stage(smoke, "example-owner", "smoke")
        meta = self.prep.read_json(smoke / "kernel-metadata.json")
        self.assertEqual(ref, meta["id"])
        self.assertIs(meta["is_private"], True)
        self.assertEqual(meta["dataset_sources"], [])
        compile((smoke / meta["code_file"]).read_text(encoding="utf-8"), meta["code_file"], "exec")


if __name__ == "__main__":
    unittest.main()
