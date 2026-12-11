import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from Experiments.scripts import benchmark_ssr_msmarco as bench
from Experiments.scripts import continue_ssr_benchmark_kaggle as follow
from Experiments.scripts import package_msmarco_ssr as pack
from Experiments.scripts import prepare_msmarco_ssr as prep
from Experiments.scripts import stage_ssr_benchmark_kaggle as stage
from Experiments.src import ssr_benchmark_artifact as disk


def fixture(root):
    qids = [str(i) for i in range(100)]
    manifest = {
        "layout": disk.LAYOUT, "n_docs": 500000, "n_latents": 16384, "queries": qids,
        "shards": [[f"shard-{i:07d}", 5000] for i in range(0, 500000, 5000)],
        "selection": {"qrels": {q: {"1": 1} for q in qids}, "positive_coverage": 1.0},
        "identity": {
            "ssr_rev": bench.SSR_REV, "checkpoint_revision": bench.HF_REV, "legacy_patch": bench.PATCH,
            "block_size": 64, "native_doc_coarse": 8, "shard_docs": 5000, "support": 32,
            "n_latents": 16384, "n_docs": 500000, "slice_sha256": prep.FULL_SLICE_SHA256,
            "slice_provenance": {
                "protocol": prep.PROTOCOL, "n_docs": 500000, "n_queries": 100, "seed": 42,
                "n_collection": prep.N_COLLECTION, "source_sha256": list(prep.SOURCE_SHA256),
            },
        },
        "array_bytes": 1000000000, "n_postings": 100000000,
    }
    package = {
        "layout": pack.LAYOUT, "n_docs": 500000, "slice_sha256": prep.FULL_SLICE_SHA256,
        "manifest_sha256": hashlib.sha256(json.dumps(manifest, indent=2).encode()).hexdigest(),
        "parts": [{"name": "index.part00000.bin", "bytes": 512, "sha256": "1" * 64}], "total_bytes": 512,
    }
    prep.write_json(root / "package.json", package)
    digest = prep.sha256(root / "package.json")
    dataset = "account/msmarco-ssr-tok-dev42-500k-v1"
    report = {
        "mode": "full", "status": "upload-submitted", "private_dataset": dataset,
        "target_dataset": dataset, "package": package, "package_metadata_sha256": digest, "manifest": manifest,
    }
    prep.write_json(root / "msmarco_ssr_report.json", report)
    prep.write_json(root / "dataset-metadata.json", {"info": {
        "isPrivate": True, "ownerUser": "account", "datasetSlug": dataset.split("/")[-1],
    }})
    prep.write_json(root / "persistence-receipt.json", {
        "kernel": "account/msmarco-ssr-tok-dev42-index/3", "dataset": dataset, "dataset_version": 1,
        "private": True, "status": "ready", "passages": 500000, "slice_sha256": prep.FULL_SLICE_SHA256,
        "package_sha256": digest, "parts": 1, "total_bytes": 512,
    })
    return report


class KaggleHandoffTest(unittest.TestCase):
    def test_exact_receipt_authenticates_manifest_and_pins_staged_source(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            report = fixture(root)
            data = follow.verify_handoff(root, "account")
            self.assertEqual(data["report"], report)
            stage.build_stage(root / "stage", "account", report, provenance=data["provenance"])
            metadata = prep.read_json(root / "stage/kernel-metadata.json")
            self.assertEqual(metadata["dataset_sources"], [report["private_dataset"] + "/1"])
            self.assertFalse(metadata["enable_gpu"])
            report["manifest"]["array_bytes"] += 1
            prep.write_json(root / "msmarco_ssr_report.json", report)
            with self.assertRaisesRegex(ValueError, "manifest digest"):
                follow.verify_handoff(root, "account")

    def test_rejects_smoke_wrong_version_and_duplicate_local_lock(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            fixture(root)
            receipt = root / "persistence-receipt.json"
            metadata = prep.read_json(receipt)
            for change in ({"kernel": "account/msmarco-ssr-tok-dev42-index/2"},
                           {"dataset_version": 2}, {"passages": 2000}, {"parts": 2}):
                prep.write_json(receipt, {**metadata, **change})
                with self.assertRaises(ValueError):
                    follow.verify_handoff(root, "account")
            with follow.controller_lock(root):
                with self.assertRaises(FileExistsError):
                    with follow.controller_lock(root):
                        self.fail("duplicate acquired lock")

    def test_submit_once_then_resume_versioned_output_without_reposting(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            report = fixture(root)
            provenance = follow.verify_handoff(root, "account")["provenance"]
            args = SimpleNamespace(work=root / "controller", receipt=root, output=root / "out",
                                   owner="account", receipt_wait_seconds=1, score_wait_seconds=1,
                                   poll_seconds=1)
            version = "account/msmarco-ssr-tok-500k-benchmark/1"

            def push(*cmd, **kwargs):
                self.assertEqual(cmd[:2], ("kernels", "push"))
                self.assertTrue(prep.read_json(args.work / "state.json")["submission_attempted"])
                return subprocess.CompletedProcess(cmd, 0, "Kernel version 1 successfully pushed.", "")

            def download(*cmd):
                self.assertEqual(cmd[:3], ("kernels", "output", version))
                file = Path(cmd[4]) / follow.RESULT
                prep.write_json(file, {
                    "results_kind": "msmarco-500k", "manifest": report["manifest"],
                    "query_ids": report["manifest"]["queries"], "input_provenance": provenance,
                    "arms": dict.fromkeys(bench.ARM_NAMES, {"status": "blocked_test"}),
                })

            with (patch.object(follow, "preflight") as preflight,
                  patch.object(follow, "install_gate") as install,
                  patch.object(follow, "assert_empty_slot") as slot,
                  patch.object(follow, "command", side_effect=push) as submit,
                  patch.object(follow, "remote_status", return_value="COMPLETE") as monitor,
                  patch.object(follow, "checked", side_effect=download) as fetch):
                follow.run(args)
                follow.run(args)
            for once in (preflight, install, slot, submit, fetch):
                once.assert_called_once()
            self.assertEqual(monitor.call_count, 2)
            self.assertEqual(prep.read_json(args.work / "state.json")["phase"], "complete")
