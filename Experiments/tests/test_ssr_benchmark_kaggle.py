import ast
import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from Experiments.scripts import build_msmarco_ssr as pinned
from Experiments.scripts import stage_ssr_benchmark_kaggle as stage


class KaggleBenchmarkStagingTest(unittest.TestCase):
    def test_requires_full_private_handoff_and_stages_cpu_only(self):
        receipt = {
            "mode": "full", "status": "upload-submitted",
            "private_dataset": "account/msmarco-ssr-tok-dev42-500k-v1",
            "package_metadata_sha256": "a" * 64,
            "manifest": {"n_docs": 500000, "array_bytes": 1000000000, "n_postings": 100000000},
        }
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "kernel"
            with self.assertRaises(ValueError):
                stage.build_stage(path, "account", {**receipt, "mode": "smoke"})
            with self.assertRaises(ValueError):
                stage.build_stage(path, "account", {**receipt, "private_dataset": "other/test"})
            with self.assertRaises(ValueError):
                stage.build_stage(path, "account", {**receipt, "package_metadata_sha256": "bad"})
            handle = stage.build_stage(path, "account", receipt)
            self.assertEqual(handle, "account/msmarco-ssr-tok-500k-benchmark")
            metadata = json.loads((path / "kernel-metadata.json").read_text())
            self.assertFalse(metadata["enable_gpu"])
            self.assertTrue(metadata["is_private"])
            self.assertEqual(metadata["dataset_sources"], [receipt["private_dataset"]])
            body = (path / metadata["code_file"]).read_text()
            self.assertIn(receipt["package_metadata_sha256"], body)
            self.assertIn(
                f"kaggle_msmarco_ssr._clone_upstream({pinned.SSR_REPO!r}, {pinned.SSR_REV!r})",
                body,
            )
            self.assertNotIn("_clone_upstream()", body)
            compile(body, metadata["code_file"], "exec")
            blob = next(node.value.args[0].value for node in ast.parse(body).body
                        if isinstance(node, ast.Assign) and node.targets[0].id == "blob")
            with zipfile.ZipFile(io.BytesIO(base64.b64decode(blob))) as source:
                self.assertIn("Experiments/src/ssr_native_audit.py", source.namelist())
