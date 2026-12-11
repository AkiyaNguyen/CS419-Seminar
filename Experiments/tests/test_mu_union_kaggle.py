import ast
import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from Experiments.scripts import stage_mu_union_kaggle as stage


class MuUnionStagingTest(unittest.TestCase):
    def test_stages_one_private_cpu_job_on_the_full_index(self):
        receipt = {
            "mode": "full", "status": "upload-submitted",
            "private_dataset": "account/msmarco-ssr-tok-dev42-500k-v1",
            "package_metadata_sha256": "b" * 64,
            "manifest": {"n_docs": 500000, "array_bytes": 1000},
        }
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "kernel"
            with self.assertRaises(ValueError):
                stage.build_stage(path, "account", {**receipt, "mode": "smoke"})
            handle = stage.build_stage(path, "account", receipt)
            self.assertEqual(handle, "account/msmarco-ssr-mu-union-500k")
            metadata = json.loads((path / "kernel-metadata.json").read_text())
            self.assertFalse(metadata["enable_gpu"])
            self.assertTrue(metadata["is_private"])
            self.assertTrue(metadata["enable_internet"])
            self.assertEqual(metadata["dataset_sources"], [receipt["private_dataset"] + "/1"])
            body = (path / metadata["code_file"]).read_text()
            self.assertIn("probe_ssr_mu_union", body)
            self.assertNotIn("_clone_upstream", body)
            compile(body, metadata["code_file"], "exec")
            blob = next(node.value.args[0].value for node in ast.parse(body).body
                        if isinstance(node, ast.Assign) and node.targets[0].id == "blob")
            with zipfile.ZipFile(io.BytesIO(base64.b64decode(blob))) as source:
                self.assertIn("Experiments/src/ssr_posting_search.py", source.namelist())
                self.assertIn("Experiments/scripts/probe_ssr_mu_union.py", source.namelist())
