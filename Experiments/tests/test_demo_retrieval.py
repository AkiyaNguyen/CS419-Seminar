import json
import unittest
from pathlib import Path

from Experiments.demo.service import DemoRetrieval, SAMPLES_PATH

REPO = Path(__file__).resolve().parents[2]
BUNDLE = REPO / "Experiments" / "cache" / "latent-idf" / "bundle-v1"
DATA = REPO / "Experiments" / "cache" / "latent-idf" / "data"


@unittest.skipUnless(BUNDLE.is_dir() and (DATA / "scifact.zip").is_file(), "demo bundle not on disk")
class DemoRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.demo = DemoRetrieval(bundle_root=BUNDLE, data_root=DATA)

    def test_samples_reference_valid_qids(self):
        catalog = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
        for slug, meta in catalog["datasets"].items():
            self.demo._ensure_dataset(slug)
            qids = set(self.demo._splits[slug]["query_ids"])
            for sample in meta["samples"]:
                self.assertIn(sample["qid"], qids, msg=f"{slug}:{sample['qid']}")

    def test_scifact_sample_search_without_model(self):
        result = self.demo.search("scifact", qid="1379", top_k=10)
        self.assertEqual(result["dataset"], "scifact")
        self.assertEqual(result["qid"], "1379")
        self.assertGreaterEqual(result["n_relevant_in_top"], 3)
        self.assertEqual(len(result["hits"]), 10)
        self.assertTrue(any(h["relevant"] for h in result["hits"]))

    def test_list_datasets_includes_both(self):
        names = {d["id"] for d in self.demo.list_datasets()}
        self.assertEqual(names, {"scifact", "nfcorpus"})


if __name__ == "__main__":
    unittest.main()