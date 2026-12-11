import tempfile
import unittest
from pathlib import Path

import numpy as np

from Experiments.src import latent_idf_artifact as artifact
from Experiments.src import latent_idf_encoding as enc


class LatentArtifactTests(unittest.TestCase):
    def test_roundtrip_graded_qrels_ids_postings_and_parts_for_both_splits(self):
        grade = {"q10": {"d02": 2, "d10": 1, "d11": 0}}
        split = enc.Split([("d02", "a"), ("d10", "b"), ("d11", "c")], [("q10", "q")], grade)

        def fake(texts, *, query):
            return [(np.tile(np.arange(32, dtype=np.int16), (2, 1)),
                     np.tile(np.arange(40, 8, -1, dtype=np.float32), (2, 1))) for _ in texts]

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("nfcorpus", "scifact"):
                artifact.build_split(root / "bundle" / name, split, fake,
                                     {"width": 32, "split": "test", "dataset": name}, chunk_size=2)
            manifest = artifact.finish_bundle(root / "bundle", ["nfcorpus", "scifact"])
            metadata = artifact.pack(root / "bundle", root / "parts", part_bytes=2000)
            self.assertGreater(len(metadata["parts"]), 1)
            self.assertEqual(artifact.restore(root / "parts", root / "restored"), manifest)
            stored = artifact.open_split(root / "restored" / "nfcorpus")
            self.assertEqual(stored["qrels"], grade)
            self.assertEqual(stored["doc_ids"], ["d02", "d10", "d11"])
            self.assertEqual(stored["query_ids"], ["q10"])
            self.assertEqual(stored["postings"].offsets[-1], 192)
            self.assertEqual(stored["query_rows"][0].indices.shape, (2, 32))
            del stored  # Windows cannot remove mapped files until the view is released.
            from Experiments.scripts import run_latent_idf
            result = run_latent_idf.evaluate(root / "restored", [32], root / "scores.json")
            for name in ("nfcorpus", "scifact"):
                paired = result["datasets"][name]["arms"]["32"]
                self.assertEqual(paired["summary"]["ndcg10"]["delta"]["mean"], 0)
                self.assertEqual(list(paired["per_query"]), ["q10"])
                self.assertEqual(paired["rank_bands"]["1-32"]["mean_doc_prevalence"], 1.)
            changed = root / "parts" / metadata["parts"][0]["name"]
            with changed.open("ab") as stream:
                stream.write(b"bad")
            with self.assertRaisesRegex(ValueError, "part"):
                artifact.restore(root / "parts", root / "failed")


if __name__ == "__main__":
    unittest.main()
