import csv
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
import torch

from Experiments.src import latent_idf_encoding as enc


class LatentEncodingTests(unittest.TestCase):
    def test_preactivation_ties_at_last_boundary_and_padding(self):
        x = torch.tensor([[2., 4., 4., 4., 1.], [-1., 0., -3., 1., -4.]])
        indices, values = enc.select_ranked(x, 2)
        np.testing.assert_array_equal(indices, [[1, 2], [3, -1]])
        np.testing.assert_array_equal(values, [[4, 4], [1, 0]])

    def test_prefix_selected_before_normalization_then_sorted_by_id(self):
        ids = np.array([[8, 2, 1, -1], [1, -1, -1, -1], [-1, -1, -1, -1]])
        vals = np.array([[4, 3, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=np.float32)
        narrow = enc.normalized_prefix(ids, vals, 2, 10)
        wide = enc.normalized_prefix(ids, vals, 4, 10)
        np.testing.assert_array_equal(narrow.indices, [[2, 8], [1, -1], [-1, -1]])
        np.testing.assert_array_equal(wide.indices[0], [1, 2, 8, -1])
        np.testing.assert_allclose(narrow.values, [[0.6, 0.8], [1, 0], [0, 0]])
        np.testing.assert_allclose(wide.values[0], [1, 3, 4, 0] / np.sqrt(26))

    def test_native_minimum_is_on_post_l2_values(self):
        code = enc.normalized_prefix(np.array([[0, 1, 2]]),
                                     np.array([[10, 5e-8, 1e-14]], np.float32), 3, 10)
        np.testing.assert_array_equal(code.indices, [[0, -1, -1]])
        np.testing.assert_array_equal(code.values, [[1, 0, 0]])

    def test_beir_full_corpus_title_and_test_qrels(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.zip"
            with ZipFile(path, "w") as archive:
                corpus = [{"_id": "p1", "title": " A title ", "text": " Text "},
                          {"_id": "p2", "title": "", "text": "second"}]
                archive.writestr("fixture/corpus.jsonl", "\n".join(map(json.dumps, corpus)))
                queries = [{"_id": str(i), "text": f"query {i}"} for i in [3, 1, 2]]
                archive.writestr("fixture/queries.jsonl", "\n".join(map(json.dumps, queries)))
                archive.writestr("fixture/qrels/test.tsv", "query-id\tcorpus-id\tscore\n"
                                 "2\tp2\t0\n2\tp1\t2\n1\tp2\t1\n")
            data = enc.load_beir(path, "fixture")
            self.assertEqual(data.documents, [("p1", "A title Text"), ("p2", "second")])
            self.assertEqual(data.queries, [("1", "query 1"), ("2", "query 2")])
            self.assertEqual(data.qrels["2"], {"p2": 0, "p1": 2})

    def test_cache_reuses_complete_batches_and_resumes(self):
        seen = []

        def fake(texts):
            seen.extend(texts)
            return [(np.array([[2, -1]], np.int16), np.array([[1., 0.]], np.float32))
                    for _ in texts]

        with tempfile.TemporaryDirectory() as d:
            rows = [(str(i), str(i)) for i in range(3)]
            root = Path(d)
            paths = enc.encode_cached(root, rows, fake, width=2, chunk_size=2)
            self.assertEqual(seen, ["0", "1", "2"])
            self.assertEqual([len(enc.read_batch(p)) for p in paths], [2, 1])
            paths[-1].unlink()
            enc.encode_cached(root, rows, fake, width=2, chunk_size=2)
            self.assertEqual(seen, ["0", "1", "2", "2"])


if __name__ == "__main__":
    unittest.main()
