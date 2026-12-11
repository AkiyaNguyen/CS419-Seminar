"""Round-trip the NFCorpus index bundle without loading SSR."""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "nfcorpus_index.py"
KAGGLE = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_build_nfcorpus_index.py"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Row:
    def __init__(self, indices: np.ndarray, values: np.ndarray, n_latents: int) -> None:
        self.indices = indices
        self.values = values
        self.n_latents = n_latents
        self.n_tokens = int(indices.shape[0])
        self.k = int(indices.shape[1])


class _Compact:
    def __init__(self) -> None:
        self.latent_ids = np.array([1, 3], dtype=np.int32)
        self.offsets = np.array([0, 2, 3], dtype=np.int64)
        self.doc_idx = np.array([0, 1, 0], dtype=np.int32)
        self.token_idx = np.array([0, 4, 1], dtype=np.int16)
        self.values = np.array([0.5, 0.25, 0.125], dtype=np.float32)


class _Index:
    def __init__(self) -> None:
        self.n_latents = 8
        self.block_size = 512
        self.n_docs = 2
        self.compact = _Compact()


def test_bundle_roundtrip() -> None:
    store = load_module(SCRIPT, "nfcorpus_index_under_test")
    queries = [
        _Row(
            np.array([[1, -1], [3, 1]], dtype=np.int32),
            np.array([[0.5, 0.0], [0.25, 0.5]], dtype=np.float32),
            8,
        )
    ]
    corpus = [
        _Row(np.array([[1, 3]], dtype=np.int32), np.array([[0.5, 0.25]], dtype=np.float32), 8),
        _Row(np.array([[1]], dtype=np.int32), np.array([[0.25]], dtype=np.float32), 8),
    ]
    relevant = {"q0": {"d1": 2, "d0": 1}}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        qrels = root / "test.tsv"
        qrels.write_text("query-id\tcorpus-id\tscore\nq0\td0\t1\n", encoding="utf-8")
        dest = root / "bundle"
        store.save_bundle(
            dest,
            index=_Index(),
            queries=queries,
            corpus=corpus,
            query_ids=["q0"],
            corpus_ids=["d0", "d1"],
            relevant=relevant,
            qrels_path=qrels,
            model_note="test note",
            ssr_commit="abc",
        )
        manifest = store.read_manifest(dest)
        assert manifest["layout"] == store.LAYOUT
        assert manifest["n_docs"] == 2
        assert manifest["n_queries"] == 1
        assert manifest["n_postings"] == 3
        assert manifest["block_size"] == 512
        with np.load(dest / store.POSTINGS) as postings:
            assert postings["token_idx"].dtype == np.int16
            assert postings["values"].dtype == np.float32
            assert int(postings["n_latents"]) == 8
        with np.load(dest / store.QUERIES) as sparse:
            assert sparse["indices"].shape[0] == 1
            assert int(sparse["lengths"][0]) == 2
        with np.load(dest / store.IDS, allow_pickle=True) as ids:
            assert ids["corpus_ids"].tolist() == ["d0", "d1"]
        loaded = json.loads((dest / store.RELEVANT).read_text(encoding="utf-8"))
        assert loaded["q0"]["d1"] == 2
        assert (dest / store.QRELS).read_text(encoding="utf-8").startswith("query-id")


def test_kaggle_builder_keeps_index_in_working_and_cache_in_tmp() -> None:
    runner = load_module(KAGGLE, "kaggle_build_nfcorpus_index_under_test")
    command = runner.build_command(
        python="python",
        output=Path("/kaggle/working/nfcorpus_ssr_index"),
        cache_dir=Path("/tmp/ssr_nfcorpus"),
        device="cuda",
    )
    normalized = [part.replace("\\", "/") for part in command]
    assert normalized[2].endswith("build_nfcorpus_index.py")
    assert "/kaggle/working/nfcorpus_ssr_index" in normalized
    assert "/tmp/ssr_nfcorpus" in normalized
    joined = " ".join(normalized)
    assert "/kaggle/working/ssr" not in joined
    defaults = runner.make_parser().parse_args([])
    output_default = str(defaults.output).replace("\\", "/")
    cache_default = str(defaults.cache_dir).replace("\\", "/")
    assert output_default.endswith("/kaggle/working/nfcorpus_ssr_index")
    assert cache_default.endswith("/tmp/ssr_nfcorpus")


def main() -> None:
    test_bundle_roundtrip()
    test_kaggle_builder_keeps_index_in_working_and_cache_in_tmp()
    print("nfcorpus index tests PASS")


if __name__ == "__main__":
    main()
