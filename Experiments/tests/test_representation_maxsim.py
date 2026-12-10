"""Local tests for the three-arm exact-MaxSim experiment."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "compare_representation_maxsim.py"
)
KAGGLE_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "kaggle_representation_maxsim.py"
)


def load_experiment():
    spec = importlib.util.spec_from_file_location("compare_representation_maxsim", SCRIPT)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_kaggle_runner():
    spec = importlib.util.spec_from_file_location("kaggle_representation_maxsim", KAGGLE_SCRIPT)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {KAGGLE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dense_maxsim_sums_query_token_best_matches() -> None:
    experiment = load_experiment()
    query = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    document = np.asarray([[0.8, 0.1], [0.2, 0.7]], dtype=np.float32)
    assert math.isclose(experiment.dense_maxsim_pair(query, document), 1.5)


def test_decoder_geometry_can_reverse_sparse_ranking() -> None:
    experiment = load_experiment()
    decoder_rows = np.asarray(
        [[1.0, 0.0], [0.9, math.sqrt(0.19)]],
        dtype=np.float32,
    )
    query_indices = np.asarray([[0]], dtype=np.int32)
    query_values = np.asarray([[1.0]], dtype=np.float32)
    positive_indices = np.asarray([[1]], dtype=np.int32)
    positive_values = np.asarray([[1.0]], dtype=np.float32)
    negative_indices = np.asarray([[0]], dtype=np.int32)
    negative_values = np.asarray([[0.6]], dtype=np.float32)

    query_decoded = experiment.decode_compact_rows(
        query_indices, query_values, decoder_rows, normalize=False
    )
    positive_decoded = experiment.decode_compact_rows(
        positive_indices, positive_values, decoder_rows, normalize=False
    )
    negative_decoded = experiment.decode_compact_rows(
        negative_indices, negative_values, decoder_rows, normalize=False
    )

    sparse_positive = experiment.compact_sparse_maxsim_pair(
        query_indices, query_values, positive_indices, positive_values
    )
    sparse_negative = experiment.compact_sparse_maxsim_pair(
        query_indices, query_values, negative_indices, negative_values
    )
    decoded_positive = experiment.dense_maxsim_pair(query_decoded, positive_decoded)
    decoded_negative = experiment.dense_maxsim_pair(query_decoded, negative_decoded)

    assert sparse_positive == 0.0
    assert math.isclose(sparse_negative, 0.6, rel_tol=1e-6)
    assert math.isclose(decoded_positive, 0.9, rel_tol=1e-6)
    assert math.isclose(decoded_negative, 0.6, rel_tol=1e-6)
    assert decoded_positive > decoded_negative


def test_metrics_keep_graded_ndcg_and_binary_cutoffs_separate() -> None:
    experiment = load_experiment()
    query_ids = ["q1"]
    ranked = [[("d1", 2.0), ("d2", 1.0), ("d3", 0.5)]]
    qrels = {"q1": {"d2": 2, "d1": 1, "d4": 1}}

    metrics = experiment.compute_metrics(query_ids, ranked, qrels)

    expected_dcg = 1.0 + 2.0 / math.log2(3.0)
    expected_idcg = 2.0 + 1.0 / math.log2(3.0) + 1.0 / math.log2(4.0)
    assert math.isclose(metrics["ndcg@10_graded"], expected_dcg / expected_idcg)
    expected_binary_idcg = 1.0 + 1.0 / math.log2(3.0) + 1.0 / math.log2(4.0)
    expected_binary_dcg = 1.0 + 1.0 / math.log2(3.0)
    assert math.isclose(metrics["ndcg@10_binary"], expected_binary_dcg / expected_binary_idcg)
    assert metrics["mrr@10"] == 1.0
    assert math.isclose(metrics["recall@10"], 2.0 / 3.0)
    assert math.isclose(metrics["recall@100"], 2.0 / 3.0)


def test_optional_limit_keeps_full_input_at_zero() -> None:
    experiment = load_experiment()
    values = ["a", "b", "c"]
    assert experiment.apply_limit(values, 0) == values
    assert experiment.apply_limit(values, 2) == ["a", "b"]


def test_kaggle_runner_targets_full_representation_experiment() -> None:
    runner = load_kaggle_runner()
    command = runner.experiment_command(
        python="python",
        results=Path("/kaggle/working/result.md"),
        cache_dir=Path("/tmp/cache"),
        device="cuda",
    )
    assert command[1].endswith("compare_representation_maxsim.py")
    assert "--stage" in command and "all" in command
    assert "--max-queries" not in command
    assert "--max-docs" not in command


def test_topk_overlap_uses_available_depth_for_small_smoke_corpus() -> None:
    experiment = load_experiment()
    assert experiment.topk_overlap({0, 1}, {0, 1}, depth=2) == 1.0
    assert experiment.topk_overlap({0}, {1}, depth=2) == 0.0


def test_score_storage_preserves_float32_precision() -> None:
    experiment = load_experiment()
    rows = np.asarray([[1.0001, 0.0001]], dtype=np.float64)
    stored = experiment.as_score_rows(rows)
    assert stored.dtype == np.float32
    assert stored[0, 0] != np.asarray(rows, dtype=np.float16)[0, 0]


def main() -> None:
    test_dense_maxsim_sums_query_token_best_matches()
    test_decoder_geometry_can_reverse_sparse_ranking()
    test_metrics_keep_graded_ndcg_and_binary_cutoffs_separate()
    test_optional_limit_keeps_full_input_at_zero()
    test_kaggle_runner_targets_full_representation_experiment()
    test_topk_overlap_uses_available_depth_for_small_smoke_corpus()
    test_score_storage_preserves_float32_precision()
    print("representation MaxSim tests PASS")


if __name__ == "__main__":
    main()
