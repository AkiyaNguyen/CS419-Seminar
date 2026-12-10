"""Exact MaxSim accumulated while scanning posting lists."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_index_maxsim.py"


def load_experiment():
    spec = importlib.util.spec_from_file_location("compare_index_maxsim", SCRIPT)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_overlap_token_scores_exact_not_index() -> None:
    experiment = load_experiment()
    query = experiment._pack([[(0, 0.8), (1, 0.6)]])
    overlap = experiment._pack([[(0, 0.5), (1, 0.5)]])
    index = experiment.build_chunk_index([overlap], n_latents=query.n_latents, block_size=512)
    scores = experiment.exact_maxsim_from_index(query, index, n_docs=1, max_tokens=1)
    assert abs(float(scores[0]) - 0.7) < 1e-4
    index_score = float(experiment.index_score_vector(query, index, 1)[0])
    assert abs(index_score - 0.4) < 1e-4


def test_four_doc_smoke_matches_maxsim_pair() -> None:
    experiment = load_experiment()
    query = experiment._pack([[(0, 0.8), (1, 0.6)]])
    docs = [
        experiment._pack([[(0, 0.5), (1, 0.5)]]),
        experiment._pack([[(0, 0.6)]]),
        experiment._pack([[(1, 0.5)]]),
        experiment._pack([[(0, 0.25)], [(1, 0.25)]]),
    ]
    index = experiment.build_chunk_index(docs, n_latents=query.n_latents, block_size=512)
    scores = experiment.exact_maxsim_from_index(query, index, n_docs=len(docs), max_tokens=2)
    expected = np.asarray(
        [experiment.maxsim_pair(query, doc) for doc in docs],
        dtype=np.float32,
    )
    assert np.allclose(scores, expected, atol=1e-4)
    assert np.allclose(scores, np.asarray([0.7, 0.48, 0.3, 0.2], dtype=np.float32), atol=1e-4)


def test_random_corpus_matches_maxsim_pair() -> None:
    experiment = load_experiment()
    rng = np.random.default_rng(0)
    n_latents = 64
    n_docs = 25
    docs = []
    for _ in range(n_docs):
        n_tokens = int(rng.integers(1, 9))
        rows = []
        for _token in range(n_tokens):
            latents = rng.choice(n_latents, size=4, replace=False)
            values = rng.random(4).astype(np.float32) + 0.05
            rows.append(list(zip(latents.tolist(), values.tolist())))
        docs.append(experiment._pack(rows, n_latents=n_latents))
    query = experiment._pack(
        [
            list(
                zip(
                    rng.choice(n_latents, size=4, replace=False).tolist(),
                    (rng.random(4).astype(np.float32) + 0.05).tolist(),
                )
            ),
            list(
                zip(
                    rng.choice(n_latents, size=4, replace=False).tolist(),
                    (rng.random(4).astype(np.float32) + 0.05).tolist(),
                )
            ),
        ],
        n_latents=n_latents,
    )
    max_tokens = max(doc.n_tokens for doc in docs)
    index = experiment.build_chunk_index(docs, n_latents=n_latents, block_size=512)
    scores = experiment.exact_maxsim_from_index(
        query, index, n_docs=n_docs, max_tokens=max_tokens
    )
    expected = np.asarray(
        [experiment.maxsim_pair(query, doc) for doc in docs],
        dtype=np.float32,
    )
    assert np.allclose(scores, expected, atol=1e-4)


def test_missing_latent_stays_zero() -> None:
    experiment = load_experiment()
    query = experiment._pack([[(3, 0.5)]])
    doc = experiment._pack([[(1, 0.9)]])
    index = experiment.build_chunk_index([doc], n_latents=query.n_latents, block_size=512)
    scores = experiment.exact_maxsim_from_index(query, index, n_docs=1, max_tokens=1)
    assert float(scores[0]) == 0.0


def main() -> None:
    test_overlap_token_scores_exact_not_index()
    test_four_doc_smoke_matches_maxsim_pair()
    test_random_corpus_matches_maxsim_pair()
    test_missing_latent_stays_zero()
    print("posting exact MaxSim tests PASS")


if __name__ == "__main__":
    main()
