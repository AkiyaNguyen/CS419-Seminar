# Experiments

Implementation, unit tests, and empirical verification for the IR Seminar track.

## Layout

- `src/` — Reusable modules (encoders, late-interaction scorers, indexing/routing, compression).
- `tests/` — Shape, scoring-equivalence, and regression tests.
- `scripts/` — Diagnostic/synthetic experiments and training or indexing runs.
- `demo/` — Localhost SSR-tok retrieval UI. See [demo/README.md](demo/README.md).
- `configs/` — YAML/JSON experiment configurations.
- `results/` — Summary plots and metric tables (avoid committing large checkpoints or indexes).

## Reusable NFCorpus index

The SSR-tok inverted index for NFCorpus test is built once. Later notebooks attach the private dataset named by `DATASET_SLUG` in `scripts/nfcorpus_index.py` and pass that mount as `--index-dir`. A downloaded copy lives at `Experiments/cache/nfcorpus_ssr_index` and is not committed. The bundle holds columnar postings, the sparse query and corpus codes, ids, and qrels. It matches checkpoint `SSR-tok`, `token_scope=non-cls`, and `block_size=512`.

## Four-arm SSR-tok experiment

The full comparison uses **500,000 MS MARCO Passage v1 documents**, not the full collection. See [the benchmark and artifact contract](ssr_msmarco.md) for the slice protocol, search arms, score-only reuse, and local smoke commands.
