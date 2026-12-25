# CS419 Seminar — late interaction and sparse multi-vector retrieval

Research code for exact token MaxSim, SSR posting search, latent IDF, and the representation comparison. The writeup is `Experiments/results/experiment_report.pdf`.

A localhost SSR-tok demo (exact MaxSim, K=32, SciFact and NFCorpus) is in `Experiments/demo/`. Start instructions, required local artifacts, and tests are in [`Experiments/demo/README.md`](Experiments/demo/README.md).

## Layout

- `Experiments/src/` — scorers and on-disk artifacts
- `Experiments/scripts/` — prepare, encode, score, and private-job staging
- `Experiments/tests/` — unit tests
- `Experiments/demo/` — localhost retrieval UI
- `Experiments/ssr_msmarco.md`, `Experiments/MSMARCO_SSR_ARTIFACT.md`, `Experiments/LATENT_IDF.md` — protocols

Indexes, caches, result JSON, the local virtualenv, and Kaggle credentials stay on disk. They are listed in `.gitignore`. Clone SSR at `423d61784ff8200ecb3f83b539fa111d45d604a7` into `external/SSR` when a script needs the upstream checkout.

## Tests

From this directory, with `Experiments/.venv`:

```bash
Experiments/.venv/Scripts/python.exe -m unittest discover -s Experiments/tests -v
Experiments/.venv/Scripts/python.exe Experiments/tests/test_kaggle_install.py
```

On Linux or macOS the interpreter is `Experiments/.venv/bin/python`. Run commands from the repository root so `Experiments` imports resolve.

Kaggle staging scripts take `--owner` for the authenticated account. Do not put an API token in source, kernel metadata, or a report.
