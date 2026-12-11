# Latent IDF for exact SSR-tok MaxSim

## Plan fixed before evaluating retrieval results

- Evaluate the full official BEIR NFCorpus and SciFact collections with their test qrels. Encode each corpus row as stripped title + one space + stripped text (omit the separator if either is empty). Evaluate test queries with positive judgments; include all test qrel grades in the graded calculation. Do not select or tune by results.
- Use `Y-Research-Group/SSR/SSR-tok` at revision `54e943c4244da811b33e4cf1e914eea7106673b4`, trained K32, with the legacy `non-cls` patch, query/document limits 192/512, no query expansion and no CLS SAE. Require parity against the native K32 encoder on real examples before collecting results. The historical NFCorpus bundle manifest does not prove a specific model revision and cannot recover ranks 33–128.
- For each support K independently, count distinct corpus documents with a positive activation for each latent. Set `w_K(u) = 1 + ln((N+1)/(df_K(u)+1))`, using no query or judgment data. Use the same token codes in both arms. One-sided query multiplication happens after per-token L2 normalization, with no renormalization. This formula favors rare latents *relative* to ubiquitous latents; absolute weights are at least 1.
- Compute exact Eq. 4 over the whole corpus: sum shared latent products on the *same* query/document token pair, take the best document token for each query token, then sum across query tokens. No candidate stage. Use float32 and resolve exactly equal scores by ascending lexicographic external document ID. Primary nDCG@10 follows BEIR's `ndcg_cut.10` linear graded gain, with discount `1/log2(rank+1)`; binary `rel > 0` is separate. Also report Recall@100 (binary), paired 95% percentile bootstrap intervals (10,000 query resamples, seed 42), and per-query deltas.
- Stage A is K32. For Stage B, take nested prefixes of one wider encode, ordered by descending SAE preactivation with ascending latent ID at exact ties; clip nonpositive values, reproduce the native post-L2 sparse cutoff, and L2-normalize each K independently. Sort active latents by ID for accumulation as in native K32 packing. Compare paired IDF gains at K64/128 minus the gain at K32; report prevalence and raw activation magnitude by added rank band. This is a fixed-checkpoint inference experiment, not evidence about separately trained models or a causal explanation of the paper's plateau.
- Record one-time encoding and cold posting preparation separately from warm CPU scoring; report postings traversed (including repeated active latents across query tokens). Same-K arms traverse the same postings. Timings are local measurements, not comparisons with prior GPU jobs.

## Implementation and verification plan

1. `tests/test_latent_idf.py`: red/green tests for unique document DF, unit/weighted exact oracle parity, zero matches, ranking ties, linear gain, and paired deltas. `src/latent_idf.py` will use the shared exact posting scorer read-only.
2. `tests/test_latent_idf_encoding.py`: red/green tests for stable rank ties, nested support and normalization, BEIR loader, and resumable batch cache. `scripts/run_latent_idf.py` and `src/latent_idf_encoding.py` will prepare the pinned encoder, run a small real smoke, then run and publish Stage A before wider CPU scoring. Cache raw codes by model, encoding settings, data digests and maximum K.
3. Keep actual smoke and full results separate; record exact commands and dataset sizes. Restart scoring from the dedicated cache without another encode. Leave the concurrent MS MARCO code and jobs untouched.

## Reproduce the build and evaluation

The private build uses CUDA device 0 even when the machine has two GPUs. Pass `--owner` as the authenticated Kaggle account. Do not put an API token in the source, metadata, or report.

Using `Experiments/.venv` from the workspace root:

```shell
python -m unittest Experiments.tests.test_latent_idf Experiments.tests.test_latent_idf_encoding Experiments.tests.test_latent_idf_artifact Experiments.tests.test_ssr_posting_search
python Experiments/tests/test_kaggle_install.py
python -m Experiments.scripts.kaggle_beir_latent_idf --smoke --skip-install --device cpu --root Experiments/cache/latent-idf --upstream Experiments/cache/ssr-release-423d617 --model-cache Experiments/cache/msmarco-models
python -m Experiments.scripts.stage_beir_latent_idf --owner AUTHORIZED_OWNER --output Experiments/cache/latent-idf/kaggle-stage
```

After publication, obtain `package.json` and all `index.part*.bin` from the **same authenticated private dataset version**. The kernel's `beir_latent_idf_build.json` records that submission's package manifest SHA-256 and parity/count checks. Restore and score locally:

```shell
python -m Experiments.scripts.run_latent_idf restore PATH_TO_PARTS Experiments/cache/latent-idf/full-bundle
python -m Experiments.scripts.run_latent_idf verify Experiments/cache/latent-idf/full-bundle Experiments/cache/latent-idf/data
python -m Experiments.scripts.run_latent_idf score Experiments/cache/latent-idf/full-bundle Experiments/results/beir_latent_idf_full.json --supports 32
python -m Experiments.scripts.run_latent_idf score Experiments/cache/latent-idf/full-bundle Experiments/results/beir_latent_idf_full.json --supports 32 64 128
```

The bundle's K32 postings are columnar (`offsets`, `docs`, `tokens`, `values`).
K32 query and document codes are derived from the first 32 slots of the same stored ranked rows used for K64/128. `ids.json` gives the row-to-BEIR-ID mapping; `qrels.json` preserves explicit grade-zero and positive graded judgments for the test queries. `manifest.json` checksums every split file; restoration checks both the multipart checksums and the extracted files.

Local smoke reports: `Experiments/results/beir_latent_idf_smoke.json` (encoding, native K32 parity and package roundtrip) and `Experiments/results/beir_latent_idf_score_smoke.json` (paired execution at all three K values on just two queries per dataset). The smoke is not a retrieval result for either full collection.

The official NFCorpus input was checked against the locally available historical MTEB input: all 3,633 document texts and IDs, 323 test query texts and IDs, and all 12,334 judgments match. The BEIR grades split into 11,758 grade-1 and 576 grade-2 pairs. The historical `0.4286` used binary gain and is a cross-check for the binary column, not the graded primary score. SciFact has 5,183 documents, 300 test queries and 339 grade-1 pairs. Neither split has overlapping query and document IDs.

Checksums of the official archives used for local verification:

- NFCorpus: `efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b`
- SciFact: `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`
