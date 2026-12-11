# SSR-tok on a 500,000-passage MS MARCO slice

This experiment isolates search behavior: all four arms consume the same SSR-tok codes, passage order, query order and relevance labels. Use MS MARCO **Passage v1** dev qrels and native string passage/query IDs. `prepare_msmarco_ssr.py` samples eligible judged dev queries (count and seed are recorded in the manifest), retains every judged passage for those queries, and fills to exactly 500,000 with a uniform seeded reservoir of remaining passages. The same seed, ordered source and source revision are required to reproduce the slice. Keep the final corpus in source order. The slice is conditioned on judgment coverage; it is not an unconditioned sample, full-corpus MS MARCO, a BEIR average or a replication of the paper's headline results.

## What each arm scores
- `exhaustive`: Eq. 4, full K=32 support. A document-ordered merge sums latent products on the same document token, then takes a token max for each query token. One document's token scratch plus one document score vector; no query-token × corpus matrix. No overlap, empty document and empty query all score zero. Ties use ascending internal corpus position.
- `paper_ssrpp`: Eq. 12, strongest four positive activations per query token (ties use lower latent ID) against each document's full-postings neuron maximum `mu`. Keep 2,000, then run the *same* Eq. 4 routine with candidate/posting seeks that jump intervening documents. Zero coarse scores fill unused candidate slots deterministically. Exact coarse top-k does not imply recall of the Eq. 4 top ten.
- `sparse_cache`: released `SSR++`, `SparseMaxSimRetriever.retrieve`: top-8 query codes, released max-product coarse candidate scoring through native chunk indexes, native heap (5,000-document chunks, 2,000 global candidates), and native full-query `maxsim_query_vs_documents` (`torch.sparse.mm`) refinement. The prebuilt chunk arrays replace only the index construction, not search or merging.
- `e2e_index`: released `SSR++`, `ExactSparseMaxSimRetriever.retrieve_from_e2e_index`: global native CPU index, top-8 document/query codes for coarse, nominal 32,768 pool, native max-product refinement. If the pool covers the collection, the release bypasses coarse instead of forcing a two-phase search. Native rank, ties, zeros and filtering are preserved; the release can return fewer than ten results. Identity latent ordering adapts the shared index to the released index view; CPU avoids the additional GPU-specific latent-budget behavior.

The paper and notes describe posting-list blocks of 64. One block's weighted maximum is **not** an upper bound on the additive score. The implementation intersects the validity ranges for the active blocks; at the resulting range end every included term's bound remains valid and every other term has no posting in that range. Only the sum of those weighted maxima may be compared with the heap's threshold, and the heap contains completed Eq. 12 scores. Skip only on strict inequality. This is safe combined block pruning of the paper-aligned score; the scheduling and bounding scheme is an engineering choice, not a claim about the paper's unreleased implementation.

### Pinned release audit

The pinned CPU e2e work builder addresses coarse posting offsets with the **full** index's latent-row map. A real top-8 index with any missing active row can read the wrong postings or raise `IndexError`. We record both active-row counts. If the two-phase path would run and the row IDs differ, the raw arm is blocked and its metrics are `null`; we do not align rows behind the raw label. The actual 2,000-passage fitted smoke has 7,491 full and 6,424 coarse active rows (1,067 full-only). Its 32,768 pool bypasses the coarse path, so that smoke cannot validate raw two-phase e2e.

The pinned CPU release also retains nonzero document scores when work is empty. This can leak across queries in e2e or across chunks within one sparse-cache query. Each native arm runs its own warmup and timed pass without candidate hooks, followed by an untimed pass with the same warmup/query sequence and an independently initialized native cache. The audit captures the actual candidates, checks that the replay reproduces each timed rank, and flags any empty scan that returns with stale totals. Do not mix the arm's caches or reset them between queries: either can change raw behavior. A blocked arm, raw `IndexError`, stale measured scan or replay mismatch suppresses aggregate nDCG, candidate and standard latency metrics for that arm without aborting the other arms. Diagnostic raw rankings and successful-call timings remain clearly labeled; an unavailable rank is `null`, whereas a valid empty result is `[]`.

## Artifact handoff
Use `Experiments/src/ssr_benchmark_artifact.py` for shared mmap output conventions. Bundle layout is `ssr-tok-four-arm-v1`. Pass the root that directly contains `manifest.json`; no original TSVs, model weights, network, GPU or Kaggle writes are needed for score-only use. A matching NFCorpus bundle cannot be substituted. Persist the bundle on an explicitly writable durable store if available, keeping it outside notebook outputs. The scorer opens `.npy` arrays read-only and writes only the requested JSON report.

- Root `manifest.json` identifies release `423d61784ff8200ecb3f83b539fa111d45d604a7`, model `Y-Research-Group/SSR/SSR-tok` at model revision `54e943c4244da811b33e4cf1e914eea7106673b4`, and `legacy_patch=legacy-config-non-cls-v1` (the release requires a compatible module/config and the token-only scope). `identity` also records `n_docs`, `n_latents=16384`, `support=32`, `shard_docs=5000`, `block_size=64`, `native_doc_coarse=8`, `slice_sha256`, and `slice_provenance` including input fingerprint, seed and counts. Keep root `n_docs`, `n_latents`, `max_tokens`, ordered `queries` and ordered `shards` (`[[relative_path, count], ...]`). `selection` stores protocol and coverage, and `qrels` maps native qid → native pid → nonnegative relevance grade. Include build/encode timings, array bytes and posting counts for diagnostics. Publish `manifest.json` **after** all data is complete.
- Each shard has `shard.json` with ordered native passage `ids` and `files` mapping `.npy` names to their byte sizes. `starts.npy` (`int64`, cumulative token counts), `indices.npy` (`int32`, right-padded with `-1`), `forward_values.npy` (`float32`) store packed K=32 codes. Every positive token activation must be retained. Global internal IDs are shard order, then row order. The native sparse-cache chunk size fixes shard boundaries. If the artifact does not retain optional per-shard `full_*` arrays, the scorer derives native chunk arrays from the existing global postings once in scratch space, without re-encoding, rebuilding global postings or writing to the durable artifact. Allow up to approximately `10 × n_postings` bytes of temporary disk and use `--scratch-dir` if system temp is too small.
- `global/`: `global.json` with `files` inventory; full postings (`full_*`) and native top-8 doc postings (`coarse8_*`) use **global** document positions and the same latent IDs as the forward codes. The upstream doc top-8 build helper `_filter_topk_per_coo_row` receives lexicographically sorted `(packed_token_row, latent)` input so tie selection agrees with release coalesced COO. Posting offsets are dense `int64[h+1]` including absent rows; positions/values are `int32` document, `int16` document-token position and `float32` activation, respectively. Within each latent list, sort by document then token. Eq. 12 uses `impact_offsets`, `impact_docs`, `impact_values`, `impact_block_offsets`, `impact_block_max` `.npy` files, where blocks reset at each latent, and one row per document/latent stores its maximum over all token postings.
- `queries/`: the same packed `starts.npy`, `indices.npy`, `forward_values.npy`; `shard.json` (or `queries.json` for the older smoke layout) records its `files` inventory and encode timing. Query rows exactly match root `queries`.

The build helpers publish complete shards atomically and reuse matching ones after interruption. The mmap layout also makes postings available to the two released CPU arms without converting the whole collection into Python objects. Array file sizes in the manifest detect missing or truncated files; copy the entire bundle as one version when transferring it.

## Run and read the results
From the seminar root on Windows with the local experiment environment:

```bash
Experiments/.venv/Scripts/python.exe -m unittest Experiments.tests.test_ssr_posting_search Experiments.tests.test_ssr_msmarco -v
Experiments/.venv/Scripts/python.exe Experiments/tests/test_kaggle_install.py
Experiments/.venv/Scripts/python.exe -m Experiments.scripts.benchmark_ssr_msmarco \
  --stage smoke --cache-dir Experiments/cache/ssr_four_arm_smoke_v2 \
  --results Experiments/results/ssr_four_arm_smoke_v2.json
```

For a validated artifact on a machine with NumPy, Numba, PyTorch, the experiment dependencies, and a clean pinned SSR checkout:

```bash
python -m Experiments.scripts.benchmark_ssr_msmarco \
  --stage score --ssr-root /path/to/clean/SSR --cache-dir /path/to/msmarco-500k-bundle \
  --scratch-dir /path/to/scratch --threads 4 --warmup 3 \
  --results Experiments/results/msmarco-500k-ssr.json
```

Reports include graded nDCG@10 relative to the slice, mean/p50/p95 per single-query search arm, verified candidate counts and recall of exhaustive top-10 where applicable, and Eq. 12 skip counts and refinement latency. Recall includes zero-filled positions when the exact search returns them; that is deterministic but should not be read as positive-overlap recall. All search uses the same CPU/thread budget; the two local arms rotate order and the native arms are timed in separate sequences. Encoding, index build, slice selection and restoring the native chunk layout are reported separately. Mmap warmup is not a guarantee of OS page-cache residency for the full index. Synthetic smoke proves code paths and score parity on a fixture; its scores and timings are **not** MS MARCO results.

For the current Kaggle v3 handoff, the guarded continuation can wait in a detached local process (no Git push):

```bash
Experiments/.venv/Scripts/python.exe -m Experiments.scripts.continue_ssr_benchmark_kaggle --owner OWNER --detach
```

The continuation watches only Task 2's atomic `Experiments/cache/msmarco-kaggle-full-v3-receipt/persistence-receipt.json`; it does not poll, submit or restart the encoder. Check `Experiments/cache/msmarco-kaggle-score-v3/state.json` and `controller.log` for status. Keep the local machine online. The controller checks the v3 receipt against the pinned source/slice, encoder manifest and part inventory, runs the local correctness and install gates, confirms no score kernel exists, and records the one-time launch attempt before submitting. If the POST outcome is ambiguous, it may recover the matching version through a read-only check but will not submit again.

The private CPU job attaches dataset version 1 and verifies the mounted package and every part's content before scoring. It restores under `/tmp` and writes only `msmarco-500k-ssr.json` to `/kaggle/working`. The controller retrieves the exact score kernel version's report to `Experiments/results/kaggle-msmarco-500k-v3/` and verifies its input provenance. Use the `arms` statuses when interpreting results; a blocked or invalid native arm is not a measured zero.
