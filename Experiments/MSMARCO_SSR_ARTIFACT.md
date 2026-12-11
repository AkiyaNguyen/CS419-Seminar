# MS MARCO passage slice and SSR-tok artifact

This is a **judgment-conditioned 500,000-passage slice**, not the full MS MARCO setup from the paper. All four scoring arms should read the same artifact. This workflow prepares, encodes, indexes and verifies; it does not run the benchmark.

## Dataset protocol

Use the official MS MARCO Passage Ranking v1 `collection.tar.gz`, `queries.tar.gz` (`queries.dev.tsv`) and `qrels.dev.tsv` from Microsoft's `msmarcoranking` source. Sample 100 queries with positive dev judgments from lexicographically sorted native query IDs with seed 42. Reserve all judged passages for those queries, including any grade-zero judgments, then uniformly sample distractors without replacement by reservoir sampling in source order using seed `42 XOR 0x5EED`. Emit the union in collection order and preserve original IDs. Judgments for other queries are not used; unjudged is not assumed to be negative in data prep. The official corpus must have 8,841,823 distinct native IDs in the range `0…8,841,822`. Duplicate or missing corpus IDs, missing query text, lost judgments or a query without positives are errors.

The verified 500k slice contains 104 judged passages and 499,896 distractors. Its normalized corpus TSV SHA-256 is `6e6327f55bec5367e58e94bc943f3b495d5866e716ca064497234a1bd111f7b9` and is pinned along with the three official input file digests.

Run from the seminar root with `Experiments/.venv` active locally:

```shell
python -m Experiments.scripts.prepare_msmarco_ssr --sources Experiments/cache/msmarco-official --download --output Experiments/cache/msmarco-500k-dev42/slice
python -m Experiments.scripts.build_msmarco_ssr build --slice Experiments/cache/msmarco-500k-dev42/slice --output Experiments/cache/msmarco-500k-dev42/index --ssr-root Experiments/cache/ssr-release-423d617 --model-cache Experiments/cache/msmarco-models --device cuda:0
python -m Experiments.scripts.build_msmarco_ssr verify Experiments/cache/msmarco-500k-dev42/index
```

Keep the build on a large local disk or use Kaggle for GPU encoding. The local CPU environment is for small smoke tests only.

## Task 1 reader contract

`ssr-tok-four-arm-v1` is the format read by Task 1's score-only CLI. Use the restored bundle root as its `--cache-dir`. `manifest.json` binds the source archive SHA-256 digests, slice TSV digest, canonical sample parameters, query IDs/texts/qrels and shard order. Each `shard-0000000`-style directory holds its `shard.json` native IDs in row order plus mmap-able `starts.npy`, `indices.npy` and `forward_values.npy` arrays. Cumulative shard offsets convert each local row to a global row. `queries/` holds ordered forward query codes. Bulk passage text is not packaged; regenerate it from the official source inputs if needed.

`global/` stores separate latent-offset, document-row, token-position and activation columns for full and upstream coarse-8 postings, plus the full-code per-(latent, document) max impacts and block bounds. The build reuses Task 1's existing layout helpers and upstream COO top-8 filtering; no scoring run is needed to create these. Values and model compute are float32. Forward latent IDs and document row IDs are int32; token positions in the index are int16. The model uses `Y-Research-Group/SSR/SSR-tok` at Hugging Face revision `54e943c4244da811b33e4cf1e914eea7106673b4`, SSR code `423d61784ff8200ecb3f83b539fa111d45d604a7`, and the documented legacy config patch (`token_scope=non-cls`, import path, removal of two unsupported config keys). Query/document length caps are 192/512, no query expansion, 16,384 latents and 32 SAE slots before the upstream sparse conversion. Manifest fields record encoding settings.

Each 5,000-document forward shard is independently validated and renamed into place. A retry in the **same cache filesystem** resumes from verified forward shards without re-encoding them. Temporary shards used for posting merge are discarded once their global columns exist and are checksummed. The completion manifest is published only after validation. Kaggle `/tmp` is ephemeral across separate sessions; it is not a remote checkpoint store.

## Kaggle and private persistence

Run `python Experiments/tests/test_kaggle_install.py` immediately before each launch. Use `stage_msmarco_kaggle` to assemble the local sources as one private CLI job; no GitHub push is needed:

```shell
python -m Experiments.scripts.stage_msmarco_kaggle --owner OWNER --mode smoke --output Experiments/cache/msmarco-kaggle-smoke
kaggle kernels push -p Experiments/cache/msmarco-kaggle-smoke --accelerator NvidiaTeslaT4 -t 3600
```

The accelerator may provision a T4 pair; the code masks all but GPU 0 and checks it is a T4. All code, models, dataset input and index files live under `/tmp`; `/kaggle/working` only holds the small JSON report. The smoke encodes 2,000 passages and 10 queries, measures the resource budget, and attempts a private Kaggle Dataset upload through KaggleHub. If Kaggle requires a write credential, attach a Kaggle Secret named `MSMARCO_KAGGLE_API_TOKEN` to the private kernel. Never put a token in the script, metadata, report or chat. The smoke and full datasets use distinct owner-scoped slugs `msmarco-ssr-tok-dev42-smoke-v1` and `msmarco-ssr-tok-dev42-500k-v1`.

Before full launch, confirm the smoke dataset is private, download and restore the smoke package, and confirm the projection fits the T4 runtime and disk budget. Pass the verified SHA-256 of the uploaded smoke `package.json` and the report's `projection.recommended_min_free_bytes` as `--proof` and `--min-free-bytes` to the stager with `--mode full`. Use a fresh staging directory and the **same** kernel slug so any attached Secret stays with the kernel. Treat Kaggle upload completion and dataset readiness as separate states. For handoff, record the private dataset version, `package.json` digest and slice digest.

`verify_msmarco_kaggle` checks a version-specific run, privacy, dataset readiness, package digest and all remote part sizes without transferring the full index. It writes a receipt only when every check passes. Use the restore command below to check each part's bytes.

Download or attach the recorded private dataset version, then restore and verify it:

```shell
python -m Experiments.scripts.package_msmarco_ssr restore /path/to/private-dataset /path/to/index
python -m Experiments.scripts.build_msmarco_ssr verify /path/to/index
```

The package stores a lossless compressed index as `index.partNNNNN.bin` (maximum 512 MiB each) with per-part size/digest checks in `package.json`. Restore checks the manifest, array and shard metadata digests and publishes the index atomically. A passed `verify_msmarco_kaggle` writes its receipt under the cache directory named in that command. Dataset slugs stay owner-scoped and private; pass the authenticated account with `--owner` and do not record the API token in source or in this file.
