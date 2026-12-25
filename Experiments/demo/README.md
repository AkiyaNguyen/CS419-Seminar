# SSR-tok localhost demo

Browser UI for **SSR-tok** retrieval on the official BEIR **SciFact** and **NFCorpus** test collections. Ranking is **exact sparse token MaxSim** at **K=32**: the same scorer used in the latent-IDF experiments. Sample chips reuse cached query codes from the prebuilt bundle. A typed query is encoded live with the released checkpoint.

This demo is meant to run on a teammate machine after the repo is cloned. Indexes, BEIR zips, the SSR-tok checkpoint, and the upstream SSR checkout stay **off git**.

## What you need

| Piece | Where it lives | In git? |
| --- | --- | --- |
| Demo code and UI | `Experiments/demo/`, `Experiments/scripts/demo_server.py` | yes |
| Python env | `Experiments/.venv` | no |
| Latent-IDF bundle | `Experiments/cache/latent-idf/bundle-v1/` | no (~2.6 GB) |
| BEIR archives | `Experiments/cache/latent-idf/data/{scifact,nfcorpus}.zip` | no |
| Upstream SSR | `external/SSR` at `423d61784ff8200ecb3f83b539fa111d45d604a7` | no (`external/` is gitignored) |
| SSR-tok weights | `Experiments/cache/msmarco-models/SSR-tok-patched/` | no (~470 MB) |

Sample-chip search needs the bundle and both BEIR zips. Typed queries also need `external/SSR`, PyTorch, and the SSR-tok checkpoint.

The local smoke env used for this seminar is `Experiments/.venv` with CPU torch `2.6.0`. Do not pip into base Miniconda.

## 1. Clone and Python env

From the repository root:

```powershell
git clone https://github.com/AkiyaNguyen/CS419-Seminar.git
cd CS419-Seminar
```

If `Experiments/.venv` is missing, create it and install the packages the demo imports (`numpy`, `numba`, and for typed queries `torch`, `transformers`, `huggingface_hub`, `sentence-transformers`):

```powershell
python -m venv Experiments\.venv
Experiments\.venv\Scripts\python.exe -m pip install --upgrade pip
Experiments\.venv\Scripts\python.exe -m pip install numpy numba torch transformers huggingface_hub sentence-transformers
```

On Linux or macOS the interpreter is `Experiments/.venv/bin/python`.

## 2. Upstream SSR (typed queries)

Sample chips do not load the model. The first typed query does, and it requires a clean checkout of the pinned SSR revision:

```powershell
git clone https://github.com/Y-Research-SBU/SSR.git external/SSR
git -C external/SSR checkout 423d61784ff8200ecb3f83b539fa111d45d604a7
```

If `HEAD` is not that commit, or `ssr/` has local edits, the encoder raises `expected a clean SSR 423d61784ff8200ecb3f83b539fa111d45d604a7 checkout`.

## 3. BEIR zips

The demo reads titles, document text, and test queries from the official archives. It does **not** download them at startup.

```powershell
New-Item -ItemType Directory -Force Experiments\cache\latent-idf\data | Out-Null
Invoke-WebRequest https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip -OutFile Experiments\cache\latent-idf\data\scifact.zip
Invoke-WebRequest https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip -OutFile Experiments\cache\latent-idf\data\nfcorpus.zip
```

Linux / macOS:

```bash
mkdir -p Experiments/cache/latent-idf/data
curl -L -o Experiments/cache/latent-idf/data/scifact.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
curl -L -o Experiments/cache/latent-idf/data/nfcorpus.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip
```

SHA-256 of the archives used to build the bundle (see `Experiments/LATENT_IDF.md`):

- SciFact: `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`
- NFCorpus: `efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b`

If a zip is missing, search and dataset listing fail with `FileNotFoundError: missing BEIR archive: ...`.

## 4. Latent-IDF bundle (`bundle-v1`)

The demo opens:

```
Experiments/cache/latent-idf/bundle-v1/
  manifest.json
  scifact/{split.json,ids.json,qrels.json,k32/,queries/,docs/}
  nfcorpus/{split.json,ids.json,qrels.json,k32/,queries/,docs/}
```

That directory is gitignored. Copy it from a teammate who already built or restored it, keeping the same layout. If you restored the latent-IDF parts to another folder (for example `Experiments/cache/latent-idf/full-bundle`), either copy that tree to `bundle-v1` or pass `--bundle` when starting the server.

How the bundle is produced is documented in `Experiments/LATENT_IDF.md`: encode both collections with SSR-tok, pack K=32 postings, restore from the private Kaggle parts. Rebuilding needs a GPU job and is not required if you already have `bundle-v1`.

If the bundle is missing, the server exits while warming SciFact. `open_split` cannot read `bundle-v1/scifact/split.json` (`FileNotFoundError`). The UI never comes up.

## 5. SSR-tok checkpoint (typed queries)

Checkpoint: Hugging Face `Y-Research-Group/SSR`, subfolder `SSR-tok`, revision `54e943c4244da811b33e4cf1e914eea7106673b4`.

Preferred cache: `Experiments/cache/msmarco-models/SSR-tok-patched/`. If that folder is absent, the first typed query downloads `SSR-tok` into `Experiments/cache/msmarco-models/hf/`, applies the legacy `token_scope=non-cls` patch, and writes `SSR-tok-patched`. Sample chips never touch the checkpoint.

## Start the server

From the **repository root**. Sample search works on CPU and does not load the model.

Windows PowerShell:

```powershell
$env:PYTHONPATH = (Get-Location).Path
Experiments\.venv\Scripts\python.exe Experiments\scripts\demo_server.py --host 127.0.0.1 --port 8765
```

Linux / macOS:

```bash
export PYTHONPATH="$(pwd)"
Experiments/.venv/bin/python Experiments/scripts/demo_server.py --host 127.0.0.1 --port 8765
```

Wait for `SSR-tok demo ready at http://127.0.0.1:8765/`, then open that URL. Startup warms the SciFact bundle (postings + corpus text). Opening the page also loads NFCorpus.

Useful flags:

```text
--device cpu          default; cuda:0 if a GPU is available for typed queries
--bundle PATH         override Experiments/cache/latent-idf/bundle-v1
--data PATH           override Experiments/cache/latent-idf/data
--model-cache PATH    override Experiments/cache/msmarco-models
--port 8765
```

Stop with Ctrl+C.

## Using the UI

1. Pick **SciFact** or **NFCorpus**.
2. Click a **sample query** chip. This uses cached query codes, so it is fast and does not load SSR-tok. Test-set samples show a **Relevant** badge on judged hits and a count of relevant documents in the top 10.
3. Or type a short query and press Search / Enter. The **first** typed query loads SSR-tok on CPU (tens of seconds on a laptop). Later typed queries reuse the loaded model. Custom queries have no qrels, so relevance badges stay off.
4. Hits show title, snippet, document id, and the exact MaxSim score.

CPU notes: keep the default `--device cpu` unless you have a working CUDA torch. Encoding one query on CPU is the slow step; MaxSim over SciFact or NFCorpus is much cheaper. The process holds both bundles in memory after the first page load.

## Tests

From the repository root, with the bundle and `scifact.zip` on disk:

Windows:

```powershell
$env:PYTHONPATH = (Get-Location).Path
Experiments\.venv\Scripts\python.exe -m unittest Experiments.tests.test_demo_retrieval -v
```

Linux / macOS:

```bash
export PYTHONPATH="$(pwd)"
Experiments/.venv/bin/python -m unittest Experiments.tests.test_demo_retrieval -v
```

If `bundle-v1` or `scifact.zip` is missing, the tests skip with `demo bundle not on disk`. They check sample qids, a SciFact sample search that must not load the model, and that both datasets are listed.

## API

- `GET /api/health` — `{"ok": true, "device": "cpu"}`
- `GET /api/datasets` — catalog, collection sizes, sample chips
- `GET /api/search?dataset=scifact&qid=1379&top_k=10`
- `GET /api/search?dataset=scifact&q=your+text&top_k=10`
- `POST /api/search` — JSON `{"dataset":"scifact","qid":"1379","top_k":10}` or `{"dataset":"scifact","query":"your text","top_k":10}`

`top_k` must be between 1 and 50. Errors return HTTP 400 with `{"error": "..."}`.

## File map

| Path | Role |
| --- | --- |
| `Experiments/demo/service.py` | Load bundle + BEIR zip, exact MaxSim, optional CPU encode |
| `Experiments/demo/samples.json` | Curated sample qids and chip labels |
| `Experiments/demo/static/index.html` | Browser UI |
| `Experiments/demo/README.md` | This guide |
| `Experiments/scripts/demo_server.py` | Stdlib HTTP server |
| `Experiments/tests/test_demo_retrieval.py` | Bundle-backed unit tests |
| `Experiments/src/latent_idf.py` | Exact MaxSim scorer |
| `Experiments/src/latent_idf_artifact.py` | Open a K=32 split from the bundle |
| `Experiments/LATENT_IDF.md` | How the BEIR bundle is built and restored |

Do not commit `Experiments/cache/`, `Experiments/.venv/`, `external/SSR`, checkpoints, or BEIR zips.
