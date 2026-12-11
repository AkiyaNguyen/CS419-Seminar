"""Stage one self-contained private Kaggle notebook from the current workspace."""

import argparse
import base64
import hashlib
import io
from pathlib import Path
import re
import zipfile

from Experiments.scripts.kaggle_beir_latent_idf import KERNEL
from Experiments.scripts.prepare_msmarco_ssr import publish_dir, write_json

WORKSPACE = Path(__file__).resolve().parents[2]
FILES = (
    "Experiments/scripts/kaggle_beir_latent_idf.py",
    "Experiments/scripts/kaggle_nfcorpus.py",
    "Experiments/scripts/kaggle_msmarco_ssr.py",
    "Experiments/scripts/prepare_msmarco_ssr.py",
    "Experiments/scripts/build_msmarco_ssr.py",
    "Experiments/scripts/package_msmarco_ssr.py",
    "Experiments/src/ssr_benchmark_artifact.py",
    "Experiments/src/ssr_posting_search.py",
    "Experiments/src/latent_idf.py",
    "Experiments/src/latent_idf_encoding.py",
    "Experiments/src/latent_idf_artifact.py",
)


def stage(output, owner, batch_size):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]+", owner):
        raise ValueError("invalid Kaggle owner")
    if batch_size < 1:
        raise ValueError("positive batch size required")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zipped:
        for name in FILES:
            data = (WORKSPACE / name).read_bytes()
            compile(data, name, "exec")
            zipped.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    data = archive.getvalue()
    body = f"""# Private notebook: no credentials or user data in this source bundle.
import base64
import hashlib
import io
import sys
import tempfile
import zipfile
data = base64.b64decode({base64.b64encode(data).decode('ascii')!r})
if hashlib.sha256(data).hexdigest() != {hashlib.sha256(data).hexdigest()!r}:
    raise SystemExit("Corrupted staged source bundle")
code = tempfile.mkdtemp(prefix="beir-latent-idf-code-", dir="/tmp")
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    archive.extractall(code)
sys.path.insert(0, code)
from Experiments.scripts.kaggle_beir_latent_idf import main
main({['--owner', owner, '--batch-size', str(batch_size)]!r})
"""
    compile(body, "run_beir.py", "exec")
    handle = f"{owner}/{KERNEL}"
    with publish_dir(output) as tmp:
        (tmp / "run_beir.py").write_text(body, encoding="utf-8")
        write_json(tmp / "kernel-metadata.json", {
            "id": handle, "title": "SSR-tok BEIR NFCorpus SciFact", "code_file": "run_beir.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": [],
        })
    return handle


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    print(stage(args.output, args.owner, args.batch_size))


if __name__ == "__main__":
    main()
