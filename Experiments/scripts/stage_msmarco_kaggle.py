"""Stage a private CLI-uploadable Kaggle script from this checked-out workspace."""

import argparse
import base64
import hashlib
import io
from pathlib import Path
import re
import zipfile

from Experiments.scripts import prepare_msmarco_ssr as prep

WORKSPACE = Path(__file__).resolve().parents[2]
KERNEL_SLUG = "msmarco-ssr-tok-dev42-index"
FILES = (
    "Experiments/scripts/kaggle_msmarco_ssr.py",
    "Experiments/scripts/kaggle_nfcorpus.py",
    "Experiments/scripts/prepare_msmarco_ssr.py",
    "Experiments/scripts/build_msmarco_ssr.py",
    "Experiments/scripts/package_msmarco_ssr.py",
    "Experiments/src/ssr_benchmark_artifact.py",
    "Experiments/src/ssr_posting_search.py",
)


def stage(output, owner, mode, *, proof=None, min_free_bytes=0, batch_size=16):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]+", owner):
        raise ValueError("invalid Kaggle account slug")
    if mode == "full" and (not re.fullmatch(r"[a-f0-9]{64}", proof or "") or min_free_bytes < 1):
        raise ValueError("full requires the smoke package SHA-256 and projected disk budget")
    arguments = ["--owner", owner, "--mode", mode, "--batch-size", str(batch_size)]
    if mode == "full":
        arguments.extend(["--proof", proof, "--min-free-bytes", str(min_free_bytes)])
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for name in FILES:
            path = WORKSPACE / name
            zipped.writestr(zipfile.ZipInfo(name), path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    data = archive.getvalue()
    body = f"""# Generated private job. Contains only workspace sources and explicit run settings.
import base64
import hashlib
import io
import sys
import tempfile
import zipfile

data = base64.b64decode({base64.b64encode(data).decode('ascii')!r})
if hashlib.sha256(data).hexdigest() != {hashlib.sha256(data).hexdigest()!r}:
    raise SystemExit("Corrupted staged source bundle")
code = tempfile.mkdtemp(prefix="msmarco-code-", dir="/tmp")
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    archive.extractall(code)
sys.path.insert(0, code)
from Experiments.scripts.kaggle_msmarco_ssr import main
main({arguments!r})
"""
    compile(body, "run_msmarco.py", "exec")
    handle = f"{owner}/{KERNEL_SLUG}"
    with prep.publish_dir(output) as tmp:
        (tmp / "run_msmarco.py").write_text(body, encoding="utf-8")
        prep.write_json(tmp / "kernel-metadata.json", {
            "id": handle, "title": "MSMARCO SSR-tok dev42 index", "code_file": "run_msmarco.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [f"{owner}/msmarco-ssr-tok-dev42-smoke-v1"] if mode == "full" else [],
            "kernel_sources": [], "competition_sources": [], "model_sources": [],
        })
    return handle


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--proof")
    parser.add_argument("--min-free-bytes", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    print(stage(args.output, args.owner, args.mode, proof=args.proof,
                min_free_bytes=args.min_free_bytes, batch_size=args.batch_size))


if __name__ == "__main__":
    main()
