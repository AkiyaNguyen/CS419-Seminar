"""Stage a private CPU job that times full-K μ-union MaxSim on the 500k index."""

import argparse
import base64
import hashlib
import io
from pathlib import Path
import re
import zipfile

from Experiments.scripts import prepare_msmarco_ssr as prep

ROOT = Path(__file__).resolve().parents[2]
FILES = (
    "Experiments/scripts/probe_ssr_mu_union.py",
    "Experiments/scripts/kaggle_nfcorpus.py",
    "Experiments/scripts/prepare_msmarco_ssr.py",
    "Experiments/scripts/build_msmarco_ssr.py",
    "Experiments/scripts/package_msmarco_ssr.py",
    "Experiments/src/ssr_benchmark_artifact.py",
    "Experiments/src/ssr_posting_search.py",
)
KERNEL = "msmarco-ssr-mu-union-500k"


def build_stage(output, owner, receipt):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]+", owner):
        raise ValueError("invalid Kaggle account slug")
    manifest = receipt["manifest"]
    dataset = receipt["private_dataset"]
    proof = receipt["package_metadata_sha256"]
    if (receipt.get("mode") != "full" or receipt.get("status") != "upload-submitted"
            or manifest.get("n_docs") != 500000
            or not re.fullmatch(r"[a-f0-9]{64}", proof)):
        raise ValueError("a completed 500k encoding receipt is required")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zipped:
        for name in FILES:
            zipped.writestr(zipfile.ZipInfo(name), (ROOT / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    blob = archive.getvalue()
    required_disk = manifest["array_bytes"] + (4 << 30)
    program = f"""# Private CPU job: full-K mu-union then exact MaxSim on the attached 500k index.
import base64
import hashlib
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

blob = base64.b64decode({base64.b64encode(blob).decode("ascii")!r})
if hashlib.sha256(blob).hexdigest() != {hashlib.sha256(blob).hexdigest()!r}:
    raise SystemExit("Corrupt staged program")
with tempfile.TemporaryDirectory(prefix="ssr-mu-", dir="/tmp") as work:
    work = Path(work)
    if shutil.disk_usage(work).free < {required_disk}:
        raise SystemExit("Insufficient /tmp space for the restored index")
    receipts = [p for p in Path("/kaggle/input").rglob("package.json")
                if hashlib.sha256(p.read_bytes()).hexdigest() == {proof!r}]
    if len(receipts) != 1:
        raise SystemExit("Expected exactly one attached package matching the verified encode receipt")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        archive.extractall(work)
    sys.path.insert(0, str(work))
    from Experiments.scripts import kaggle_nfcorpus as environment
    environment.install_stack()
    from Experiments.scripts import package_msmarco_ssr
    bundle = work / "index"
    manifest = package_msmarco_ssr.restore(receipts[0].parent, bundle)
    if manifest["n_docs"] != 500000:
        raise SystemExit("Index does not contain 500,000 passages")
    report_path = Path("/kaggle/working/msmarco-500k-mu-union.json")
    subprocess.check_call([
        sys.executable, "-u", "-m", "Experiments.scripts.probe_ssr_mu_union",
        "--index", str(bundle), "--output", str(report_path), "--query-limit-s", "900",
    ], cwd=work)
"""
    compile(program, "score_mu_union.py", "exec")
    handle = f"{owner}/{KERNEL}"
    with prep.publish_dir(output) as dest:
        (dest / "score_mu_union.py").write_text(program, encoding="utf-8")
        prep.write_json(dest / "kernel-metadata.json", {
            "id": handle, "title": "MSMARCO SSR mu-union 500k", "code_file": "score_mu_union.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [f"{dataset}/1"], "kernel_sources": [],
            "competition_sources": [], "model_sources": [],
        })
    return handle


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args(argv)
    print(build_stage(args.output, args.owner, prep.read_json(args.receipt)))


if __name__ == "__main__":
    main()
