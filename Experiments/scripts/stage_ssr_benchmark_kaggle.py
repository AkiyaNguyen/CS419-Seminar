"""Stage the tested, score-only program as one private Kaggle CLI script."""

import argparse
import base64
import hashlib
import io
from pathlib import Path
import re
import zipfile

from Experiments.scripts import build_msmarco_ssr as pinned
from Experiments.scripts import prepare_msmarco_ssr as prep

ROOT = Path(__file__).resolve().parents[2]
FILES = (
    "Experiments/scripts/benchmark_ssr_msmarco.py",
    "Experiments/scripts/kaggle_nfcorpus.py",
    "Experiments/scripts/kaggle_msmarco_ssr.py",
    "Experiments/scripts/prepare_msmarco_ssr.py",
    "Experiments/scripts/build_msmarco_ssr.py",
    "Experiments/scripts/package_msmarco_ssr.py",
    "Experiments/src/ssr_benchmark_artifact.py",
    "Experiments/src/ssr_native_audit.py",
    "Experiments/src/ssr_posting_search.py",
    "Experiments/src/ssr_released_arms.py",
)


def build_stage(output, owner, receipt, *, threads=4, provenance=None):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]+", owner):
        raise ValueError("invalid Kaggle account slug")
    manifest = receipt.get("manifest", {})
    dataset = receipt.get("private_dataset", "")
    proof = receipt.get("package_metadata_sha256", "")
    if (receipt.get("mode") != "full" or receipt.get("status") != "upload-submitted"
            or manifest.get("n_docs") != 500000 or not re.fullmatch(r"[a-f0-9]{64}", proof)
            or not re.fullmatch(re.escape(owner) + r"/[a-z0-9][a-z0-9_-]+", dataset)
            or not all(isinstance(manifest.get(k), int) and manifest[k] > 0
                       for k in ("array_bytes", "n_postings"))
            or threads < 1):
        raise ValueError("a completed 500k encoding receipt for the attached private dataset is required")
    if provenance is not None and (
        provenance.get("dataset") != dataset or provenance.get("dataset_version") != 1
        or provenance.get("package_metadata_sha256") != proof
        or provenance.get("manifest_sha256") != receipt.get("package", {}).get("manifest_sha256")
    ):
        raise ValueError("inconsistent verified input provenance")
    identity = manifest.get("identity")
    if isinstance(identity, dict) and ("ssr_rev" in identity or "checkpoint_revision" in identity
                                       or "checkpoint" in identity):
        checkpoint = pinned.HF_REPO + "/SSR-tok"
        if (identity.get("ssr_rev") != pinned.SSR_REV
                or identity.get("checkpoint_revision") != pinned.HF_REV
                or identity.get("checkpoint", checkpoint) != checkpoint):
            raise ValueError("encode receipt identity does not match the pinned SSR revision and checkpoint")
    dataset_source = f"{dataset}/{provenance['dataset_version']}" if provenance else dataset
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zipped:
        for name in FILES:
            zipped.writestr(zipfile.ZipInfo(name), (ROOT / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    blob = archive.getvalue()
    required_disk = manifest["array_bytes"] + 10 * manifest["n_postings"] + (4 << 30)
    program = f"""# Generated private CPU job: only code and the selected artifact digest.
import base64
import hashlib
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

blob = base64.b64decode({base64.b64encode(blob).decode('ascii')!r})
if hashlib.sha256(blob).hexdigest() != {hashlib.sha256(blob).hexdigest()!r}:
    raise SystemExit("Corrupt staged program")
with tempfile.TemporaryDirectory(prefix="ssr-score-", dir="/tmp") as work:
    work = Path(work)
    if shutil.disk_usage(work).free < {required_disk}:
        raise SystemExit("Insufficient /tmp space for the restored index and native chunk scratch")
    receipts = [p for p in Path("/kaggle/input").rglob("package.json")
                if hashlib.sha256(p.read_bytes()).hexdigest() == {proof!r}]
    if len(receipts) != 1:
        raise SystemExit("Expected exactly one attached package matching the verified encode receipt")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        archive.extractall(work)
    sys.path.insert(0, str(work))
    from Experiments.scripts import kaggle_nfcorpus as environment
    environment.install_stack()
    from Experiments.scripts import kaggle_msmarco_ssr, package_msmarco_ssr
    upstream = kaggle_msmarco_ssr._clone_upstream({pinned.SSR_REPO!r}, {pinned.SSR_REV!r})
    bundle = work / "index"
    manifest = package_msmarco_ssr.restore(receipts[0].parent, bundle)
    if manifest["n_docs"] != 500000:
        raise SystemExit("Index does not contain 500,000 passages")
    provenance = {provenance!r}
    if provenance and (hashlib.sha256((bundle / "manifest.json").read_bytes()).hexdigest()
                       != provenance["manifest_sha256"]):
        raise SystemExit("Restored manifest differs from the verified full receipt")
    report_path = Path("/kaggle/working/msmarco-500k-ssr.json")
    subprocess.check_call([
        sys.executable, "-u", "-m", "Experiments.scripts.benchmark_ssr_msmarco", "--stage", "score",
        "--ssr-root", str(upstream), "--cache-dir", str(bundle), "--scratch-dir", str(work),
        "--threads", str({threads}), "--results", str(report_path),
    ], cwd=work)
    if provenance:
        from Experiments.src import ssr_benchmark_artifact as disk
        report = disk.read_json(report_path)
        report["input_provenance"] = provenance
        disk.write_json(report_path, report)
"""
    compile(program, "score_ssr.py", "exec")
    handle = f"{owner}/msmarco-ssr-tok-500k-benchmark"
    with prep.publish_dir(output) as dest:
        (dest / "score_ssr.py").write_text(program, encoding="utf-8")
        prep.write_json(dest / "kernel-metadata.json", {
            "id": handle, "title": "MSMARCO SSR-tok 500k benchmark", "code_file": "score_ssr.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [dataset_source], "kernel_sources": [], "competition_sources": [], "model_sources": [],
        })
    return handle


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    print(build_stage(args.output, args.owner, prep.read_json(args.receipt), threads=args.threads))


if __name__ == "__main__":
    main()
