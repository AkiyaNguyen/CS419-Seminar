"""Verify a completed Kaggle MS MARCO upload without downloading all index parts."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from Experiments.scripts import prepare_msmarco_ssr as prep

ACTIVE = {"QUEUED", "RUNNING"}


def kaggle(*args):
    p = subprocess.run(["kaggle", *args], env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                       capture_output=True, encoding="utf-8", timeout=120)
    if p.returncode:
        raise RuntimeError(f"Kaggle {args[0]} {args[1]} exited {p.returncode}")
    return p.stdout.strip()


def monitor(args):
    deadline = time.monotonic() + args.wait_seconds
    ready = False
    while True:
        try:
            status = kaggle("kernels", "status", args.kernel).split('KernelWorkerStatus.', 1)[1].split('"')[0]
            print(f"{args.kernel}: {status}", flush=True)
            if status not in ACTIVE and status != "COMPLETE":
                raise ValueError(f"kernel ended without a completed upload: {status}")
            ready = status == "COMPLETE" and kaggle("datasets", "status", args.dataset) == "ready"
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            if time.monotonic() >= deadline:
                raise
            print(f"Status check unavailable ({type(exc).__name__}); retrying read-only check", flush=True)
        if ready:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("kernel or private dataset is not ready")
        time.sleep(min(args.poll_seconds, remaining))

    versioned = f"{args.dataset}/{args.dataset_version}"
    with prep.publish_dir(args.output) as tmp:
        kaggle("kernels", "output", args.kernel, "-p", str(tmp), "--file-pattern", r"^msmarco_ssr_report\.json$")
        kaggle("datasets", "metadata", args.dataset, "-p", str(tmp))
        meta = prep.read_json(tmp / "dataset-metadata.json")["info"]
        if meta["isPrivate"] is not True:
            raise ValueError("the dataset is not private")
        kaggle("datasets", "download", versioned, "-f", "package.json", "-p", str(tmp), "--quiet")
        path = tmp / "package.json"
        package = prep.read_json(path)
        report = prep.read_json(tmp / "msmarco_ssr_report.json")
        if (report["status"] != "upload-submitted" or report["private_dataset"] != args.dataset
                or report["package"] != package or report["package_metadata_sha256"] != prep.sha256(path)
                or package["n_docs"] != args.passages or package["slice_sha256"] != args.slice_sha256):
            raise ValueError("published package metadata does not match the requested run")
        inventory = json.loads(kaggle("datasets", "files", versioned, "--format", "json", "--page-size", "200"))
        sizes = {file["name"]: file["size"] for file in inventory}
        expected = {p["name"]: p["bytes"] for p in package["parts"]}
        expected["package.json"] = path.stat().st_size
        if sizes != expected:
            raise ValueError("remote file inventory differs from the package manifest")
        prep.write_json(tmp / "persistence-receipt.json", {
            "kernel": args.kernel, "dataset": args.dataset, "dataset_version": args.dataset_version,
            "private": True, "status": "ready", "passages": package["n_docs"],
            "slice_sha256": package["slice_sha256"], "package_sha256": prep.sha256(path),
            "parts": len(package["parts"]), "total_bytes": package["total_bytes"],
            "validation": "private version, package digest, recorded part count and byte sizes; "
                          "use restore to verify all part content digests",
        })
    print(f"Verified the private {versioned} package inventory for {args.passages:,} passages", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", required=True, help="owner/slug/kernel-version")
    parser.add_argument("--dataset", required=True, help="owner/slug")
    parser.add_argument("--dataset-version", type=int, default=1)
    parser.add_argument("--passages", type=int, default=prep.N_DOCS)
    parser.add_argument("--slice-sha256", default=prep.FULL_SLICE_SHA256)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--poll-seconds", type=int, default=120)
    args = parser.parse_args(argv)
    if args.wait_seconds < 0 or args.poll_seconds < 1:
        parser.error("wait must be nonnegative and poll interval positive")
    monitor(args)


if __name__ == "__main__":
    main()
