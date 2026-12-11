"""Kaggle T4 preparation, encoding, and private Kaggle Dataset publication."""

import argparse
import gc
import os
from pathlib import Path
import shutil
import subprocess
import time

from Experiments.scripts import prepare_msmarco_ssr as prep

WORK = Path("/kaggle/working")
ROOT = Path("/tmp/ssr_msmarco")
SMOKE_DOCS = 2_000
SMOKE_QUERIES = 10
SECRET_NAME = "MSMARCO_KAGGLE_API_TOKEN"


def _dataset(owner, mode):
    return f"{owner}/msmarco-ssr-tok-dev42-{'500k' if mode == 'full' else 'smoke'}-v1"


def _dataset_client():
    # Native hosted authentication can read private resources. If explicitly attached,
    # use a Kaggle Secret for dataset write authentication. Never emit its contents.
    try:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret(SECRET_NAME)
    except Exception:
        token = None
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token
    os.environ["KAGGLEHUB_CACHE"] = str(ROOT / "kagglehub")
    import kagglehub
    return kagglehub


def _gpu():
    import torch

    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("expected exactly one visible NVIDIA T4")
    return {"name": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "cuda": torch.version.cuda, "vram_bytes": torch.cuda.get_device_properties(0).total_memory}


def _clone_upstream(repo, revision):
    dest = ROOT / "upstream"
    if not dest.exists():
        with prep.publish_dir(dest) as tmp:
            subprocess.check_call(["git", "init", "-q", str(tmp)])
            subprocess.check_call(["git", "-C", str(tmp), "fetch", "--depth=1", repo, revision])
            subprocess.check_call(["git", "-C", str(tmp), "checkout", "-q", "--detach", "FETCH_HEAD"])
    return dest


def _publish(client, handle, parts):
    try:
        # KaggleHub creates datasets with is_private=True; use a distinct owner-scoped name.
        client.dataset_upload(handle, str(parts), version_notes="Private SSR-tok shared index")
    except Exception as exc:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        raise RuntimeError(
            f"Private upload failed ({type(exc).__name__}, HTTP {status}); "
            f"attach an authorized Kaggle Secret named {SECRET_NAME} if credentials are missing"
        ) from None


def run(args, report):
    from Experiments.scripts import kaggle_nfcorpus as environment

    if args.mode == "full":
        if not args.proof or args.min_free_bytes < 1:
            raise ValueError("the full build requires a verified private smoke digest and measured disk budget")
        # Fail before downloading the checkpoint or encoding if the proven private destination is inaccessible.
        client = _dataset_client()
        smoke_version = _dataset(args.owner, "smoke") + "/versions/1"
        proven = Path(client.dataset_download(smoke_version, path="package.json"))
        if prep.sha256(proven) != args.proof or prep.read_json(proven)["n_docs"] != SMOKE_DOCS:
            raise ValueError("accessible private smoke package does not match the preflight receipt")
        report["verified_smoke_version"] = smoke_version
        report["verified_smoke_package_sha256"] = args.proof
        _write_report(report, "private-proof-verified")
    else:
        client = None
    ROOT.mkdir(exist_ok=True, parents=True)
    free = shutil.disk_usage(ROOT).free
    report["initial_free_bytes"] = free
    if free < args.min_free_bytes:
        raise OSError(f"minimum measured disk budget {args.min_free_bytes:,} exceeds {free:,} free bytes")
    environment.install_stack()
    from Experiments.scripts import build_msmarco_ssr as build
    from Experiments.scripts import package_msmarco_ssr as package

    report["gpu"] = _gpu()
    upstream = _clone_upstream(build.SSR_REPO, build.SSR_REV)
    src = prep.download_sources(ROOT / "sources")
    start = time.perf_counter()
    n_docs, n_queries = ((prep.N_DOCS, prep.N_QUERIES) if args.mode == "full" else
                         (SMOKE_DOCS, SMOKE_QUERIES))
    selected = prep.prepare(ROOT / "slice", *src, n_docs=n_docs, n_queries=n_queries)
    report["prepare_seconds"] = time.perf_counter() - start
    report["slice_sha256"] = selected["slice_sha256"]
    report["before_build_free_bytes"] = shutil.disk_usage(ROOT).free
    _write_report(report, "encoding")
    cfg = build.encoder_settings("cuda:0", args.batch_size)
    dest, parts = ROOT / "index", ROOT / "package"
    encode = build.make_encoder(upstream, ROOT / "models", cfg)
    start = time.perf_counter()
    manifest = build.build(dest, ROOT / "slice", encode, encoding=cfg)
    del encode
    gc.collect()
    report["build_seconds"] = time.perf_counter() - start
    report["manifest"] = manifest
    report["after_build_free_bytes"] = shutil.disk_usage(ROOT).free
    _write_report(report, "encoded")
    start = time.perf_counter()
    report["package"] = package.pack(dest, parts)
    report["pack_seconds"] = time.perf_counter() - start
    report["package_metadata_sha256"] = prep.sha256(parts / "package.json")
    if args.mode == "smoke":
        ratio = prep.N_DOCS / n_docs
        # Upper estimate retains source+checkpoint room and covers both merge and compression peaks.
        final = manifest["array_bytes"] * ratio
        staging = manifest["posting_stage_bytes"] * ratio
        packed = report["package"]["total_bytes"] * ratio
        report["projection"] = {
            "encode_seconds": manifest["times_s"]["encode_corpus"] * ratio,
            "build_seconds": report["build_seconds"] * ratio,
            "array_bytes": int(final), "package_bytes": int(packed),
            "recommended_min_free_bytes": int((max(final + staging, final + packed) + (4 << 30)) * 1.25),
        }
    _write_report(report, "packaged")
    client = client or _dataset_client()
    handle = _dataset(args.owner, args.mode)
    start = time.perf_counter()
    _publish(client, handle, parts)
    report["upload_seconds"] = time.perf_counter() - start
    report["private_dataset"] = handle
    _write_report(report, "upload-submitted")


def _write_report(report, status):
    report["status"] = status
    WORK.mkdir(exist_ok=True, parents=True)
    temporary = WORK / ".msmarco_ssr_report.tmp.json"
    prep.write_json(temporary, report)
    temporary.replace(WORK / "msmarco_ssr_report.json")
    print(f"MS MARCO {report['mode']} status: {status}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--proof")
    parser.add_argument("--min-free-bytes", type=int, default=0)
    args = parser.parse_args(argv)
    # Kaggle's T4 accelerator may provision two devices; use only GPU 0 in all stages.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    report = {"mode": args.mode, "target_dataset": _dataset(args.owner, args.mode)}
    try:
        run(args, report)
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        _write_report(report, "failed")
        raise


if __name__ == "__main__":
    main()
