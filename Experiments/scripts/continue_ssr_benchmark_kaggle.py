"""Wait for the verified encode-v3 receipt, submit once, and fetch the CPU score report."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time

from Experiments.scripts import benchmark_ssr_msmarco as bench
from Experiments.scripts import package_msmarco_ssr as pack
from Experiments.scripts import prepare_msmarco_ssr as prep
from Experiments.scripts import stage_ssr_benchmark_kaggle as stage
from Experiments.src import ssr_benchmark_artifact as disk

ROOT = stage.ROOT
MODULE = "Experiments.scripts.continue_ssr_benchmark_kaggle"
RESULT = "msmarco-500k-ssr.json"
TITLE = "MSMARCO SSR-tok 500k benchmark"
TESTS = ("test_ssr_posting_search", "test_ssr_msmarco", "test_ssr_native_audit",
         "test_ssr_released_arms", "test_ssr_benchmark_kaggle", "test_ssr_kaggle_handoff")


def verify_handoff(path, owner):
    source = f"{owner}/msmarco-ssr-tok-dev42-index/3"
    dataset = f"{owner}/msmarco-ssr-tok-dev42-500k-v1"
    ready = prep.read_json(path / "persistence-receipt.json")
    report = prep.read_json(path / "msmarco_ssr_report.json")
    metadata = prep.read_json(path / "dataset-metadata.json")["info"]
    package_path = path / "package.json"
    package = prep.read_json(package_path)
    digest = prep.sha256(package_path)
    expected_ready = {
        "kernel": source, "dataset": dataset, "dataset_version": 1, "private": True,
        "status": "ready", "passages": prep.N_DOCS, "slice_sha256": prep.FULL_SLICE_SHA256,
        "package_sha256": digest, "parts": len(package["parts"]), "total_bytes": package["total_bytes"],
    }
    if (metadata.get("isPrivate") is not True or ready.get("private") is not True
            or metadata.get("ownerUser") != owner or metadata.get("datasetSlug") != dataset.split("/")[-1]
            or any(ready.get(k) != v for k, v in expected_ready.items())):
        raise ValueError("readiness receipt does not identify private encode v3 and dataset version 1")
    if (report.get("mode") != "full" or report.get("status") != "upload-submitted"
            or report.get("target_dataset") != dataset or report.get("private_dataset") != dataset
            or report.get("package") != package or report.get("package_metadata_sha256") != digest
            or package.get("layout") != pack.LAYOUT or package.get("n_docs") != prep.N_DOCS
            or package.get("slice_sha256") != prep.FULL_SLICE_SHA256):
        raise ValueError("full encode report and verified package do not match")
    parts = package["parts"]
    if (not parts or any(part["name"] != f"index.part{i:05d}.bin"
                         or not 1 <= part["bytes"] <= pack.PART_BYTES
                         or not re.fullmatch(r"[a-f0-9]{64}", part["sha256"])
                         for i, part in enumerate(parts))
            or sum(part["bytes"] for part in parts) != package["total_bytes"]):
        raise ValueError("part names, sizes or checksums contradict the verified package")
    manifest = report["manifest"]
    manifest_digest = hashlib.sha256(json.dumps(manifest, indent=2, allow_nan=False).encode()).hexdigest()
    if manifest_digest != package["manifest_sha256"]:
        raise ValueError("encode manifest digest does not match the verified package")
    if bench.validate_manifest(manifest):
        raise ValueError("unexpected synthetic bundle in the full encode receipt")
    identity = manifest["identity"]
    expected_slice = {
        "protocol": prep.PROTOCOL, "n_docs": prep.N_DOCS, "n_queries": prep.N_QUERIES,
        "seed": prep.SEED, "n_collection": prep.N_COLLECTION, "source_sha256": list(prep.SOURCE_SHA256),
    }
    if (manifest["n_docs"] != prep.N_DOCS or len(manifest["queries"]) != prep.N_QUERIES
            or identity["slice_sha256"] != prep.FULL_SLICE_SHA256
            or any(identity["slice_provenance"].get(k) != v for k, v in expected_slice.items())
            or manifest["selection"].get("positive_coverage") != 1.0):
        raise ValueError("encode manifest does not describe the pinned 500k slice")
    return {"report": report, "provenance": {
        "source_kernel": source, "dataset": dataset, "dataset_version": 1,
        "package_metadata_sha256": digest, "manifest_sha256": manifest_digest,
        "slice_sha256": prep.FULL_SLICE_SHA256,
    }}


@contextmanager
def controller_lock(path):
    lock = path / "controller.lock"
    lock.mkdir()
    try:
        disk.write_json(lock / "owner.json", {"pid": os.getpid()})
        yield
    finally:
        (lock / "owner.json").unlink(missing_ok=True)
        lock.rmdir()


def command(*args, timeout=120):
    return subprocess.run(
        ["kaggle", *args], cwd=ROOT, capture_output=True, timeout=timeout,
        encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )


def checked(*args):
    result = command(*args)
    if result.returncode:
        raise RuntimeError(f"Kaggle {' '.join(args[:2])}: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


def remote_status(handle):
    result = command("kernels", "status", handle)
    match = re.search(r"KernelWorkerStatus\.([A-Z_]+)", result.stdout)
    if result.returncode == 0 and match:
        return match[1]
    detail = result.stdout + result.stderr
    # Kaggle conceals the difference between inaccessible and non-existent.
    # Only use this as a possible absence; assert_empty_slot checks ownership too.
    if "Permission 'kernels.get' was denied" in detail or "404 Client Error" in detail:
        return None
    raise RuntimeError(f"Unrecognized score status response: {detail.strip()}")


def assert_empty_slot(owner, handle):
    owned = json.loads(checked("kernels", "list", "--mine", "--page-size", "1", "--format", "json"))
    if not owned or not all(item["ref"].startswith(owner + "/") for item in owned):
        raise PermissionError(f"Kaggle CLI does not show signed-in account {owner}")
    matching = checked("kernels", "list", "--mine", "--search", TITLE, "--format", "json")
    if matching != "Not found" and any(item["ref"] == handle for item in json.loads(matching)):
        raise RuntimeError(f"Score kernel already exists: {handle}; refusing a new version")
    if remote_status(handle) is not None:
        raise RuntimeError(f"Score kernel already has a status: {handle}; refusing a new version")


def preflight():
    subprocess.run([sys.executable, "-m", "unittest", "-v",
                    *(f"Experiments.tests.{name}" for name in TESTS)],
                   cwd=ROOT, timeout=600, check=True)


def install_gate():
    subprocess.run([sys.executable, "Experiments/tests/test_kaggle_install.py"],
                   cwd=ROOT, timeout=120, check=True)


def pause(deadline, seconds, failure):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(failure)
    threading.Event().wait(min(remaining, seconds))


def recover_submission(handle, staged):
    """Prove an ambiguous push belongs to this payload, without ever retrying it."""
    version = f"{handle}/1"
    with tempfile.TemporaryDirectory() as work:
        checked("kernels", "pull", version, "-p", work, "-m")
        files = list(Path(work).glob("*.py"))
        if (len(files) != 1 or files[0].read_text(encoding="utf-8") !=
                (staged / "score_ssr.py").read_text(encoding="utf-8")):
            raise RuntimeError("The score kernel at version 1 does not match this submitted payload")
        metadata = prep.read_json(Path(work) / "kernel-metadata.json")
        expected = prep.read_json(staged / "kernel-metadata.json")
        if (str(metadata["is_private"]).lower() != "true" or str(metadata["enable_gpu"]).lower() != "false"
                or metadata["dataset_sources"] != expected["dataset_sources"]):
            raise RuntimeError("The recovered score kernel does not have the expected private CPU inputs")
    return version


def verify_score_report(path, handoff):
    result = prep.read_json(path)
    if (result["results_kind"] != "msmarco-500k" or result["manifest"] != handoff["report"]["manifest"]
            or result["input_provenance"] != handoff["provenance"]
            or result["query_ids"] != handoff["report"]["manifest"]["queries"]
            or set(result["arms"]) != set(bench.ARM_NAMES)):
        raise ValueError("downloaded score report does not match the authenticated 500k input")
    return result


def run(args):
    args.work.mkdir(exist_ok=True, parents=True)
    with controller_lock(args.work):
        state_path = args.work / "state.json"
        handle = f"{args.owner}/msmarco-ssr-tok-500k-benchmark"
        state = disk.read_json(state_path) if state_path.exists() else {
            "handle": handle, "link": f"https://www.kaggle.com/code/{handle}", "submission_attempted": False,
            "receipt": str(args.receipt), "output": str(args.output), "pid": os.getpid(),
        }
        if (state["handle"] != handle or state["receipt"] != str(args.receipt)
                or state["output"] != str(args.output)):
            raise ValueError("this work directory already belongs to a different continuation")
        state["pid"] = os.getpid()

        def save(phase, **detail):
            state.update(phase=phase, updated_utc=datetime.now(timezone.utc).isoformat(), **detail)
            disk.write_json(state_path, state)
            print(f"{phase}: {state['link']}", flush=True)

        try:
            deadline = (time.monotonic() + args.receipt_wait_seconds)
            while not (args.receipt / "persistence-receipt.json").is_file():
                save("waiting_for_task2_receipt")
                pause(deadline, args.poll_seconds, f"Task 2 did not publish {args.receipt}/persistence-receipt.json")
            handoff = verify_handoff(args.receipt, args.owner)
            if not state["submission_attempted"]:
                save("verifying_and_testing", input_provenance=handoff["provenance"])
                preflight()
                assert_empty_slot(args.owner, handle)
                staged = Path(tempfile.mkdtemp(prefix="payload-", dir=args.work)) / "kernel"
                stage.build_stage(staged, args.owner, handoff["report"], provenance=handoff["provenance"])
                install_gate()
                # Persist the irreversible-attempt marker before making the API call.
                save("posting_once", submission_attempted=True, staged=str(staged))
                try:
                    pushed = command("kernels", "push", "-p", str(staged), timeout=120)
                    reply = pushed.stdout + pushed.stderr
                    match = re.search(r"Kernel version (\d+) successfully pushed", reply)
                    if pushed.returncode == 0 and match:
                        save("submitted", score_version=f"{handle}/{match[1]}")
                    else:
                        save("submission_unconfirmed", response=reply.strip()[-2000:])
                except subprocess.TimeoutExpired:
                    save("submission_unconfirmed", response="Kaggle push timed out; no retry will be made")
            elif state["input_provenance"] != handoff["provenance"]:
                raise ValueError("the handoff changed after a score launch was already attempted")

            if "score_version" not in state:
                deadline = time.monotonic() + 600
                while True:
                    if remote_status(f"{handle}/1") is not None:
                        save("submitted", score_version=recover_submission(handle, Path(state["staged"])))
                        break
                    pause(deadline, args.poll_seconds, "Could not confirm the prior one-time submit; no retry")
            version = state["score_version"]
            deadline = time.monotonic() + args.score_wait_seconds
            while True:
                try:
                    status = remote_status(version)
                except (RuntimeError, subprocess.TimeoutExpired) as exc:
                    save("score_status_unavailable", message=str(exc))
                else:
                    save("monitoring_score", score_status=status)
                    if status == "COMPLETE":
                        break
                    if status not in (None, "QUEUED", "RUNNING"):
                        raise RuntimeError(f"Score version {version} ended as {status}; see its Kaggle logs")
                pause(deadline, args.poll_seconds, f"Timed out monitoring submitted score version {version}")
            path = args.output / RESULT
            if not path.is_file():
                with prep.publish_dir(args.output) as tmp:
                    checked("kernels", "output", version, "-p", str(tmp), "--file-pattern", "^" + re.escape(RESULT) + "$")
                    verify_score_report(tmp / RESULT, handoff)
            report = verify_score_report(path, handoff)
            save("complete", report=str(path), arm_status={
                name: {"status": arm.get("status", "ok"), "ndcg@10": arm.get("ndcg@10")}
                for name, arm in report["arms"].items()
            })
        except Exception as exc:
            save("blocked", error=f"{type(exc).__name__}: {exc}")
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--receipt", type=Path, default=ROOT / "Experiments/cache/msmarco-kaggle-full-v3-receipt")
    parser.add_argument("--work", type=Path, default=ROOT / "Experiments/cache/msmarco-kaggle-score-v3")
    parser.add_argument("--output", type=Path, default=ROOT / "Experiments/results/kaggle-msmarco-500k-v3")
    parser.add_argument("--receipt-wait-seconds", type=int, default=48000)
    parser.add_argument("--score-wait-seconds", type=int, default=43200)
    parser.add_argument("--poll-seconds", type=int, default=120)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]+", args.owner) or min(
            args.receipt_wait_seconds, args.score_wait_seconds, args.poll_seconds) < 1:
        parser.error("invalid Kaggle owner or timeout")
    args.receipt, args.work, args.output = (v.resolve() for v in (args.receipt, args.work, args.output))
    if not args.detach:
        run(args)
        return
    args.work.mkdir(exist_ok=True, parents=True)
    if (args.work / "controller.lock").exists():
        raise SystemExit(f"A continuation already holds {args.work / 'controller.lock'}")
    cmd = [sys.executable, "-u", "-m", MODULE]
    for key in ("owner", "receipt", "work", "output", "receipt_wait_seconds", "score_wait_seconds", "poll_seconds"):
        cmd.extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
    platform = ({"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
                if os.name == "nt" else {"start_new_session": True})
    with (args.work / "controller.log").open("ab") as log:
        process = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, **platform)
    print(f"Continuation started as PID {process.pid}; state: {args.work / 'state.json'}")


if __name__ == "__main__":
    main()
