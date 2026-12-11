"""Build both private BEIR SSR-tok test bundles in one job, or smoke them locally."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import time

from Experiments.scripts import kaggle_nfcorpus as environment

ROOT = Path("/tmp/ssr_beir_latent_idf")
WORK = Path("/kaggle/working")
DATASET = "ssr-tok-beir-nfcorpus-scifact-v1"
KERNEL = "ssr-tok-beir-nfcorpus-scifact"


def build_combined(args, report, checkpoint):
    import torch

    from Experiments.scripts import build_msmarco_ssr as pinned
    from Experiments.src import latent_idf_artifact as disk
    from Experiments.src import latent_idf_encoding as enc

    root = args.root
    torch.set_num_threads(args.threads)
    if args.device == "cuda:0":
        if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
            raise RuntimeError("expected exactly one visible NVIDIA T4")
        torch.backends.cuda.matmul.allow_tf32 = False
        report["gpu"] = torch.cuda.get_device_name(0)
    upstream = args.upstream
    if upstream is None:
        from Experiments.scripts.kaggle_msmarco_ssr import _clone_upstream
        upstream = _clone_upstream(pinned.SSR_REPO, pinned.SSR_REV)
    pinned._check_upstream(upstream)
    from ssr.retrieval.eval_mteb import load_ssr

    model = load_ssr(pinned._checkpoint(args.model_cache), args.device).float().eval()
    geometry = (model.sae_module.n_latents, model.sae_module.topk, model.sae_module.token_scope,
                model.query_length, model.document_length, model.do_query_expansion)
    if geometry != (16384, 32, "non-cls", 192, 512, False):
        raise ValueError(f"mismatched SSR-tok checkpoint geometry: {geometry}")
    base_identity = {**pinned.encoder_settings(args.device, args.batch_size), "width": 128,
                     "split": "test", "torch": torch.__version__,
                     "width_source": "pinned-sae-preactivation-fp32-stable-v1",
                     "ranked_storage": "int16-latent,float32-pre-L2-activation,-1-pad",
                     "l2": "normalize; drop <=1e-8; normalize again per K"}
    report["encoder"] = base_identity
    report["datasets"] = {}
    data = {}
    for slug, expected in enc.DATASETS.items():
        path = enc.data_archive(root / "data", slug)
        split = enc.load_beir(path, slug)
        measured = len(split.documents), len(split.queries)
        if measured != expected:
            raise ValueError(f"{slug} full test dimensions {measured} != {expected}")
        parity = {}
        for is_query, items in [(False, split.documents), (True, split.queries)]:
            check = [text for _, text in items[:4]]
            parity["query" if is_query else "document"] = enc.parity_check(
                model, check, query=is_query, width=128)
        identity = {**base_identity, "dataset": slug, "source": f"{enc.SOURCE}/{slug}.zip",
                    "data_sha256": enc.sha256(path), "smoke": args.smoke}
        report["datasets"][slug] = {"parity": parity, "official_counts": list(measured),
                                    "source_sha256": identity["data_sha256"]}
        if args.smoke:
            queries = split.queries[:2]
            subset_rel = {qid: split.qrels[qid] for qid, _ in queries}
            relevant = {pid for rel in subset_rel.values() for pid in rel}
            docs = dict(split.documents)
            sample = dict(split.documents[:8])
            sample.update({pid: docs[pid] for pid in relevant})
            split = enc.Split(sorted(sample.items()), queries, subset_rel)
        data[slug] = split, identity
    checkpoint("native-k32-parity-verified")
    key_data = [identity for _, identity in data.values()]
    key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()[:20]
    bundle, parts = root / f"bundle-{key}", root / f"parts-{key}"

    def encode(texts, *, query):
        rows = []
        for i in range(0, len(texts), args.batch_size):
            rows.extend(enc.encode_batch(model, texts[i:i + args.batch_size], query=query, width=128))
        return rows

    for slug, (split, identity) in data.items():
        start = time.perf_counter()
        # Bound host/GPU memory by using one model and building each split sequentially.
        checkpoint(f"building-{slug}")
        info = disk.build_split(bundle / slug, split, encode, identity)
        reread = disk.open_split(bundle / slug)
        if (reread["doc_ids"] != [did for did, _ in split.documents] or
                reread["query_ids"] != [qid for qid, _ in split.queries] or
                reread["qrels"] != split.qrels):
            raise ValueError(f"{slug} failed ID/graded qrels roundtrip")
        del reread
        report["datasets"][slug].update(
            n_docs=info["n_docs"], n_queries=info["n_queries"], n_k32_postings=info["n_k32_postings"],
            grade_histogram=info["grade_histogram"], encode_seconds=info["encode_seconds"],
            posting_build_seconds=info["posting_build_seconds"], wall_seconds=time.perf_counter()-start)
        checkpoint(f"verified-{slug}")
    del model
    gc.collect()
    disk.finish_bundle(bundle, list(data))
    # Persist both splits in one version. A retry of local packaging need not re-encode.
    package = disk.verify_package(parts)[0] if parts.exists() else disk.pack(bundle, parts)
    if package["manifest_sha256"] != enc.sha256(bundle / "manifest.json"):
        raise ValueError("package does not match the two-split bundle")
    report.update(package=package, package_metadata_sha256=enc.sha256(parts / "package.json"),
                  source_bundle=str(bundle), local_parts=str(parts))
    if args.smoke:
        restored = root / f"restored-{key}"
        if restored.exists():
            disk.verify(restored)
        else:
            disk.restore(parts, restored)
    checkpoint("package-verified")
    return parts


def _client(root):
    # KaggleHub can use hosted credentials. An existing authorized optional
    # secret may override them, but no credentials travel in the source stage.
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("BEIR_KAGGLE_API_TOKEN")
    except Exception:
        token = None
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token
    os.environ["KAGGLEHUB_CACHE"] = str(root / "kagglehub")
    import kagglehub

    return kagglehub


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    if args.smoke and args.owner:
        parser.error("smoke does not publish to Kaggle")
    if not args.skip_install:
        if args.device != "cuda:0":
            parser.error("use --skip-install with the local experiment environment")
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        environment.install_stack()
    if args.model_cache is None:
        args.model_cache = args.root / "models"
    args.root.mkdir(parents=True, exist_ok=True)
    dest = args.report or (WORK if args.owner else args.root) / "beir_latent_idf_build.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    handle = f"{args.owner}/{DATASET}" if args.owner else None
    report = {"smoke": args.smoke, "target_dataset": handle, "host": platform.platform()}

    def checkpoint(status):
        report["status"] = status
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(dest)
        print(f"BEIR SSR-tok: {status}", flush=True)

    try:
        client = _client(args.root) if handle else None
        parts = build_combined(args, report, checkpoint)
        if client:
            checkpoint("publishing-private-dataset")
            try:
                # KaggleHub Dataset creation uses is_private=True by default.
                client.dataset_upload(handle, str(parts), version_notes="NFCorpus + SciFact SSR-tok K32 postings and ranked K128")
            except Exception as exc:
                # Keep credentials/request headers out of logs even on auth failure.
                code = getattr(getattr(exc, "response", None), "status_code", None)
                raise RuntimeError(f"private publication failed: {type(exc).__name__} (HTTP {code})") from None
            report["private_dataset"] = handle
            checkpoint("private-upload-submitted")
        else:
            checkpoint("local-smoke-verified" if args.smoke else "local-full-build-verified")
    except BaseException as exc:
        report["error_type"] = type(exc).__name__
        checkpoint("failed")
        raise


if __name__ == "__main__":
    main()
