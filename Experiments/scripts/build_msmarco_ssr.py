"""Encode prepared MS MARCO passages once and build the Task 1 shared index."""

import argparse
from itertools import islice
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from Experiments.scripts import prepare_msmarco_ssr as prep
from Experiments.src import ssr_benchmark_artifact as disk
from Experiments.src.ssr_posting_search import compact

SSR_REPO = "https://github.com/Y-Research-SBU/SSR.git"
SSR_REV = "423d61784ff8200ecb3f83b539fa111d45d604a7"
HF_REPO = "Y-Research-Group/SSR"
HF_REV = "54e943c4244da811b33e4cf1e914eea7106673b4"
PATCH = "legacy-config-non-cls-v1"
CHUNK_SIZE = 5000
N_LATENTS = 16384
SUPPORT = 32


def _check_upstream(path):
    args = ["git", "-C", str(path.resolve())]
    revision = subprocess.check_output([*args, "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output([*args, "status", "--porcelain", "--", "ssr"], text=True).strip()
    if revision != SSR_REV or changes:
        raise ValueError(f"expected a clean SSR {SSR_REV} checkout: {path}")
    sys.path.insert(0, str(path.resolve()))


def _checkpoint(path):
    from huggingface_hub import snapshot_download

    identity = {"repo": HF_REPO, "revision": HF_REV, "patch": PATCH}
    dest = path / "SSR-tok-patched"
    if dest.exists():
        if prep.read_json(dest / "source.json") != identity:
            raise ValueError("incompatible cached SSR-tok checkpoint")
        return dest
    src = Path(snapshot_download(HF_REPO, revision=HF_REV, allow_patterns=["SSR-tok/**"],
                                 cache_dir=path / "hf")) / "SSR-tok"
    with prep.publish_dir(dest) as tmp:
        shutil.copytree(src, tmp, dirs_exist_ok=True)
        modules_path = tmp / "modules.json"
        modules = prep.read_json(modules_path)
        module, = [m for m in modules if m["type"].endswith(".SparseAutoencoder")]
        module["type"] = "ssr.sparse_autoencoder.SparseAutoencoder"
        config_path = tmp / module["path"] / "config.json"
        config = prep.read_json(config_path)
        for key in ("center_inputs", "l2_normalize_inputs"):
            config.pop(key, None)
        config["token_scope"] = "non-cls"
        prep.write_json(config_path, config)
        prep.write_json(modules_path, modules)
        prep.write_json(tmp / "source.json", identity)
    return dest


def encoder_settings(device, batch_size):
    return {
        "ssr_rev": SSR_REV, "checkpoint": HF_REPO + "/SSR-tok", "checkpoint_revision": HF_REV,
        "legacy_patch": PATCH, "token_scope": "non-cls", "query_length": 192, "document_length": 512,
        "query_expansion": False, "encoding_device": device, "encode_batch": batch_size,
        "model_dtype": "float32", "value_dtype": "float32", "normalize_embeddings": True,
        "upstream_sparse_min_value": 1e-8, "forward_indices_dtype": "int32",
        "posting_docs_dtype": "int32", "posting_tokens_dtype": "int16",
    }


def make_encoder(ssr_root, model_cache, settings):
    """Lazy model load means a completed or fully encoded build never loads the model."""
    model = None

    def encode(texts, *, query):
        nonlocal model
        import torch
        from ssr.retrieval.eval_mteb import load_ssr
        from ssr.retrieval.sparse_repr import batch_dense_to_sparse

        device, batch_size = settings["encoding_device"], settings["encode_batch"]
        if model is None:
            if device.startswith("cuda"):
                if not torch.cuda.is_available():
                    raise ValueError("CUDA encoding requested but CUDA is unavailable")
                torch.backends.cuda.matmul.allow_tf32 = False
            model = load_ssr(_checkpoint(model_cache), device).float().eval()
            measured = (model.sae_module.n_latents, model.sae_module.topk, model.sae_module.token_scope,
                        model.query_length, model.document_length, model.do_query_expansion)
            expected = (N_LATENTS, SUPPORT, settings["token_scope"], settings["query_length"],
                        settings["document_length"], settings["query_expansion"])
            if measured != expected:
                raise ValueError(f"SSR-tok model geometry mismatch: expected {expected}, got {measured}")
            print(f"SSR-tok loaded in float32 on {device}; {measured}", flush=True)
        rows = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = list(texts[start:start + batch_size])
                dense = model.encode(batch, batch_size=len(batch), is_query=query, device=device,
                                     show_progress_bar=False, convert_to_tensor=True,
                                     normalize_embeddings=True)
                if not isinstance(dense, list):
                    dense = [dense] if dense.ndim == 2 else list(dense)
                rows.extend(batch_dense_to_sparse(dense, n_latents=N_LATENTS, topk=SUPPORT))
        return rows

    _check_upstream(ssr_root)
    return encode


def _inventory_sha(path, names):
    return {name: prep.sha256(path / name) for name in sorted(names)}


def _check(path, meta, *, hashes=True):
    disk.check_inventory(path, meta["files"])
    if hashes and _inventory_sha(path, meta["files"]) != meta["sha256"]:
        raise ValueError(f"array digest mismatch under {path}")


def _check_forward(path, size, support):
    starts = disk.open_array(path, "starts")
    indices = disk.open_array(path, "indices")
    values = disk.open_array(path, "forward_values")
    if (starts.shape != (size + 1,) or starts.dtype != np.int64 or starts[0] != 0
            or np.any(np.diff(starts) < 0) or indices.shape != (starts[-1], support)
            or indices.dtype != np.int32 or values.dtype != np.float32 or values.shape != indices.shape):
        raise ValueError(f"invalid forward code geometry: {path}")


def _encoded(path, ids, rows, seconds, n_latents, support):
    if len(rows) != len(ids):
        raise ValueError("encoder row count differs from the native ID count")
    for row in rows:
        i, v = row.indices, row.values
        if (row.n_latents != n_latents or i.ndim != 2 or i.shape[1] != support or i.shape != v.shape
                or i.dtype != np.int32 or v.dtype != np.float32 or not np.isfinite(v).all()
                or np.any(v < 0) or np.any((v > 0) != (i >= 0)) or np.any(i >= n_latents)
                or np.any(i < -1)):
            raise ValueError("invalid SSR-tok sparse row")
    with prep.publish_dir(path) as tmp:
        max_tokens = disk.write_rows(tmp, rows)
        files = disk.inventory(tmp)
        prep.write_json(tmp / "shard.json", {
            "ids": ids, "max_tokens": max_tokens, "encode_seconds": seconds,
            "files": files, "sha256": _inventory_sha(tmp, files),
        })


def _postings(path, forward, size, n_latents):
    from ssr.retrieval.global_index import _filter_topk_per_coo_row

    get_row = disk.read_rows(forward, n_latents)
    rows = [get_row(doc) for doc in range(size)]
    with prep.publish_dir(path) as tmp:
        disk.save_postings(tmp, "full", compact(rows, n_latents))
        disk.save_postings(tmp, "coarse8", compact(rows, n_latents, top8_filter=_filter_topk_per_coo_row))
        files = disk.inventory(tmp)
        prep.write_json(tmp / "postings.json", {"files": files, "sha256": _inventory_sha(tmp, files)})


def artifact_files(root, manifest):
    return sorted(
        ["manifest.json", "slice.json", "global/global.json", "queries/shard.json"]
        + [f"{folder}/{name}"
           for folder in ("global", "queries", *(name for name, _ in manifest["shards"]))
           for name in (["shard.json"] if folder.startswith("shard-") else []) +
           list(prep.read_json(root / folder / ("global.json" if folder == "global" else "shard.json"))["files"])]
    )


def verify(root, *, hashes=True):
    return verify_payload(root, prep.read_json(root / "manifest.json"), hashes=hashes)


def verify_payload(root, manifest, *, hashes):
    if manifest["layout"] != disk.LAYOUT:
        raise ValueError("unsupported shared index layout")
    info = prep.read_json(root / "slice.json")
    identity = manifest["identity"]
    if (prep.sha256(root / "slice.json") != manifest["slice_metadata_sha256"]
            or info["slice_sha256"] != identity["slice_sha256"]
            or identity["n_docs"] != manifest["n_docs"] or identity["n_latents"] != manifest["n_latents"]
            or info["provenance"] != identity["slice_provenance"]
            or info["selection"] != manifest["selection"]
            or info["query_texts"] != manifest["query_texts"]
            or info["provenance"]["n_docs"] != manifest["n_docs"]):
        raise ValueError("slice metadata digest or identity mismatch")
    ids = set()
    row_count = 0
    for name, count in manifest["shards"]:
        if name != f"shard-{row_count:07d}" or count != min(identity["shard_docs"], manifest["n_docs"] - row_count):
            raise ValueError(f"invalid shard order/count: {name}")
        folder = root / name
        meta = prep.read_json(folder / "shard.json")
        if manifest["metadata_sha256"][f"{name}/shard.json"] != prep.sha256(folder / "shard.json"):
            raise ValueError(f"shard metadata digest mismatch: {name}")
        _check(folder, meta, hashes=hashes)
        _check_forward(folder, count, identity["support"])
        if len(meta["ids"]) != count:
            raise ValueError(f"invalid native ID/token map: {name}")
        row_count += count
        ids.update(meta["ids"])
    if row_count != manifest["n_docs"] or len(ids) != row_count:
        raise ValueError("native passage IDs are missing or duplicated")
    qdir = root / "queries"
    query = prep.read_json(qdir / "shard.json")
    _check(qdir, query, hashes=hashes)
    _check_forward(qdir, len(query["ids"]), identity["support"])
    if (query["ids"] != manifest["queries"] or query["ids"] != list(info["query_texts"])
            or set(info["selection"]["qrels"]) != set(query["ids"])):
        raise ValueError("query IDs, codes and judgments do not align")
    for qid, labels in info["selection"]["qrels"].items():
        if not any(v > 0 for v in labels.values()) or not set(labels) <= ids:
            raise ValueError(f"query {qid} does not have positive and complete in-slice judgments")
    folder = root / "global"
    global_meta = prep.read_json(folder / "global.json")
    _check(folder, global_meta, hashes=hashes)
    for file in ("queries/shard.json", "global/global.json"):
        if manifest["metadata_sha256"][file] != prep.sha256(root / file):
            raise ValueError(f"index metadata digest mismatch: {file}")
    posting_cols = {"docs": np.int32, "tokens": np.int16, "values": np.float32}
    for prefix, total, columns in (
        ("full", manifest["n_postings"], posting_cols),
        ("coarse8", manifest["n_coarse8_postings"], posting_cols),
        ("impact", manifest["n_impacts"], {"docs": np.int32, "values": np.float32}),
    ):
        offsets = disk.open_array(folder, f"{prefix}_offsets")
        if (offsets.shape != (manifest["n_latents"] + 1,) or offsets.dtype != np.int64
                or offsets[0] != 0 or np.any(np.diff(offsets) < 0) or offsets[-1] != total):
            raise ValueError(f"invalid global {prefix} column geometry")
        for name, dtype in columns.items():
            column = disk.open_array(folder, f"{prefix}_{name}")
            if column.shape != (total,) or column.dtype != dtype:
                raise ValueError(f"invalid global {prefix}_{name} column geometry")
    blocks = disk.open_array(folder, "impact_block_offsets")
    maxima = disk.open_array(folder, "impact_block_max")
    block_size = identity["block_size"]
    if (blocks.shape != offsets.shape or blocks[0] != 0 or maxima.shape != (blocks[-1],)
            or not np.array_equal(np.diff(blocks), (np.diff(offsets) + block_size - 1) // block_size)):
        raise ValueError("invalid impact block offsets or maxima")
    return manifest


def build(root, slice_dir, encode, *, encoding, n_latents=N_LATENTS, support=SUPPORT,
          shard_docs=CHUNK_SIZE):
    if shard_docs < 1:
        raise ValueError("shard size must be positive")
    info = prep.read_json(slice_dir / "slice.json")
    if prep.sha256(slice_dir / "corpus.tsv") != info["slice_sha256"]:
        raise ValueError("corpus TSV digest differs from its slice metadata")
    n_docs = info["provenance"]["n_docs"]
    identity = {
        **encoding, "n_docs": n_docs, "n_latents": n_latents, "support": support,
        "slice_sha256": info["slice_sha256"], "slice_provenance": info["provenance"],
        "shard_docs": shard_docs, "block_size": 64, "native_doc_coarse": 8,
    }
    root.mkdir(exist_ok=True, parents=True)
    if (root / "manifest.json").is_file():
        current = verify(root)
        if current["identity"] != identity or current["query_texts"] != info["query_texts"]:
            raise ValueError("incompatible complete artifact; select a new output directory")
        return current
    build_identity = {**identity, "slice_metadata_sha256": prep.sha256(slice_dir / "slice.json")}
    if (root / "build.json").exists():
        if prep.read_json(root / "build.json") != build_identity:
            raise ValueError("incompatible partial build; select a new output directory")
    else:
        disk.write_json(root / "build.json", build_identity)
    stage = root / "posting-shards"
    global_dir = root / "global"
    forward_shards, posting_shards = [], []
    max_tokens = 0
    total_s = 0.
    clock = time.perf_counter()
    rows = iter(prep.read_passages(slice_dir / "corpus.tsv"))
    for start in range(0, n_docs, shard_docs):
        data = list(islice(rows, shard_docs))
        if len(data) != min(shard_docs, n_docs - start):
            raise ValueError("slice ended before expected passage count")
        ids, texts = map(list, zip(*data))
        dirname = f"shard-{start:07d}"
        dest, posts = root / dirname, stage / dirname
        if not dest.exists():
            before = time.perf_counter()
            embeds = encode(texts, query=False)
            _encoded(dest, ids, embeds, time.perf_counter() - before, n_latents, support)
            del embeds
        meta = prep.read_json(dest / "shard.json")
        _check(dest, meta)
        if meta["ids"] != ids:
            raise ValueError(f"partial native row map differs: {dirname}")
        total_s += meta["encode_seconds"]
        max_tokens = max(max_tokens, meta["max_tokens"])
        if not global_dir.exists():
            if not posts.exists():
                _postings(posts, dest, len(ids), n_latents)
            _check(posts, prep.read_json(posts / "postings.json"))
            posting_shards.append((posts, len(ids)))
        forward_shards.append([dirname, len(ids)])
        print(f"Encoded/indexed {start + len(ids):,}/{n_docs:,} (encode {total_s:.1f}s)",
              flush=True)
    if next(rows, None) is not None:
        raise ValueError("slice has surplus rows")

    qdir = root / "queries"
    query_ids = list(info["query_texts"])
    if not qdir.exists():
        before = time.perf_counter()
        embeds = encode(list(info["query_texts"].values()), query=True)
        _encoded(qdir, query_ids, embeds, time.perf_counter() - before, n_latents, support)
        del embeds
    query = prep.read_json(qdir / "shard.json")
    _check(qdir, query)
    if query["ids"] != query_ids:
        raise ValueError("partial query ID map differs")

    merge_s = None
    staging_bytes = 0
    if not global_dir.exists():
        staging_bytes = sum(sum(disk.inventory(path).values()) for path, _ in posting_shards)
        # Impact output cannot exceed one int32 doc and float32 impact per full posting.
        upper = staging_bytes + staging_bytes * 81 // 100 + (64 << 20)
        if shutil.disk_usage(root).free < upper:
            raise OSError(f"not enough free disk for final merge; need at most {upper:,} bytes")
        before = time.perf_counter()
        disk.build_global(global_dir, posting_shards, n_latents)
        merge_s = time.perf_counter() - before
    global_meta = prep.read_json(global_dir / "global.json")
    if "sha256" not in global_meta:
        disk.check_inventory(global_dir, global_meta["files"])
        global_meta["sha256"] = _inventory_sha(global_dir, global_meta["files"])
        disk.write_json(global_dir / "global.json", global_meta)
    else:
        _check(global_dir, global_meta)
    # Encoded forward codes and final global postings suffice; there is no duplicate shard index in the bundle.
    if stage.exists():
        shutil.rmtree(stage)
    disk.write_json(root / "slice.json", info)
    metadata_files = ["global/global.json", "queries/shard.json",
                      *(f"{name}/shard.json" for name, _ in forward_shards)]
    manifest = {
        "layout": disk.LAYOUT, "identity": identity, "n_docs": n_docs, "n_latents": n_latents,
        "max_tokens": max_tokens, "queries": query_ids, "query_texts": info["query_texts"],
        "selection": info["selection"], "shards": forward_shards,
        "slice_metadata_sha256": prep.sha256(root / "slice.json"),
        "metadata_sha256": _inventory_sha(root, metadata_files),
        "model_lengths": {k: encoding[k] for k in ("query_length", "document_length", "query_expansion")
                          if k in encoding},
        "n_postings": len(disk.open_array(global_dir, "full_docs")),
        "n_coarse8_postings": len(disk.open_array(global_dir, "coarse8_docs")),
        "n_impacts": len(disk.open_array(global_dir, "impact_docs")),
        "array_bytes": sum(sum(disk.inventory(root / folder).values()) for folder in
                           ["global", "queries", *(name for name, _ in forward_shards)]),
        "posting_stage_bytes": staging_bytes,
        "times_s": {"encode_corpus": total_s, "encode_queries": query["encode_seconds"],
                    "build_global": merge_s, "build_invocation": time.perf_counter() - clock},
    }
    # Validate the completed shape before the completion marker becomes visible.
    verify_payload(root, manifest, hashes=False)
    disk.write_json(root / "manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    check = subs.add_parser("verify")
    check.add_argument("artifact", type=Path)
    run = subs.add_parser("build")
    run.add_argument("--slice", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--ssr-root", type=Path, required=True)
    run.add_argument("--model-cache", type=Path, required=True)
    run.add_argument("--device", default="cpu")
    run.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    if args.action == "verify":
        manifest = verify(args.artifact)
    else:
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        identity = encoder_settings(args.device, args.batch_size)
        manifest = build(args.output, args.slice, make_encoder(args.ssr_root, args.model_cache, identity),
                         encoding=identity)
    print(f"Verified {manifest['n_docs']:,} passages, {manifest['n_postings']:,} full postings, "
          f"{manifest['n_coarse8_postings']:,} coarse postings", flush=True)


if __name__ == "__main__":
    main()
