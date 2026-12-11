"""Reproducible SSR-tok four-arm benchmark on an MS MARCO passage slice."""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Experiments.src import ssr_benchmark_artifact as disk
from Experiments.src import ssr_native_audit as audit
from Experiments.src import ssr_posting_search as search
from Experiments.src import ssr_released_arms as released

SSR_REV = "423d61784ff8200ecb3f83b539fa111d45d604a7"
HF_REPO = "Y-Research-Group/SSR"
HF_REV = "54e943c4244da811b33e4cf1e914eea7106673b4"
PATCH = "legacy-config-non-cls-v1"
CHUNK_SIZE = 5000  # released sparse-cache default
ARM_NAMES = ("exhaustive", "paper_ssrpp", "sparse_cache", "e2e_index")


def connect_upstream(path=None, *, smoke=False):
    opts = [path] if path else [ROOT / "Experiments/cache/ssr-release-423d617", ROOT / "external/SSR"]
    for candidate in opts:
        if not (candidate / "ssr/retrieval/retriever.py").is_file():
            continue
        args = ["git", "-C", str(candidate)]
        if subprocess.check_output([*args, "rev-parse", "HEAD"], text=True).strip() != SSR_REV:
            raise ValueError(f"{candidate} is not the pinned SSR release {SSR_REV}")
        scope = "ssr/retrieval" if smoke else "ssr"
        changed = subprocess.check_output([*args, "status", "--porcelain", "--", scope], text=True)
        if changed:
            raise ValueError(f"{candidate} has modified upstream {scope}; pass a clean --ssr-root")
        sys.path.insert(0, str(candidate.resolve()))
        return
    raise ValueError(f"pass --ssr-root pointing at a checkout of {SSR_REV}")


def lines(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as file:
        yield from file


def input_rows(path):
    for line in lines(path):
        key, value = line.rstrip("\r\n").split("\t", 1)
        yield key, value


def sample_slice(collection, queries, qrels, *, n_docs, n_queries, seed):
    query_texts = dict(input_rows(queries))
    labels = {}
    for line in lines(qrels):
        if not line.strip():
            continue
        qid, _, pid, grade = line.split()
        if qid in query_texts:
            by_doc = labels.setdefault(qid, {})
            by_doc[pid] = max(int(grade), by_doc.get(pid, 0))
    judged = sorted(qid for qid, values in labels.items() if any(v > 0 for v in values.values()))
    if not 0 < n_queries <= len(judged):
        raise ValueError(f"requested {n_queries} queries but only {len(judged)} have positives")
    chosen = sorted(random.Random(seed).sample(judged, n_queries))
    relevant = {qid: labels[qid] for qid in chosen}
    mandatory = {pid for rel in relevant.values() for pid in rel}
    capacity = n_docs - len(mandatory)
    if capacity < 0:
        raise ValueError("the slice is too small to hold all selected judgments")
    rng = random.Random(seed ^ 0x5EED)
    found = set()
    extra = []
    seen = 0
    fingerprint = hashlib.sha256()
    for pid, text in input_rows(collection):
        fingerprint.update(f"{pid}\t{text}\n".encode("utf-8"))
        if pid in mandatory:
            found.add(pid)
            continue
        seen += 1
        if len(extra) < capacity:
            extra.append(pid)
        elif capacity:
            slot = rng.randrange(seen)
            if slot < capacity:
                extra[slot] = pid
    if found != mandatory:
        raise ValueError(f"{len(mandatory - found)} judged passages missing from collection")
    ids = mandatory.union(extra)
    if len(ids) != n_docs:
        raise ValueError(f"requested {n_docs} distinct passages but selected {len(ids)}")
    return ids, {qid: query_texts[qid] for qid in chosen}, {
        "protocol": "all judgments of seeded dev queries + seeded uniform reservoir of distractors",
        "positive_coverage": 1.0, "mandatory_passages": len(mandatory), "distractors": capacity,
        "positives": sum(v > 0 for rel in relevant.values() for v in rel.values()),
        "collection_size": seen + len(found), "collection_normalized_sha256": fingerprint.hexdigest(),
        "qrels": relevant,
    }


def file_hash(path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_slice(args, cache):
    path = cache / "slice"
    sources = (args.collection.resolve(), args.queries.resolve(), args.qrels.resolve())
    protocol = dict(n_docs=args.n_docs, n_queries=args.n_queries, seed=args.seed)
    # A moved source does not prevent score-only reuse; building verifies source identity.
    provenance = {
        "protocol": protocol, "source_names": [p.name for p in sources],
        "source_sha256": [file_hash(p) for p in sources],
    }
    if path.is_dir():
        info = disk.read_json(path / "slice.json")
        if info["provenance"] != provenance or file_hash(path / "corpus.tsv") != info["slice_sha256"]:
            raise ValueError("incompatible artifact slice; use a different --cache-dir")
        return info
    clock = time.perf_counter()
    ids, queries, report = sample_slice(*sources, **protocol)
    with disk.publish_dir(path) as tmp:
        found = set()
        with (tmp / "corpus.tsv").open("w", encoding="utf-8", newline="\n") as out:
            for pid, text in input_rows(sources[0]):
                if pid in ids:
                    if pid in found:
                        raise ValueError(f"duplicate selected native passage ID: {pid}")
                    found.add(pid)
                    out.write(f"{pid}\t{text}\n")
        if found != ids:
            raise ValueError("collection changed while selecting the slice")
        info = {"provenance": provenance, "query_texts": queries, "selection": report,
                "slice_sha256": file_hash(tmp / "corpus.tsv"), "slice_seconds": time.perf_counter() - clock}
        disk.write_json(tmp / "slice.json", info)
    return info


def checkpoint(path):
    from huggingface_hub import snapshot_download

    dest = path / "SSR-tok-patched"
    if dest.is_dir():
        if disk.read_json(dest / "source.json") != {"revision": HF_REV, "patch": PATCH}:
            raise ValueError("incompatible SSR-tok checkpoint cache")
        return dest
    source = Path(snapshot_download(HF_REPO, revision=HF_REV, allow_patterns=["SSR-tok/**"],
                                    cache_dir=path / "hf")) / "SSR-tok"
    with disk.publish_dir(dest) as tmp:
        shutil.copytree(source, tmp, dirs_exist_ok=True)
        modules_path = tmp / "modules.json"
        modules = disk.read_json(modules_path)
        sae, = [module for module in modules if module["type"].endswith("SparseAutoencoder")]
        sae["type"] = "ssr.sparse_autoencoder.SparseAutoencoder"
        config_path = tmp / sae["path"] / "config.json"
        config = disk.read_json(config_path)
        for key in ("center_inputs", "l2_normalize_inputs"):
            config.pop(key, None)
        config["token_scope"] = "non-cls"
        disk.write_json(config_path, config)
        disk.write_json(modules_path, modules)
        disk.write_json(tmp / "source.json", {"revision": HF_REV, "patch": PATCH})
    return dest


def make_encoder(model, device, batch_size):
    import torch
    from ssr.retrieval.sparse_repr import batch_dense_to_sparse

    def encode(texts, *, query):
        rows = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                dense = model.encode(batch, batch_size=len(batch), is_query=query, device=device,
                                     show_progress_bar=False, convert_to_tensor=True,
                                     normalize_embeddings=True)
                if not isinstance(dense, list):
                    dense = [dense] if dense.ndim == 2 else list(dense)
                rows.extend(batch_dense_to_sparse(dense, n_latents=model.sae_module.n_latents, topk=32))
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        return rows
    return encode


def smoke_inputs():
    from ssr.retrieval.sparse_repr import SparseTokenEmbeddings

    def pack(rows):
        i = np.full((len(rows), 12), -1, dtype=np.int32)
        v = np.zeros(i.shape, dtype=np.float32)
        for token, row in enumerate(rows):
            for slot, (lid, val) in enumerate(row):
                i[token, slot], v[token, slot] = lid, val
        return SparseTokenEmbeddings(i, v, 24)

    docs = [pack([[(0, .5), (1, .5)]]), pack([[(0, .5), (2, .125)], [(1, .5)]]),
            pack([[(0, .6)]]), pack([[(2, 1.)]]), pack([]),
            pack([[(3, 1.), (0, .125)]]),
            pack([[(j, (24 - j) / 32) for j in range(12)], [(j, .125) for j in range(8, 12)]])]
    queries = [pack([[(0, .8), (1, .6)]]), pack([[(2, 1.), (1, .25)]])]
    return [(f"p{i}", doc) for i, doc in enumerate(docs)], queries, {
        "query_texts": {"q0": "fixture a", "q1": "fixture b"}, "slice_sha256": "fixture-v2",
        "selection": {"protocol": "synthetic codes, not a quality benchmark",
                      "qrels": {"q0": {"p0": 1}, "q1": {"p3": 2}}},
    }


def build_artifact(args):
    import torch
    from ssr.retrieval.eval_mteb import load_ssr

    root = args.cache_dir
    root.mkdir(exist_ok=True, parents=True)
    smoke = args.stage == "smoke"
    if smoke:
        corpus, queries, meta = smoke_inputs()
        n_docs, n_latents, chunk_size = len(corpus), 24, 3
        lengths, checkpoint_id = {}, "fixture-v1"
        encode = None
    else:
        meta = prepare_slice(args, root)
        n_docs, n_latents, chunk_size = args.n_docs, 16384, CHUNK_SIZE
        corpus = input_rows(root / "slice/corpus.tsv")
        checkpoint_id = HF_REV
        lengths, queries, encode = {}, None, None
    identity = {
        "ssr_rev": SSR_REV, "checkpoint_revision": checkpoint_id, "legacy_patch": PATCH,
        "slice_sha256": meta["slice_sha256"], "slice_provenance": meta.get("provenance"),
        "n_docs": n_docs, "n_latents": n_latents, "shard_docs": chunk_size,
        "support": 12 if smoke else 32, "block_size": 64, "native_doc_coarse": 8,
        "encoding_device": None if smoke else args.encode_device,
        "encode_batch": None if smoke else args.encode_batch,
    }
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = disk.read_json(manifest_path)
        if manifest["layout"] != disk.LAYOUT or manifest["identity"] != identity:
            raise ValueError("incompatible artifact; use a different --cache-dir")
        return True
    partial_path = root / "build.json"
    if partial_path.exists():
        if disk.read_json(partial_path)["identity"] != identity:
            raise ValueError("incompatible partial build; use a different --cache-dir")
    else:
        disk.write_json(partial_path, {"identity": identity})
    shards = []
    max_tokens = 0
    encode_seconds = 0.
    shard_seconds = 0.

    def get_encoder():
        nonlocal encode, lengths
        if encode is None:
            model = load_ssr(checkpoint(root), args.encode_device)
            if (model.sae_module.topk, model.sae_module.n_latents) != (32, n_latents):
                raise ValueError("checkpoint does not match the fixed SSR-tok code geometry")
            model.eval()
            lengths = {"query_length": model.query_length, "document_length": model.document_length,
                       "query_expansion": model.do_query_expansion}
            encode = make_encoder(model, args.encode_device, args.encode_batch)
            disk.write_json(root / "encoder.json", lengths)
        return encode

    from itertools import islice
    rows = iter(corpus)
    for start in range(0, n_docs, chunk_size):
        batch = list(islice(rows, chunk_size))
        if not batch:
            raise ValueError(f"slice stopped at {start} before expected {n_docs} passages")
        ids, texts = zip(*batch)
        ids = list(ids)
        dest = root / f"shard-{start:07d}"
        if not dest.is_dir():
            clock = time.perf_counter()
            embeddings = texts if smoke else get_encoder()(texts, query=False)
            elapsed = time.perf_counter() - clock
            start_index = time.perf_counter()
            disk.build_shard(dest, embeddings, ids, n_latents, elapsed)
            index_seconds = time.perf_counter() - start_index
            disk.write_json(dest / "timing.json", {"index_seconds": index_seconds})
            print(f"encoded/indexed {start + len(ids)}/{n_docs}: {elapsed:.2f}s/{index_seconds:.2f}s", flush=True)
        stored = disk.read_json(dest / "shard.json")
        if stored["ids"] != ids:
            raise ValueError(f"shard ID mapping changed: {dest}")
        disk.check_inventory(dest, stored["files"])
        max_tokens = max(max_tokens, stored["max_tokens"])
        encode_seconds += stored["encode_seconds"]
        if (dest / "timing.json").is_file():
            shard_seconds += disk.read_json(dest / "timing.json")["index_seconds"]
        shards.append((dest, len(ids)))
    if next(rows, None) is not None or sum(n for _, n in shards) != n_docs:
        raise ValueError("slice does not have the expected number of rows")
    query_dir = root / "queries"
    if not query_dir.is_dir():
        clock = time.perf_counter()
        queries = queries if smoke else get_encoder()(list(meta["query_texts"].values()), query=True)
        with disk.publish_dir(query_dir) as tmp:
            disk.write_rows(tmp, queries)
            disk.write_json(tmp / "queries.json", {"encode_seconds": time.perf_counter() - clock,
                                                    "files": disk.inventory(tmp)})
    global_dir = root / "global"
    global_seconds = None
    if not global_dir.is_dir():
        clock = time.perf_counter()
        disk.build_global(global_dir, shards, n_latents)
        global_seconds = time.perf_counter() - clock
    if not smoke:
        lengths = disk.read_json(root / "encoder.json")
    disk.write_json(manifest_path, {
        "layout": disk.LAYOUT, "identity": identity, "n_docs": n_docs, "n_latents": n_latents,
        "max_tokens": max_tokens, "queries": list(meta["query_texts"]), "selection": meta["selection"],
        "shards": [[p.name, n] for p, n in shards], "model_lengths": lengths,
        "n_postings": len(disk.open_array(global_dir, "full_docs")),
        "n_coarse8_postings": len(disk.open_array(global_dir, "coarse8_docs")),
        "n_impacts": len(disk.open_array(global_dir, "impact_docs")),
        "array_bytes": sum(sum(disk.inventory(p).values()) for p in
                           [global_dir, query_dir, *(p for p, _ in shards)]),
        "times_s": {"encode_corpus": encode_seconds, "build_shards": shard_seconds,
                    "build_global": global_seconds,
                    "encode_queries": disk.read_json(query_dir / "queries.json")["encode_seconds"],
                    "select_slice": meta.get("slice_seconds")},
        "encoding_hardware": (torch.cuda.get_device_name(args.encode_device)
                              if not smoke and args.encode_device.startswith("cuda") else "cpu"),
    })
    return False


def ndcg10(ranking, qrels):
    def dcg(values):
        return sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(values[:10]))
    ideal = dcg(sorted(qrels.values(), reverse=True))
    return dcg([qrels.get(doc, 0) for doc in ranking]) / ideal if ideal else 0.


def summary(values):
    return {"mean": float(np.mean(values)), "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95))}


def native_metrics(result, qrels, truths):
    rows = result["rows"]
    calls = [row["ms"] for row in rows.values() if "ms" in row]
    metrics = {k: v for k, v in result.items() if k != "rows"}
    metrics.update(ms=None, **{"ndcg@10": None}, candidate_count=None,
                   candidate_recall_exact_top10=None, successful_queries=len(calls),
                   requested_queries=len(qrels))
    metrics["query_audit"] = {
        qid: {k: row[k] for k in ("empty_scans", "stale_scans", "replay_match")}
        for qid, row in rows.items()
    }
    if result["status"] != "ok":
        if calls:
            metrics["successful_raw_call_ms"] = summary(calls)
        return metrics
    metrics["ms"] = summary(calls)
    metrics["ndcg@10"] = summary([ndcg10([doc for doc, _ in row["ranked"]], qrels[qid])
                                 for qid, row in rows.items()])
    if all(row["candidates"] is not None for row in rows.values()):
        metrics["candidate_count"] = summary([len(row["candidates"]) for row in rows.values()])
        metrics["candidate_recall_exact_top10"] = summary([
            len(truths[qid].intersection(row["candidates"].tolist())) / len(truths[qid])
            if truths[qid] else 1. for qid, row in rows.items()
        ])
    return metrics


def validate_manifest(manifest):
    identity = manifest["identity"]
    smoke = identity["checkpoint_revision"] == "fixture-v1"
    expected = {
        "ssr_rev": SSR_REV, "legacy_patch": PATCH, "block_size": 64, "native_doc_coarse": 8,
        "checkpoint_revision": "fixture-v1" if smoke else HF_REV,
        "support": 12 if smoke else 32, "n_latents": 24 if smoke else 16384,
        "shard_docs": 3 if smoke else CHUNK_SIZE,
    }
    if manifest["layout"] != disk.LAYOUT or any(identity.get(k) != v for k, v in expected.items()):
        raise ValueError("incompatible artifact release, checkpoint, or layout")
    n_docs, n_latents = manifest["n_docs"], manifest["n_latents"]
    counts = [count for _, count in manifest["shards"]]
    query_ids = manifest["queries"]
    if (n_docs != identity["n_docs"] or n_latents != identity["n_latents"] or n_docs <= 0
            or sum(counts) != n_docs or counts[:-1] != [identity["shard_docs"]] * (len(counts) - 1)
            or not 1 <= counts[-1] <= identity["shard_docs"] or not query_ids
            or len(set(query_ids)) != len(query_ids)
            or set(query_ids) != set(manifest["selection"]["qrels"])):
        raise ValueError("incompatible artifact document, shard, or query metadata")
    return smoke


def validate_postings(postings, n_latents, expected_count):
    offsets = postings.offsets
    columns = ((postings.docs, np.int32), (postings.tokens, np.int16), (postings.values, np.float32))
    if (offsets.shape != (n_latents + 1,) or offsets.dtype != np.int64 or offsets[0] != 0
            or offsets[-1] != expected_count or np.any(np.diff(offsets) < 0)
            or any(a.shape != (expected_count,) or a.dtype != dtype for a, dtype in columns)):
        raise ValueError("incompatible artifact posting geometry")


def materialize_chunk(global_postings, start, count, path):
    """Make native contiguous per-latent shard lists from the existing global index."""
    path.mkdir()
    p = global_postings
    bounds = np.empty((len(p.offsets) - 1, 2), dtype=np.int64)
    for latent, (lo, hi) in enumerate(zip(p.offsets[:-1], p.offsets[1:])):
        a = p.docs[lo:hi]
        bounds[latent] = lo + np.searchsorted(a, [start, start + count])
    sizes = bounds[:, 1] - bounds[:, 0]
    offsets = np.r_[0, np.cumsum(sizes)]
    disk.save_array(path, "full_offsets", offsets)
    attrs = (("docs", np.int32), ("tokens", np.int16), ("values", np.float32))
    for attr, dtype in attrs:
        target = disk.allocate(path, f"full_{attr}", int(offsets[-1]), dtype)
        source = getattr(p, attr)
        for latent in np.flatnonzero(sizes):
            begin, end = bounds[latent]
            local = source[begin:end]
            target[offsets[latent]:offsets[latent + 1]] = local - start if attr == "docs" else local
        target.flush()
    return sum(disk.inventory(path).values())


class SharedNativeCorpus(released.ShardedCorpus):
    """Keep the upstream adapter's sequence protocol for forward-only durable shards."""

    def __init__(self, shards, n_latents, n_docs, global_postings, scratch):
        self.n_docs = n_docs
        self.shards = {}
        self.starts = []
        self.candidates = None
        self.scratch_bytes = 0
        start = 0
        for path, count in shards:
            posting_path = path
            if not (path / "full_offsets.npy").is_file():
                posting_path = scratch / path.name
                self.scratch_bytes += materialize_chunk(global_postings, start, count, posting_path)
            self.starts.append(start)
            self.shards[start] = (count, disk.read_rows(path, n_latents),
                                  disk.to_native(disk.get_postings(posting_path, "full"), count))
            start += count
        self.starts = np.asarray(self.starts)


def score_artifact(args, reused):
    if args.scratch_dir is not None:
        args.scratch_dir.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="ssr-sparse-cache-", dir=args.scratch_dir) as scratch:
        return _score_mapped_artifact(args, reused, Path(scratch))


def _score_mapped_artifact(args, reused, scratch):
    open_start = time.perf_counter()
    root = args.cache_dir
    manifest = disk.read_json(root / "manifest.json")
    smoke = validate_manifest(manifest)
    import numba
    import platform
    import torch
    from ssr.retrieval.exact_retriever import ExactSparseMaxSimRetriever
    from ssr.retrieval import index_accumulate_fast as fast
    from ssr.retrieval.maxsim import maxsim_query_vs_documents
    from ssr.retrieval.retriever import RetrieverConfig, SparseMaxSimRetriever
    from ssr.retrieval.sparse_repr import prune_sparse_rows

    identity = manifest["identity"]
    n_docs, n_latents = manifest["n_docs"], manifest["n_latents"]
    shards = [(root / name, n) for name, n in manifest["shards"]]
    ids = []
    for path, count in shards:
        data = disk.read_json(path / "shard.json")
        disk.check_inventory(path, data["files"])
        if len(data["ids"]) != count:
            raise ValueError(f"shard ID count mismatch: {path}")
        ids.extend(data["ids"])
    id_to_slot = {doc: i for i, doc in enumerate(ids)}
    if len(ids) != n_docs or len(id_to_slot) != n_docs or not all(isinstance(d, str) for d in ids):
        raise ValueError("invalid native passage ID mapping")
    global_dir, query_dir = root / "global", root / "queries"
    disk.check_inventory(global_dir, disk.read_json(global_dir / "global.json")["files"])
    query_meta = query_dir / "shard.json"
    if not query_meta.is_file():
        query_meta = query_dir / "queries.json"
    query_info = disk.read_json(query_meta)
    disk.check_inventory(query_dir, query_info["files"])
    for relative, digest in manifest.get("metadata_sha256", {}).items():
        if file_hash(root / relative) != digest:
            raise ValueError(f"artifact metadata digest mismatch: {relative}")
    p = disk.get_postings(global_dir, "full")
    c8 = disk.get_postings(global_dir, "coarse8")
    validate_postings(p, n_latents, manifest["n_postings"])
    validate_postings(c8, n_latents, manifest["n_coarse8_postings"])
    impact = disk.get_impacts(global_dir)
    if len(impact.docs) != manifest["n_impacts"] or len(impact.values) != len(impact.docs):
        raise ValueError("incompatible artifact impact geometry")
    exact = search.PostingSearch(p, n_docs, manifest["max_tokens"], impact)
    native_index = disk.to_native(p, n_docs, coarse=c8)
    if any(not (path / "full_offsets.npy").is_file() for path, _ in shards):
        maximum_bytes = p.docs.nbytes + p.tokens.nbytes + p.values.nbytes + len(shards) * (
            p.offsets.nbytes + 4096)
        if shutil.disk_usage(scratch).free < maximum_bytes:
            raise OSError(f"sparse-cache setup needs up to {maximum_bytes:,} scratch bytes; "
                          "use --scratch-dir on a larger filesystem")
    corpus = SharedNativeCorpus(shards, n_latents, n_docs, p, scratch)
    query = disk.read_rows(query_dir, n_latents)
    query_ids, qrels = manifest["queries"], manifest["selection"]["qrels"]
    if any(doc not in id_to_slot or not isinstance(grade, int) or grade < 0
           for rel in qrels.values() for doc, grade in rel.items()):
        raise ValueError("qrels contain missing native passage IDs or invalid grades")
    if (disk.open_array(query_dir, "starts").shape != (len(query_ids) + 1,)
            or query_info.get("ids", query_ids) != query_ids):
        raise ValueError("incompatible artifact query row count")
    open_seconds = time.perf_counter() - open_start
    pool, paper_k = (4, 3) if smoke else (32768, 2000)
    e2e_preflight = audit.coarse_row_preflight(p.offsets, c8.offsets, pool, n_docs)
    can_run_e2e = e2e_preflight["status"] != "blocked_incompatible_coarse_rows"
    ref_ids = np.random.default_rng(42).choice(n_docs, min(32, n_docs), replace=False)
    ref_docs = [corpus[i] for i in ref_ids]
    for i in range(min(4, len(query_ids))):
        q = query(i)
        masked = exact.exact(q, ref_ids)
        ref_scores = [maxsim_query_vs_documents(q, [doc], device="cpu")[0] if doc.n_tokens else 0.
                      for doc in ref_docs]
        np.testing.assert_allclose(masked, ref_scores, atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(masked, exact.exact(q)[ref_ids])

    def rank(local_ids, scores):
        return [(ids[i], float(score)) for i, score in zip(local_ids, scores)]

    def run_ours(arm, q):
        if arm == "exhaustive":
            scores = exact.exact(q)
            order = search.top_ids(scores, 10)
            return rank(order, scores[order]), None, {}
        if arm == "paper_ssrpp":
            stats = {}
            t = time.perf_counter()
            candidates, _ = exact.coarse(q, paper_k, stats=stats)
            stats["coarse_ms"] = 1e3 * (time.perf_counter() - t)
            t = time.perf_counter()
            scores = exact.exact(q, candidates)
            # Candidate order is coarse order, not the exact tie break.
            order = np.lexsort((candidates, -scores))[:10]
            stats["refine_ms"] = 1e3 * (time.perf_counter() - t)
            return rank(candidates[order], scores[order]), candidates, stats

    def run_sparse_cache(q, capture):
        return released.sparse_cache(q, corpus, ids, identity["shard_docs"], 10,
                                     capture_candidates=capture)

    def run_e2e(q, capture):
        return released.e2e_index(q, native_index, ids, pool, 10, capture_candidates=capture)

    clean_smoke_parity = None
    if smoke and can_run_e2e:
        from unittest.mock import patch

        # Verify the reused sparse-cache chunk adaptation equals the native rebuild.
        docs = [corpus[i] for i in range(n_docs)]
        cfg = RetrieverConfig(corpus_chunk_size=identity["shard_docs"])
        native_sc = SparseMaxSimRetriever(cfg)
        native_e2e = ExactSparseMaxSimRetriever(RetrieverConfig(mode="exact", index_two_phase=True,
                                                               two_phase_pool_size=pool))
        for i in range(len(query_ids)):
            q = query(i)
            with patch.multiple(fast, _STAMP_STATE={}, _POOL_STAMP_STATE={}):
                expected, = native_sc.retrieve(
                    query_sparse=[prune_sparse_rows(q, 8)], query_sparse_fine=[q], corpus_sparse=docs,
                    corpus_ids=ids, top_k=10, show_progress=False)
            with patch.multiple(fast, _STAMP_STATE={}, _POOL_STAMP_STATE={}):
                assert expected == run_sparse_cache(q, False)[0]
            with patch.multiple(fast, _STAMP_STATE={}, _POOL_STAMP_STATE={}):
                expected, = native_e2e.retrieve_from_e2e_index(
                    queries=[q], index=native_index, latent_remap=np.arange(n_latents),
                    corpus_ids=ids, top_k=10, show_progress=False)
            with patch.multiple(fast, _STAMP_STATE={}, _POOL_STAMP_STATE={}):
                assert expected == run_e2e(q, False)[0]
        clean_smoke_parity = True

    our_arms = ARM_NAMES[:2]
    for i in range(min(args.warmup, len(query_ids))):
        q = query(i)
        for arm in our_arms:
            run_ours(arm, q)
    observations = {arm: [] for arm in our_arms}
    rankings = {}
    truths = {}
    for i, qid in enumerate(query_ids):
        q = query(i)
        out = {}
        for arm in our_arms[i % 2:] + our_arms[:i % 2]:
            clock = time.perf_counter()
            ranked, candidates, stages = run_ours(arm, q)
            out[arm] = ranked, candidates, stages, 1000 * (time.perf_counter() - clock)
        truth = {id_to_slot[doc] for doc, _ in out["exhaustive"][0]}
        truths[qid] = truth
        rankings[qid] = {}
        for arm in our_arms:
            ranked, candidates, stages, elapsed = out[arm]
            rankings[qid][arm] = [(doc, float(score)) for doc, score in ranked]
            metrics = {"ms": elapsed, "ndcg@10": ndcg10([d for d, _ in ranked], qrels[qid]), **stages}
            if candidates is not None:
                metrics["candidate_count"] = len(candidates)
                metrics["candidate_recall_exact_top10"] = (
                    len(truth.intersection(candidates.tolist())) / len(truth) if truth else 1.)
            observations[arm].append(metrics)
        if i == 0 or (i + 1) % 25 == 0:
            print(f"scored {i + 1}/{len(query_ids)} queries with Eq. 4/Eq. 12", flush=True)
    arms = {arm: {k: summary([row[k] for row in samples]) for k in samples[0]}
            for arm, samples in observations.items()}
    queries = [query(i) for i in range(len(query_ids))]
    for arm, runner in (("sparse_cache", run_sparse_cache), ("e2e_index", run_e2e)):
        if arm == "e2e_index" and not can_run_e2e:
            result = {"status": e2e_preflight["status"], "rows": {},
                      "errors": [], "audit_mismatches": [], "stale_query_ids": [], "warmup_notes": []}
        else:
            print(f"{arm}: starting separate timed and audit passes", flush=True)
            result = audit.run_native_sequence(queries, query_ids, args.warmup, runner)
        arms[arm] = native_metrics(result, qrels, truths)
        print(f"{arm}: {result['status']}", flush=True)
        for qid in query_ids:
            # Retain exactly what native timed calls returned for diagnosis,
            # including scores known to be stale. Missing/failed is null, not [].
            rankings[qid][arm] = result["rows"].get(qid, {}).get("ranked")
    arms["e2e_index"]["index_preflight"] = e2e_preflight
    return {
        "manifest": manifest, "cache_dir": str(root), "cache_reused": reused, "query_ids": query_ids,
        "artifact_open_seconds": open_seconds,
        "sparse_cache_scratch_bytes": corpus.scratch_bytes,
        "pair_parity": True, "released_rank_parity": clean_smoke_parity,
        "results_kind": "synthetic-smoke" if smoke else ("msmarco-500k" if n_docs == 500000 else "pilot"),
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {"cpu": platform.processor() or platform.machine(), "platform": platform.platform(),
                     "logical_cpus": os.cpu_count(), "torch": torch.__version__, "numba": numba.__version__,
                     "numpy": np.__version__, "torch_threads": torch.get_num_threads(),
                     "numba_threads": numba.get_num_threads(), "search_device": "cpu",
                     "warmup_queries": min(args.warmup, len(query_ids))},
        "pools": {"paper_ssrpp": paper_k, "sparse_cache": 2000, "e2e_index": pool},
        "arms": arms,
        "native_protocol": "arm-isolated timed pass and equivalent isolated untimed audit replay",
        "per_query_rankings": rankings,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "pilot", "build", "score", "all"), default="all")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path,
                        help="temporary native sparse-cache chunk files (defaults to system temp)")
    parser.add_argument("--results", type=Path, default=ROOT / "Experiments/results/msmarco_ssr.json")
    parser.add_argument("--ssr-root", type=Path)
    for field in ("collection", "queries", "qrels"):
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--n-docs", type=int, default=500000)
    parser.add_argument("--n-queries", type=int, default=200)
    parser.add_argument("--seed", type=int, default=419)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--encode-batch", type=int, default=16)
    parser.add_argument("--encode-device", default="cpu")
    args = parser.parse_args(argv)
    args.cache_dir = args.cache_dir.resolve()
    if args.stage in ("pilot", "build", "all"):
        if not all((args.collection, args.queries, args.qrels)):
            parser.error("build stages require --collection, --queries, and --qrels")
        if args.n_docs != 500000 and args.stage != "pilot":
            parser.error("the experiment has 500,000 passages; use --stage pilot for a smaller slice")
    if min(args.n_docs, args.n_queries, args.threads, args.encode_batch) < 1 or args.warmup < 1:
        parser.error("counts, threads, encode batch and warmup must be positive")
    smoke_cache = args.stage == "score" and validate_manifest(
        disk.read_json(args.cache_dir / "manifest.json"))
    connect_upstream(args.ssr_root, smoke=args.stage == "smoke" or smoke_cache)
    import numba
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    numba.set_num_threads(args.threads)
    reused = True if args.stage == "score" else build_artifact(args)
    if args.stage != "build":
        report = score_artifact(args, reused)
        args.results.parent.mkdir(parents=True, exist_ok=True)
        disk.write_json(args.results, report)
        print(args.results, flush=True)


if __name__ == "__main__":
    main()
