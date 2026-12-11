"""Verify, restore, or evaluate the two BEIR latent-IDF bundles offline."""

import argparse
import gc
import json
from pathlib import Path
import platform
import time

import numpy as np

from Experiments.src import latent_idf as scoring
from Experiments.src import latent_idf_artifact as disk
from Experiments.src import latent_idf_encoding as enc


def rank_diagnostics(root, paths, k, df, n_docs):
    results = {}
    for lower, upper in [(0, 32), (32, 64), (64, 128)]:
        if upper > k:
            break
        results[lower, upper] = [0, 0.0, 0]
    for path in paths:
        with np.load(root / path) as shard:
            indices, values = shard["indices"], shard["values"]
        for (lower, upper), counts in results.items():
            ids, raw = indices[:, lower:upper], values[:, lower:upper]
            use = raw > 0
            counts[0] += int(np.count_nonzero(use))
            counts[1] += float(raw[use].sum(dtype=np.float64))
            counts[2] += int(df[ids[use]].sum())
    return {f"{a+1}-{b}": {"n_positive_raw_activations": n,
                           "mean_raw_activation": activation / n if n else None,
                           "mean_doc_prevalence": prevalence / (n * n_docs) if n else None}
            for (a, b), (n, activation, prevalence) in results.items()}


def _per_query_gain(arm, metric, qids):
    return np.array([arm["per_query"][qid]["idf"][metric] -
                     arm["per_query"][qid]["base"][metric] for qid in qids])


def verify_sources(bundle, official_data):
    """Compare restored IDs and qrels against independently acquired BEIR archives."""
    from Experiments.scripts import build_msmarco_ssr as pinned

    manifest = disk.verify(bundle)
    if set(manifest["datasets"]) != set(enc.DATASETS):
        raise ValueError("the combined artifact must contain exactly both BEIR datasets")
    receipt = {}
    for slug, expected in enc.DATASETS.items():
        file = official_data / f"{slug}.zip"
        official = enc.load_beir(file, slug)
        digest = enc.sha256(file)
        restored = disk.open_split(bundle / slug)
        meta = restored["meta"]
        identity = meta["identity"]
        expected_model = pinned.encoder_settings(identity["encoding_device"], identity["encode_batch"])
        if (identity["smoke"] or identity["dataset"] != slug or identity["split"] != "test" or
                identity["width"] != 128 or meta["n_latents"] != enc.N_LATENTS or
                any(identity.get(key) != value for key, value in expected_model.items()) or
                identity["data_sha256"] != digest or (meta["n_docs"], meta["n_queries"]) != expected or
                restored["doc_ids"] != [did for did, _ in official.documents] or
                restored["query_ids"] != [qid for qid, _ in official.queries] or
                restored["qrels"] != official.qrels):
            raise ValueError(f"{slug} full test identity, IDs or graded qrels mismatch")
        n_rows, n_tokens = 0, 0
        for path in meta["docs"]:
            with np.load(bundle / slug / path) as shard:
                indices, values, offsets = shard["indices"], shard["values"], shard["offsets"]
            if (indices.shape != values.shape or indices.shape != (offsets[-1], identity["width"]) or
                    offsets[0] != 0 or np.any(np.diff(offsets) < 0)):
                raise ValueError(f"{slug} malformed ranked code block: {path}")
            n_rows += len(offsets) - 1
            n_tokens += int(offsets[-1])
        if n_rows != expected[0]:
            raise ValueError(f"{slug} ranked codes do not cover the full corpus")
        receipt[slug] = {"n_docs": meta["n_docs"], "n_queries": meta["n_queries"],
                         "n_doc_tokens": n_tokens, "n_k32_postings": meta["n_k32_postings"],
                         "grade_histogram": meta["grade_histogram"], "model": identity}
        del restored
    settings = [{k: v for k, v in split["model"].items() if k not in {"dataset", "source", "data_sha256"}}
                for split in receipt.values()]
    if settings[0] != settings[1]:
        raise ValueError("the two bundles use different encoding settings")
    return {"manifest_sha256": enc.sha256(bundle / "manifest.json"), "verified": receipt}


def evaluate(bundle, supports, output):
    manifest = disk.verify(bundle)
    digest = enc.sha256(bundle / "manifest.json")
    if output.exists():
        report = json.loads(output.read_text(encoding="utf-8"))
        if report["manifest_sha256"] != digest or report["host"] != platform.platform():
            raise ValueError("use a new report path with a different bundle or host")
    else:
        report = {"manifest_sha256": digest, "host": platform.platform(),
                  "qrels": "BEIR test; linear gain; binary grades separate",
                  "weight": "1 + ln((N+1)/(df_K+1)); query-only, no renormalization",
                  "ties": "ascending lexicographic external document ID",
                  "bootstrap": {"seed": 42, "draws": 10_000}, "datasets": {}}
    for k in sorted(set(supports)):
        for slug in manifest["datasets"]:
            root = bundle / slug
            meta = manifest["datasets"][slug]
            result = report["datasets"].setdefault(slug, {
                "dataset_settings": meta["identity"], "n_docs": meta["n_docs"],
                "n_queries": meta["n_queries"], "grade_histogram": meta["grade_histogram"],
                "encode_seconds": meta["encode_seconds"],
                "artifact_k32_build_seconds": meta["posting_build_seconds"], "arms": {}})
            arms = result["arms"]
            if str(k) in arms:
                continue
            print(f"{slug} K{k}: preparing full corpus", flush=True)
            started = time.perf_counter()
            stored = disk.open_split(root, k)
            postings = stored["postings"]
            df = scoring.document_frequency(postings)
            weights = scoring.idf_weights(df, meta["n_docs"])
            search = scoring.make_search(postings, meta["n_docs"], stored["max_tokens"])
            prep_seconds = time.perf_counter() - started
            qids = stored["query_ids"]
            paired = scoring.score_pairs(search, stored["doc_ids"], list(zip(qids, stored["query_rows"])),
                                         weights, stored["qrels"])
            arms[str(k)] = {
                "summary": scoring.summarize(paired), "per_query": paired,
                "cold_local_load_or_build_and_df_seconds": prep_seconds,
                "n_postings": len(postings.docs), "n_active_latents": int(np.count_nonzero(df)),
                "rank_bands": rank_diagnostics(root, meta["docs"], k, df, meta["n_docs"])}
            if "32" in arms:
                result["gain_interaction_vs_k32"] = {
                    other: {metric: scoring.paired_summary(
                        _per_query_gain(arms[other], metric, qids) -
                        _per_query_gain(arms["32"], metric, qids))
                            for metric in ("ndcg10", "binary_ndcg10")}
                    for other in ("64", "128") if other in arms}
            enc.write_json(output, report)
            print(f"{slug} K{k}: {arms[str(k)]['summary']}", flush=True)
            del stored, postings, search
            gc.collect()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    restore = sub.add_parser("restore")
    restore.add_argument("parts", type=Path)
    restore.add_argument("bundle", type=Path)
    verify = sub.add_parser("verify")
    verify.add_argument("bundle", type=Path)
    verify.add_argument("official_data", type=Path)
    score = sub.add_parser("score")
    score.add_argument("bundle", type=Path)
    score.add_argument("output", type=Path)
    score.add_argument("--supports", nargs="+", type=int, choices=[32, 64, 128], default=[32])
    args = parser.parse_args(argv)
    if args.action == "restore":
        print(f"Verified both splits: {list(disk.restore(args.parts, args.bundle)['datasets'])}")
    elif args.action == "verify":
        print(json.dumps(verify_sources(args.bundle, args.official_data), indent=2))
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        evaluate(args.bundle, args.supports, args.output)


if __name__ == "__main__":
    main()
