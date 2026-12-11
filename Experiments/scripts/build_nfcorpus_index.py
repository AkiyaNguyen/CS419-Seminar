"""Encode NFCorpus test with SSR-tok and save the inverted index."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import kaggle_nfcorpus as environment  # noqa: E402
import nfcorpus_index  # noqa: E402


def _check_reloaded(queries, corpus, root: Path) -> None:
    from compare_index_maxsim import exact_maxsim_from_index
    from ssr.retrieval.maxsim import maxsim_pair

    reloaded = nfcorpus_index.open_index(root)
    n_docs = len(corpus)
    max_tokens = max(row.n_tokens for row in corpus)
    scores = exact_maxsim_from_index(queries[0], reloaded, n_docs, max_tokens)
    doc_ids = sorted({0, n_docs // 2, n_docs - 1})
    for doc_i in doc_ids:
        pair = maxsim_pair(queries[0], corpus[doc_i])
        got = float(scores[doc_i])
        if abs(pair - got) > 1e-4:
            raise SystemExit(
                f"reloaded index diverged at doc {doc_i}: pair={pair} index={got}"
            )
    print(f"reload check PASS docs={doc_ids}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from compare_index_maxsim import (
        encode_split,
        prepare_checkpoint,
        prepare_nfcorpus,
    )
    from ssr.retrieval.eval_mteb import load_ssr
    from ssr.retrieval.inverted_index import build_chunk_index
    from ssr.retrieval.mteb_io import load_mteb_split

    cache_dir = args.cache_dir.resolve()
    data_dir = cache_dir / "mteb"
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    prepare_nfcorpus(data_dir)
    split = load_mteb_split(data_dir, "nfcorpus", "test")
    model_dir = prepare_checkpoint(cache_dir)
    model = load_ssr(model_dir, args.device)
    if model.sae_module.token_scope != "non-cls":
        raise SystemExit(f"expected token_scope=non-cls, got {model.sae_module.token_scope}")
    model_note = (
        f"Lengths from the checkpoint: query {model.query_length}, "
        f"document {model.document_length}, query expansion {model.do_query_expansion}, "
        f"SAE token_scope {model.sae_module.token_scope}, topk {model.sae_module.topk}, "
        f"n_latents {model.sae_module.n_latents}."
    )
    print(model_note, flush=True)
    queries, corpus = encode_split(model, split, args.device, cache_dir)
    del model
    gc.collect()
    n_latents = int(corpus[0].n_latents)
    index = build_chunk_index(corpus, n_latents=n_latents, block_size=512)
    print(
        f"built index docs={index.n_docs} postings={index.compact.n_postings} "
        f"bytes={index.memory_bytes_estimate()}",
        flush=True,
    )
    qrels_path = data_dir / "nfcorpus" / "qrels" / "test.tsv"
    nfcorpus_index.save_bundle(
        args.output.resolve(),
        index=index,
        queries=queries,
        corpus=corpus,
        query_ids=list(split.query_ids),
        corpus_ids=list(split.corpus_ids),
        relevant=split.relevant_docs,
        qrels_path=qrels_path if qrels_path.is_file() else None,
        model_note=model_note,
        ssr_commit=environment.SSR_COMMIT,
    )
    del index
    gc.collect()
    _check_reloaded(queries, corpus, args.output.resolve())
    saved = nfcorpus_index.read_manifest(args.output.resolve())
    if int(saved["n_docs"]) != len(corpus) or int(saved["block_size"]) != 512:
        raise SystemExit(f"manifest does not describe this build: {saved}")
    if int(saved["n_postings"]) <= 0:
        raise SystemExit("saved index has no postings")
    print(f"index ready {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
