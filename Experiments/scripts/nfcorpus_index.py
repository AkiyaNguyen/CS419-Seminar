"""On-disk NFCorpus SSR-tok index shared by later notebooks.

The inverted index is a function of the corpus sparse codes, ``n_latents``, and
``block_size``. Queries are stored beside it so a later run can score without
encoding again. Attach the private dataset ``<owner>/nfcorpus-ssr-tok-index``
and pass that directory as ``--index-dir``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATASET_SLUG = "nfcorpus-ssr-tok-index"
INPUT_DIRNAME = "nfcorpus-ssr-tok-index"
LAYOUT = "nfcorpus-ssr-tok-index-v1"

POSTINGS = "postings.npz"
QUERIES = "nfcorpus_queries.npz"
CORPUS = "nfcorpus_corpus.npz"
IDS = "ids.npz"
RELEVANT = "relevant.json"
QRELS = "qrels_test.tsv"
MANIFEST = "manifest.json"


def kaggle_input_dir() -> Path:
    return Path("/kaggle/input") / INPUT_DIRNAME


def local_cache_dir(repo_root: Path) -> Path:
    return repo_root / "Experiments" / "cache" / "nfcorpus_ssr_index"


def _save_sparse(path: Path, rows: list) -> None:
    max_tokens = max(row.n_tokens for row in rows)
    width = max(row.k for row in rows)
    n_latents = int(rows[0].n_latents)
    indices = np.full((len(rows), max_tokens, width), -1, dtype=np.int32)
    values = np.zeros((len(rows), max_tokens, width), dtype=np.float32)
    lengths = np.zeros(len(rows), dtype=np.int32)
    for i, row in enumerate(rows):
        n_tok = row.n_tokens
        lengths[i] = n_tok
        indices[i, :n_tok, : row.k] = row.indices
        values[i, :n_tok, : row.k] = row.values
    np.savez_compressed(
        path,
        indices=indices,
        values=values,
        lengths=lengths,
        n_latents=np.int32(n_latents),
    )


def _as_relevant(relevant: dict) -> dict[str, dict[str, int]]:
    cleaned: dict[str, dict[str, int]] = {}
    for query_id, docs in relevant.items():
        cleaned[str(query_id)] = {str(doc_id): int(rel) for doc_id, rel in docs.items()}
    return cleaned


def save_bundle(
    dest: Path,
    *,
    index,
    queries: list,
    corpus: list,
    query_ids: list[str],
    corpus_ids: list[str],
    relevant: dict,
    qrels_path: Path | None,
    model_note: str,
    ssr_commit: str,
) -> None:
    """Write postings, sparse codes, ids, and qrels for a later notebook."""
    if len(corpus_ids) != len(corpus) or int(index.n_docs) != len(corpus):
        raise SystemExit(
            f"corpus alignment failed: ids={len(corpus_ids)} rows={len(corpus)} index={index.n_docs}"
        )
    if len(query_ids) != len(queries):
        raise SystemExit(f"query alignment failed: ids={len(query_ids)} rows={len(queries)}")
    dest.mkdir(parents=True, exist_ok=True)
    compact = index.compact
    np.savez(
        dest / POSTINGS,
        latent_ids=np.asarray(compact.latent_ids, dtype=np.int32),
        offsets=np.asarray(compact.offsets, dtype=np.int64),
        doc_idx=np.asarray(compact.doc_idx, dtype=np.int32),
        token_idx=np.asarray(compact.token_idx, dtype=np.int16),
        values=np.asarray(compact.values, dtype=np.float32),
        n_latents=np.int32(index.n_latents),
        block_size=np.int32(index.block_size),
        n_docs=np.int32(index.n_docs),
    )
    _save_sparse(dest / QUERIES, queries)
    _save_sparse(dest / CORPUS, corpus)
    np.savez(
        dest / IDS,
        query_ids=np.asarray(query_ids),
        corpus_ids=np.asarray(corpus_ids),
    )
    relevant_path = dest / RELEVANT
    relevant_path.write_text(
        json.dumps(_as_relevant(relevant), ensure_ascii=True, sort_keys=True),
        encoding="utf-8",
    )
    if qrels_path is not None and qrels_path.is_file():
        (dest / QRELS).write_bytes(qrels_path.read_bytes())
    with np.load(dest / POSTINGS) as postings:
        manifest = {
            "layout": LAYOUT,
            "dataset": "nfcorpus",
            "split": "test",
            "checkpoint": "Y-Research-Group/SSR/SSR-tok",
            "token_scope": "non-cls",
            "ssr_commit": ssr_commit,
            "block_size": int(postings["block_size"]),
            "n_latents": int(postings["n_latents"]),
            "n_docs": int(postings["n_docs"]),
            "n_queries": len(queries),
            "n_postings": int(postings["doc_idx"].shape[0]),
            "model_note": model_note,
            "dataset_slug": DATASET_SLUG,
            "files": {
                "postings": POSTINGS,
                "queries": QUERIES,
                "corpus": CORPUS,
                "ids": IDS,
                "relevant": RELEVANT,
                "qrels": QRELS,
            },
        }
    (dest / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name in (POSTINGS, QUERIES, CORPUS, IDS, RELEVANT, MANIFEST):
        path = dest / name
        print(f"saved {name} {path.stat().st_size} bytes", flush=True)


def read_manifest(root: Path) -> dict:
    path = root / MANIFEST
    if not path.is_file():
        raise SystemExit(f"missing index manifest: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("layout") != LAYOUT:
        raise SystemExit(f"unsupported index layout: {manifest.get('layout')}")
    if manifest.get("dataset") != "nfcorpus" or manifest.get("split") != "test":
        raise SystemExit(f"index is not NFCorpus test: {manifest.get('dataset')} {manifest.get('split')}")
    return manifest


def open_index(root: Path):
    """Rebuild ``BlockInvertedIndex`` from the saved columnar postings."""
    manifest = read_manifest(root)
    with np.load(root / POSTINGS) as postings:
        latent_ids = np.array(postings["latent_ids"])
        offsets = np.array(postings["offsets"])
        doc_idx = np.array(postings["doc_idx"])
        token_idx = np.array(postings["token_idx"])
        values = np.array(postings["values"])
        n_latents = int(postings["n_latents"])
        block_size = int(postings["block_size"])
        n_docs = int(postings["n_docs"])
    from ssr.retrieval.compact_postings import CompactPostings
    from ssr.retrieval.inverted_index import BlockInvertedIndex

    compact = CompactPostings(
        latent_ids=latent_ids,
        offsets=offsets,
        doc_idx=doc_idx,
        token_idx=token_idx,
        values=values,
    )
    if int(compact.doc_idx.shape[0]) != int(manifest["n_postings"]):
        raise SystemExit("posting count does not match the manifest")
    index = BlockInvertedIndex(
        n_latents=n_latents,
        block_size=block_size,
    )
    index.n_docs = n_docs
    index.compact = compact
    index.finalize_block_latents()
    return index


def load_sparse(path: Path) -> list:
    from ssr.retrieval.sparse_repr import SparseTokenEmbeddings

    with np.load(path) as payload:
        indices = np.array(payload["indices"])
        values = np.array(payload["values"])
        lengths = np.array(payload["lengths"])
        n_latents = int(payload["n_latents"])
    rows = []
    for i, n_tok in enumerate(lengths.tolist()):
        rows.append(
            SparseTokenEmbeddings(
                indices=np.ascontiguousarray(indices[i, :n_tok]),
                values=np.ascontiguousarray(values[i, :n_tok]),
                n_latents=n_latents,
            )
        )
    return rows


def load_ids(root: Path) -> tuple[list[str], list[str]]:
    with np.load(root / IDS, allow_pickle=True) as payload:
        query_ids = [str(item) for item in payload["query_ids"].tolist()]
        corpus_ids = [str(item) for item in payload["corpus_ids"].tolist()]
    return query_ids, corpus_ids


def load_relevant(root: Path) -> dict[str, dict[str, int]]:
    return _as_relevant(json.loads((root / RELEVANT).read_text(encoding="utf-8")))


def load_scoring_inputs(root: Path):
    """Load the saved index plus the sparse rows and qrels it was built from."""
    root = root.resolve()
    manifest = read_manifest(root)
    queries = load_sparse(root / QUERIES)
    corpus = load_sparse(root / CORPUS)
    query_ids, corpus_ids = load_ids(root)
    relevant = load_relevant(root)
    if len(queries) != int(manifest["n_queries"]) or len(query_ids) != len(queries):
        raise SystemExit("query cache does not match the manifest")
    if len(corpus) != int(manifest["n_docs"]) or len(corpus_ids) != len(corpus):
        raise SystemExit("corpus cache does not match the manifest")
    index = open_index(root)
    if int(index.n_docs) != len(corpus):
        raise SystemExit("loaded index doc count does not match the corpus cache")
    print(
        f"reused index {root} postings={manifest['n_postings']} "
        f"docs={manifest['n_docs']} queries={manifest['n_queries']}",
        flush=True,
    )
    return queries, corpus, index, corpus_ids, query_ids, relevant, str(manifest["model_note"])
