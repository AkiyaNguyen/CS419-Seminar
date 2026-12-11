"""Reusable BEIR test bundles with native IDs, grades, exact K32 postings and ranked codes."""

from contextlib import closing
import gzip
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time

import numpy as np

from Experiments.scripts.package_msmarco_ssr import BUFFER, PART_BYTES, PartsReader, PartsWriter
from Experiments.scripts.prepare_msmarco_ssr import publish_dir
from . import latent_idf as scoring
from . import latent_idf_encoding as enc
from .ssr_posting_search import Postings, compact

LAYOUT = "beir-ssr-tok-ranked-token-index-v1"
POSTING_COLUMNS = ("offsets", "docs", "tokens", "values")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _files(root):
    return {path.relative_to(root).as_posix(): {"bytes": path.stat().st_size,
             "sha256": enc.sha256(path)} for path in sorted(root.rglob("*"))
            if path.is_file() and path != root / "manifest.json"}


def build_postings(paths, k):
    shards, sizes, max_tokens = [], [], 0
    for path in paths:
        rows = [enc.normalized_prefix(i, v, k) for i, v in enc.read_batch(path)]
        sizes.append(len(rows))
        max_tokens = max(max_tokens, max(len(row.indices) for row in rows))
        shards.append(compact(rows, enc.N_LATENTS))
    return scoring.combine_postings(shards, sizes, enc.N_LATENTS), max_tokens


def build_split(root, split, encoder, identity, *, chunk_size=128):
    root.mkdir(parents=True, exist_ok=True)
    if (root / "split.json").exists():
        existing = _read_json(root / "split.json")
        if existing["identity"] != identity:
            raise ValueError(f"{root} was built with different settings")
        return existing
    # Persist original string IDs and all grades for evaluated queries.
    enc.write_json(root / "qrels.json", split.qrels)
    enc.write_json(root / "ids.json", {"doc_ids": [doc for doc, _ in split.documents],
                                       "query_ids": [qid for qid, _ in split.queries]})
    started = time.perf_counter()
    docs = enc.encode_cached(root / "docs", split.documents, lambda s: encoder(s, query=False),
                             width=identity["width"], chunk_size=chunk_size)
    queries = enc.encode_cached(root / "queries", split.queries, lambda s: encoder(s, query=True),
                                width=identity["width"], chunk_size=chunk_size)
    encode_seconds = time.perf_counter() - started
    started = time.perf_counter()
    postings, max_tokens = build_postings(docs, 32)
    dst = root / "k32"
    dst.mkdir(exist_ok=True)
    for key in POSTING_COLUMNS:
        np.save(dst / f"{key}.npy", getattr(postings, key), allow_pickle=False)
    meta = {"identity": identity, "n_docs": len(split.documents), "n_queries": len(split.queries),
            "n_latents": enc.N_LATENTS, "max_doc_tokens": max_tokens,
            "grade_histogram": {str(v): sum(v == g for r in split.qrels.values() for g in r.values())
                                for v in sorted({g for r in split.qrels.values() for g in r.values()})},
            "n_k32_postings": len(postings.docs), "encode_seconds": encode_seconds,
            "posting_build_seconds": time.perf_counter() - started,
            "docs": [p.relative_to(root).as_posix() for p in docs],
            "queries": [p.relative_to(root).as_posix() for p in queries]}
    enc.write_json(root / "split.json", meta)
    return meta


def open_split(root, k=32):
    meta = _read_json(root / "split.json")
    if not 0 < k <= meta["identity"]["width"]:
        raise ValueError("requested support is not in this artifact")
    ids = _read_json(root / "ids.json")
    qrels = _read_json(root / "qrels.json")
    if (len(ids["doc_ids"]) != meta["n_docs"] or sorted(qrels) != ids["query_ids"] or
            len(qrels) != meta["n_queries"] or
            ids["doc_ids"] != sorted(set(ids["doc_ids"]))):
        raise ValueError("invalid or misaligned external ids and judgments")
    if any(not isinstance(grade, int) or grade < 0 for row in qrels.values() for grade in row.values()):
        raise ValueError("invalid judgment grade")
    query_rows = [enc.normalized_prefix(i, v, k) for path in meta["queries"]
                  for i, v in enc.read_batch(root / path)]
    if len(query_rows) != meta["n_queries"]:
        raise ValueError("invalid query code count")
    if k == 32:
        arrays = [np.load(root / "k32" / f"{name}.npy", mmap_mode="r") for name in POSTING_COLUMNS]
        postings = Postings(*arrays)
        if (len(postings.offsets) != enc.N_LATENTS + 1 or
                any(len(a) != meta["n_k32_postings"] for a in arrays[1:]) or
                postings.offsets[-1] != meta["n_k32_postings"]):
            raise ValueError("invalid K32 postings")
        max_tokens = meta["max_doc_tokens"]
    else:
        postings, max_tokens = build_postings([root / path for path in meta["docs"]], k)
    return {**ids, "qrels": qrels, "query_rows": query_rows, "postings": postings,
            "max_tokens": max_tokens, "meta": meta}


def finish_bundle(root, datasets):
    splits = {dataset: _read_json(root / dataset / "split.json") for dataset in datasets}
    meta = {"layout": LAYOUT, "datasets": splits, "files": _files(root)}
    enc.write_json(root / "manifest.json", meta)
    return meta


def verify(root):
    meta = _read_json(root / "manifest.json")
    if meta["layout"] != LAYOUT or meta["files"] != _files(root):
        raise ValueError("artifact checksum, file set or layout mismatch")
    return meta


def pack(root, dest, *, part_bytes=PART_BYTES):
    if part_bytes <= 0:
        raise ValueError("part size must be positive")
    meta = verify(root)
    with publish_dir(dest) as tmp:
        with closing(PartsWriter(tmp, part_bytes)) as stream:
            with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=1, mtime=0) as zipped:
                with tarfile.open(fileobj=zipped, mode="w|", bufsize=BUFFER) as archive:
                    for name in ["manifest.json", *sorted(meta["files"])]:
                        source = root / name
                        info = tarfile.TarInfo(name)
                        info.size = source.stat().st_size
                        with source.open("rb") as file:
                            archive.addfile(info, file)
        info = {"layout": LAYOUT, "datasets": sorted(meta["datasets"]),
                "manifest_sha256": enc.sha256(root / "manifest.json"),
                "parts": [{"name": name, "bytes": (tmp / name).stat().st_size,
                           "sha256": enc.sha256(tmp / name)} for name in stream.names]}
        enc.write_json(tmp / "package.json", info)
    return info


def verify_package(parts):
    info = _read_json(parts / "package.json")
    if info["layout"] != LAYOUT or not info["parts"]:
        raise ValueError("unknown or empty index package")
    files = []
    for i, part in enumerate(info["parts"]):
        name = f"index.part{i:05d}.bin"
        file = parts / name
        if (part["name"] != name or file.stat().st_size != part["bytes"] or
                enc.sha256(file) != part["sha256"]):
            raise ValueError(f"part checksum or order mismatch: {name}")
        files.append(file)
    return info, files


def restore(parts, dest):
    info, files = verify_package(parts)
    with publish_dir(dest) as tmp:
        seen = set()
        with closing(PartsReader(files)) as stream, tarfile.open(
                fileobj=stream, mode="r|gz", bufsize=BUFFER) as archive:
            for entry in archive:
                name = PurePosixPath(entry.name)
                if (not entry.isfile() or name.is_absolute() or ".." in name.parts or
                        name.as_posix() != entry.name or entry.name in seen or
                        (entry.name != "manifest.json" and name.parts[0] not in enc.DATASETS)):
                    raise ValueError(f"unexpected archive entry: {entry.name}")
                seen.add(entry.name)
                out = tmp.joinpath(*name.parts)
                out.parent.mkdir(exist_ok=True, parents=True)
                with archive.extractfile(entry) as source, out.open("xb") as target:
                    shutil.copyfileobj(source, target, length=BUFFER)
        if enc.sha256(tmp / "manifest.json") != info["manifest_sha256"]:
            raise ValueError("restored manifest digest mismatch")
        return verify(tmp)
