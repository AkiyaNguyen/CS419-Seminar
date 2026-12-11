"""Incremental, mmap-backed shared index for the four-arm experiment."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .ssr_posting_search import Impacts, Postings, compact, make_impact_index

LAYOUT = "ssr-tok-four-arm-v1"
POSTING_COLUMNS = ("docs", "tokens", "values")


def write_json(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as file:
        temporary = Path(file.name)
        json.dump(payload, file, indent=2, allow_nan=False)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def publish_dir(dest):
    # Keep incomplete directories out of the committed cache layout even on failure.
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".building-") as work:
        payload = Path(work) / "payload"
        payload.mkdir()
        yield payload
        payload.rename(dest)


def save_array(path, name, array):
    np.save(path / f"{name}.npy", array, allow_pickle=False)


def open_array(path, name):
    return np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)


def inventory(root):
    return {p.name: p.stat().st_size for p in sorted(root.glob("*.npy"))}


def check_inventory(root, expected):
    if not expected or inventory(root) != expected:
        raise ValueError(f"missing or truncated index arrays under {root}")


def write_rows(path, rows):
    arrays = [np.asarray([len(row.indices) for row in rows], dtype=np.int64),
              np.concatenate([row.indices for row in rows]),
              np.concatenate([row.values for row in rows])]
    for name, array in zip(("starts", "indices", "forward_values"),
                           (np.r_[0, np.cumsum(arrays[0])], *arrays[1:])):
        save_array(path, name, array)
    return int(arrays[0].max(initial=0))


def read_rows(path, n_latents):
    from ssr.retrieval.sparse_repr import SparseTokenEmbeddings

    starts, indices, values = (open_array(path, key) for key in ("starts", "indices", "forward_values"))

    def row(doc):
        begin, end = starts[doc:doc + 2]
        return SparseTokenEmbeddings(indices[begin:end], values[begin:end], n_latents)
    return row


def save_postings(path, name, postings):
    for attr in ("offsets", *POSTING_COLUMNS):
        save_array(path, f"{name}_{attr}", getattr(postings, attr))


def get_postings(path, name):
    return Postings(*(open_array(path, f"{name}_{attr}") for attr in ("offsets", *POSTING_COLUMNS)))


def to_native(postings, n_docs, block_size=512, coarse=None):
    from ssr.retrieval.compact_postings import CompactPostings
    from ssr.retrieval.inverted_index import BlockInvertedIndex

    def convert(p):
        active = np.flatnonzero(np.diff(p.offsets)).astype(np.int32)
        return CompactPostings(active, np.r_[p.offsets[active], p.offsets[-1]],
                               p.docs, p.tokens, p.values)

    index = BlockInvertedIndex(len(postings.offsets) - 1, block_size, compact=convert(postings),
                               n_docs=n_docs, compact_coarse=None if coarse is None else convert(coarse))
    index.finalize_block_latents()
    return index


def build_shard(dest, rows, ids, n_latents, elapsed):
    from ssr.retrieval.global_index import _filter_topk_per_coo_row

    with publish_dir(dest) as path:
        max_tokens = write_rows(path, rows)
        save_postings(path, "full", compact(rows, n_latents))
        save_postings(path, "coarse8", compact(rows, n_latents, top8_filter=_filter_topk_per_coo_row))
        write_json(path / "shard.json", {"ids": ids, "max_tokens": max_tokens,
                                         "encode_seconds": elapsed, "files": inventory(path)})


def allocate(path, name, size, dtype):
    return np.lib.format.open_memmap(path / f"{name}.npy", mode="w+", dtype=dtype, shape=(size,))


def merge_postings(path, shards, name, n_latents):
    counts = np.zeros(n_latents, dtype=np.int64)
    for shard, _ in shards:
        counts += np.diff(open_array(shard, f"{name}_offsets"))
    offsets = np.r_[0, np.cumsum(counts)]
    save_array(path, f"{name}_offsets", offsets)
    arrays = [allocate(path, f"{name}_{attr}", int(offsets[-1]), dtype)
              for attr, dtype in zip(POSTING_COLUMNS, (np.int32, np.int16, np.float32))]
    cursor = offsets[:-1].copy()
    global_start = 0
    for shard, count in shards:
        source = get_postings(shard, name)
        for latent in np.flatnonzero(np.diff(source.offsets)):
            lo, hi = source.offsets[latent:latent+2]
            start = cursor[latent]
            stop = start + hi - lo
            arrays[0][start:stop] = source.docs[lo:hi] + global_start
            arrays[1][start:stop] = source.tokens[lo:hi]
            arrays[2][start:stop] = source.values[lo:hi]
            cursor[latent] = stop
        global_start += count
    for array in arrays:
        array.flush()


def build_global(dest, shards, n_latents):
    with publish_dir(dest) as path:
        for name in ("full", "coarse8"):
            merge_postings(path, shards, name, n_latents)
        posting = get_postings(path, "full")
        names = iter(("docs", "values", "block_max"))
        p = make_impact_index(
            posting, allocate=lambda size, dtype: allocate(path, "impact_" + next(names), size, dtype))
        for name in ("docs", "values", "block_max"):
            getattr(p, name).flush()
        save_array(path, "impact_offsets", p.offsets)
        save_array(path, "impact_block_offsets", p.block_offsets)
        del posting, p  # close maps before the atomic directory rename on Windows
        write_json(path / "global.json", {"files": inventory(path)})


def get_impacts(path):
    return Impacts(*(open_array(path, f"impact_{attr}")
                     for attr in ("offsets", "docs", "values", "block_offsets", "block_max")), 64)
