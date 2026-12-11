"""Official BEIR input loading and one-pass rank-ordered SSR-tok encoding."""

import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import time
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np

from .latent_idf import TokenCodes

DATASETS = {"nfcorpus": (3633, 323), "scifact": (5183, 300)}
N_LATENTS = 16384
SOURCE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"


@dataclass(frozen=True)
class Split:
    documents: list
    queries: list
    qrels: dict


def data_archive(root, slug):
    root.mkdir(parents=True, exist_ok=True)
    dest = root / f"{slug}.zip"
    if not dest.is_file():
        temporary = dest.with_suffix(".partial")
        urlretrieve(f"{SOURCE}/{slug}.zip", temporary)
        with ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"{slug} BEIR archive did not pass CRC verification")
        temporary.replace(dest)
    return dest


def load_beir(path, slug):
    with ZipFile(path) as archive:
        def json_rows(name):
            with archive.open(f"{slug}/{name}.jsonl") as stream:
                return [json.loads(line) for line in stream if line.strip()]

        corpus = [(str(row["_id"]), " ".join(
            v for v in (row.get("title", "").strip(), row["text"].strip()) if v))
                  for row in json_rows("corpus")]
        queries = {str(row["_id"]): row["text"] for row in json_rows("queries")}
        doc_ids = {docid for docid, _ in corpus}
        if len(doc_ids) != len(corpus):
            raise ValueError("duplicate BEIR corpus IDs")
        qrels = {}
        with archive.open(f"{slug}/qrels/test.tsv") as binary:
            for row in csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8"), delimiter="\t"):
                qid, pid, grade = row["query-id"], row["corpus-id"], int(row["score"])
                if qid not in queries or pid not in doc_ids:
                    raise ValueError(f"unmatched source judgment: {qid}/{pid}")
                judgments = qrels.setdefault(qid, {})
                if pid in judgments or grade < 0:
                    raise ValueError(f"invalid or repeated source judgment: {qid}/{pid}")
                judgments[pid] = grade
    qrels = {qid: grades for qid, grades in qrels.items() if any(grades.values())}
    return Split(sorted(corpus), [(qid, queries[qid]) for qid in sorted(qrels)], qrels)


def select_ranked(preactivations, k):
    """Top-k scalar values, descending; positive boundary ties prefer lowest ID."""
    import torch

    width = preactivations.shape[1]
    keep = min(k + 1, width)
    vals, ids = torch.topk(preactivations, keep, dim=1)
    if keep > k:
        ties = (vals[:, k - 1] == vals[:, k]) & (vals[:, k] > 0)
        if ties.any():
            tied_rows = preactivations[ties]
            picks = torch.argsort(tied_rows, dim=1, descending=True, stable=True)[:, :k]
            ids[ties, :k] = picks
            vals[ties, :k] = tied_rows.gather(1, picks)
    vals = vals[:, :k].clamp_min(0).float().cpu().numpy()
    ids = ids[:, :k].cpu().numpy()
    order = np.lexsort((ids, -vals), axis=1)
    vals = np.take_along_axis(vals, order, axis=1)
    ids = np.take_along_axis(ids, order, axis=1)
    return np.where(vals > 0, ids, -1).astype(np.int16), vals


def normalized_prefix(ids, activations, k, n_latents=N_LATENTS):
    """Match native normalize -> positive sparse cutoff -> renormalize."""
    ids, vals = ids[:, :k], activations[:, :k]
    vals = vals / np.maximum(np.linalg.norm(vals, axis=1, keepdims=True), 1e-12)
    active = vals > 1e-8
    vals = np.where(active, vals, 0)
    vals /= np.maximum(np.linalg.norm(vals, axis=1, keepdims=True), 1e-12)
    sort_ids = np.where(active, ids, n_latents)
    order = np.argsort(sort_ids, axis=1)
    out_ids = np.take_along_axis(sort_ids, order, axis=1)
    return TokenCodes(np.where(out_ids == n_latents, -1, out_ids).astype(np.int32),
                      np.take_along_axis(vals, order, axis=1), n_latents)


def encode_batch(model, texts, *, query, width):
    """Use native tokenize/backbone, skip the decoder, and pack the SAE preactivation."""
    import torch

    if len(model) != 2 or model.default_prompt_name is not None:
        raise ValueError("expected unprompted SSR-tok backbone + SAE")
    sae = model.sae_module
    with torch.inference_mode():
        features = model.tokenize(list(texts), is_query=query)
        features = {key: value.to(model.device) for key, value in features.items()}
        features = model[0](features)
        hidden = features["token_embeddings"]
        input_ids = features["input_ids"]
        kept = features["attention_mask"].bool()
        if not query:
            kept = kept & model.skiplist_mask(input_ids=input_ids, skiplist=model.skiplist)
        eligible = features.get("sae_token_mask", features["attention_mask"]).bool()
        eligible = eligible & input_ids.ne(sae.cls_token_id)
        # Use the same input selection as SAE forward, before PyLate's output mask.
        x, _ = sae.sae.preprocess(hidden[eligible])
        indices, values = select_ranked(sae.sae.encode_pre_act(x), width)
        kept, eligible = kept.cpu().numpy(), eligible.cpu().numpy()
    # Preserve native sequence positions, including any all-zero CLS row.
    cursor = 0
    rows = []
    for keep, active in zip(kept, eligible):
        size = int(active.sum())
        ids = np.full((len(active), width), -1, np.int16)
        vals = np.zeros((len(active), width), np.float32)
        ids[active], vals[active] = indices[cursor:cursor + size], values[cursor:cursor + size]
        rows.append((ids[keep], vals[keep]))
        cursor += size
    return rows


def parity_check(model, examples, *, query, width):
    """Check independent native K32 support and weights, including token ordering."""
    from ssr.retrieval.sparse_repr import batch_dense_to_sparse

    raw = encode_batch(model, examples, query=query, width=width)
    native = model.encode(list(examples), batch_size=len(examples), device=str(model.device),
                          is_query=query, normalize_embeddings=True, convert_to_tensor=True,
                          show_progress_bar=False)
    expected = batch_dense_to_sparse(native, n_latents=N_LATENTS, topk=32)
    maximum = 0.0
    for (ids, vals), ref in zip(raw, expected, strict=True):
        actual = normalized_prefix(ids, vals, 32)
        np.testing.assert_array_equal(actual.indices, ref.indices)
        np.testing.assert_allclose(actual.values, ref.values, rtol=2e-5, atol=2e-6)
        maximum = max(maximum, float(np.max(np.abs(actual.values - ref.values), initial=0)))
    return {"examples": len(examples), "max_abs_delta": maximum, "support_exact": True}


def encode_cached(root, rows, encoder, *, width, chunk_size):
    """Atomically publish rank-ordered blocks. Caller supplies an identity-keyed root."""
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    started = time.perf_counter()
    for start in range(0, len(rows), chunk_size):
        path = root / f"rows-{start:07d}.npz"
        paths.append(path)
        if path.exists():
            continue
        texts = [text for _, text in rows[start:start + chunk_size]]
        output = encoder(texts)
        if len(output) != len(texts):
            raise ValueError("unexpected encoder output count")
        lengths = [len(indices) for indices, _ in output]
        indices = np.concatenate([r[0] for r in output])
        values = np.concatenate([r[1] for r in output])
        if indices.shape != (sum(lengths), width) or values.shape != indices.shape:
            raise ValueError("unexpected encoder output width")
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, indices=indices, values=values, offsets=np.r_[0, np.cumsum(lengths)])
        tmp.replace(path)
        if start % (chunk_size * 4) == 0 or start + chunk_size >= len(rows):
            print(f"{root.name}: encoded {start + len(output)}/{len(rows)} "
                  f"in {time.perf_counter() - started:.1f}s", flush=True)
    return paths


def read_batch(path):
    with np.load(path, allow_pickle=False) as data:
        i, v, offsets = data["indices"], data["values"], data["offsets"]
    return [(i[a:b], v[a:b]) for a, b in zip(offsets, offsets[1:])]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
