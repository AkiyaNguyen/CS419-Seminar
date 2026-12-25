"""In-memory SSR-tok exact MaxSim demo over prebuilt BEIR bundles."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SSR_ROOT = REPO_ROOT / "external" / "SSR"
if str(SSR_ROOT) not in sys.path:
    sys.path.insert(0, str(SSR_ROOT))

from Experiments.src import latent_idf as scoring  # noqa: E402
from Experiments.src import latent_idf_artifact as disk  # noqa: E402
from Experiments.src import latent_idf_encoding as enc  # noqa: E402

DEFAULT_BUNDLE = REPO_ROOT / "Experiments" / "cache" / "latent-idf" / "bundle-v1"
DEFAULT_DATA = REPO_ROOT / "Experiments" / "cache" / "latent-idf" / "data"
DEFAULT_MODEL_CACHE = REPO_ROOT / "Experiments" / "cache" / "msmarco-models"
SAMPLES_PATH = Path(__file__).with_name("samples.json")
SUPPORT_K = 32


def _load_titles(archive: Path, slug: str) -> dict[str, str]:
    titles: dict[str, str] = {}
    with ZipFile(archive) as zf:
        with zf.open(f"{slug}/corpus.jsonl") as stream:
            for raw in stream:
                if not raw.strip():
                    continue
                row = json.loads(raw)
                titles[str(row["_id"])] = str(row.get("title") or "").strip()
    return titles


def _snippet(title: str, full_text: str, limit: int = 280) -> str:
    body = full_text.strip()
    if title and body.startswith(title):
        body = body[len(title) :].lstrip(" .")
    if len(body) <= limit:
        return body
    cut = body[: limit - 1].rsplit(" ", 1)[0]
    return (cut or body[: limit - 1]) + "…"


@dataclass
class SearchHit:
    doc_id: str
    score: float
    relevance: int
    text: str
    title: str = ""

    def as_dict(self) -> dict[str, Any]:
        title = self.title or (self.text.split(". ", 1)[0] if self.text else self.doc_id)
        return {
            "doc_id": self.doc_id,
            "score": round(self.score, 4),
            "relevance": self.relevance,
            "relevant": self.relevance > 0,
            "title": title,
            "text": _snippet(self.title, self.text),
        }


class DemoRetrieval:
    def __init__(
        self,
        *,
        bundle_root: Path = DEFAULT_BUNDLE,
        data_root: Path = DEFAULT_DATA,
        model_cache: Path = DEFAULT_MODEL_CACHE,
        device: str = "cpu",
    ) -> None:
        self.bundle_root = bundle_root
        self.data_root = data_root
        self.model_cache = model_cache
        self.device = device
        self._splits: dict[str, dict[str, Any]] = {}
        self._corpus: dict[str, dict[str, str]] = {}
        self._titles: dict[str, dict[str, str]] = {}
        self._queries: dict[str, dict[str, str]] = {}
        self._searches: dict[str, Any] = {}
        self._encoder = None
        self.catalog = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))

    def _ensure_dataset(self, slug: str) -> None:
        if slug in self._splits:
            return
        if slug not in enc.DATASETS:
            raise ValueError(f"unknown dataset: {slug}")
        split = disk.open_split(self.bundle_root / slug, k=SUPPORT_K)
        archive = self.data_root / f"{slug}.zip"
        if not archive.is_file():
            raise FileNotFoundError(f"missing BEIR archive: {archive}")
        beir = enc.load_beir(archive, slug)
        self._splits[slug] = split
        self._corpus[slug] = dict(beir.documents)
        self._titles[slug] = _load_titles(archive, slug)
        self._queries[slug] = dict(beir.queries)
        self._searches[slug] = scoring.make_search(
            split["postings"], len(split["doc_ids"]), split["max_tokens"]
        )

    def list_datasets(self) -> list[dict[str, Any]]:
        out = []
        for slug, meta in self.catalog["datasets"].items():
            self._ensure_dataset(slug)
            split = self._splits[slug]
            out.append(
                {
                    "id": slug,
                    "title": meta["title"],
                    "blurb_en": meta["blurb_en"],
                    "blurb_vi": meta["blurb_vi"],
                    "n_docs": split["meta"]["n_docs"],
                    "n_queries": split["meta"]["n_queries"],
                    "samples": meta["samples"],
                    "default": slug == self.catalog.get("default_dataset", "scifact"),
                }
            )
        return out

    def _lazy_encoder(self):
        if self._encoder is not None:
            return self._encoder
        from Experiments.scripts import build_msmarco_ssr as pinned

        pinned._check_upstream(SSR_ROOT)
        settings = pinned.encoder_settings(self.device, batch_size=1)
        self._encoder = pinned.make_encoder(SSR_ROOT, self.model_cache, settings)
        return self._encoder

    def _encode_custom(self, text: str) -> scoring.TokenCodes:
        encode = self._lazy_encoder()
        rows = encode([text], query=True)
        if len(rows) != 1:
            raise ValueError("encoder returned unexpected row count")
        sparse = rows[0]
        return enc.normalized_prefix(sparse.indices, sparse.values, SUPPORT_K)

    def _query_row(self, slug: str, *, qid: str | None, text: str | None) -> tuple[scoring.TokenCodes, str, str]:
        self._ensure_dataset(slug)
        split = self._splits[slug]
        if qid is not None:
            try:
                idx = split["query_ids"].index(qid)
            except ValueError as exc:
                raise ValueError(f"unknown query id {qid!r} for {slug}") from exc
            query = split["query_rows"][idx]
            display = self._queries[slug][qid]
            mode = "cached"
            return query, display, mode
        if not text or not text.strip():
            raise ValueError("query text must be non-empty")
        cleaned = text.strip()
        started = time.perf_counter()
        query = self._encode_custom(cleaned)
        elapsed = time.perf_counter() - started
        return query, cleaned, f"encoded_cpu_{elapsed:.2f}s"

    def search(
        self,
        slug: str,
        *,
        qid: str | None = None,
        text: str | None = None,
        top_k: int = 10,
    ) -> dict[str, Any]:
        if top_k < 1 or top_k > 50:
            raise ValueError("top_k must be between 1 and 50")
        started = time.perf_counter()
        query, display, query_mode = self._query_row(slug, qid=qid, text=text)
        self._ensure_dataset(slug)
        split = self._splits[slug]
        doc_ids = split["doc_ids"]
        qrels = split["qrels"]
        rel_map = qrels.get(qid, {}) if qid else {}
        search = self._searches[slug]
        score_started = time.perf_counter()
        scores = search.exact(query)
        score_ms = (time.perf_counter() - score_started) * 1000
        ranked_idx = scoring.rank(scores, np.arange(len(doc_ids)), top_k)
        corpus = self._corpus[slug]
        titles = self._titles[slug]
        hits = [
            SearchHit(
                doc_id=doc_ids[di],
                score=float(scores[di]),
                relevance=int(rel_map.get(doc_ids[di], 0)) if qid else 0,
                text=corpus.get(doc_ids[di], ""),
                title=titles.get(doc_ids[di], ""),
            )
            for di in ranked_idx
        ]
        total_ms = (time.perf_counter() - started) * 1000
        n_rel_top = sum(1 for h in hits if h.relevance > 0)
        payload = {
            "dataset": slug,
            "query": display,
            "query_mode": query_mode,
            "top_k": top_k,
            "latency_ms": {"total": round(total_ms, 1), "maxsim": round(score_ms, 1)},
            "checkpoint": "Y-Research-Group/SSR/SSR-tok",
            "scorer": "exact sparse token MaxSim (K=32)",
            "hits": [h.as_dict() for h in hits],
        }
        if qid:
            payload["qid"] = qid
            payload["n_relevant_in_top"] = n_rel_top
        return payload