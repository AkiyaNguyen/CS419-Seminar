"""Audit pinned CPU SSR without modifying the release's timed ranking behavior."""

from collections import Counter
from contextlib import ExitStack
import time
from unittest.mock import patch

import numpy as np


def coarse_row_preflight(full_offsets, coarse_offsets, pool, n_docs):
    """The pinned CPU coarse work builder indexes offsets using the full row map."""
    full = np.flatnonzero(np.diff(full_offsets))
    coarse = np.flatnonzero(np.diff(coarse_offsets))
    full_only = np.setdiff1d(full, coarse, assume_unique=True)
    coarse_only = np.setdiff1d(coarse, full, assume_unique=True)
    bypass = pool <= 0 or pool >= n_docs
    status = ("full_index_fallback" if bypass else
              "two_phase_compatible" if np.array_equal(full, coarse) else
              "blocked_incompatible_coarse_rows")
    return {
        "status": status, "full_active_rows": len(full), "coarse_active_rows": len(coarse),
        "full_only_count": len(full_only), "coarse_only_count": len(coarse_only),
        "full_only_sample": full_only[:16].tolist(), "coarse_only_sample": coarse_only[:16].tolist(),
    }


def _pass(queries, query_ids, warmup, invoke, *, capture):
    from ssr.retrieval import index_accumulate_fast as fast

    sequence = [(True, i) for i in range(warmup)] + [(False, i) for i in range(len(query_ids))]
    remaining = Counter(queries[i].n_tokens for _, i in sequence)
    rows = []
    events = None
    accumulation = fast.accumulate_maxsim_from_plan

    def observe(*args, **kwargs):
        tag = accumulation(*args, **kwargs)
        if tag == "empty":
            totals = kwargs.get("doc_total")
            phase = "refine_pool" if kwargs.get("doc_to_slot") is not None else "unmasked_postings"
            events["empty_scans"][phase] += 1
            if totals is not None and np.any(totals):
                events["stale_scans"][phase] += 1
        return tag

    states = {"_STAMP_STATE": {}, "_POOL_STAMP_STATE": {}, "_WORKER_STATE": {}}
    peak_bytes = 0
    with ExitStack() as stack:
        # Every whole sequence starts with independent scratch. Do not clear it
        # per query or between native sparse-cache chunks: that hides defects.
        stack.enter_context(patch.multiple(fast, _WORK_BUILD_LISTS=None, **states))
        if capture:
            stack.enter_context(patch.object(fast, "accumulate_maxsim_from_plan", observe))
        for is_warmup, i in sequence:
            q = queries[i]
            row = {"query_id": query_ids[i], "warmup": is_warmup}
            events = {"empty_scans": Counter(), "stale_scans": Counter()}
            if not capture and not is_warmup:
                start = time.perf_counter()
            try:
                ranked, candidates = invoke(q, capture)
                if not capture and not is_warmup:
                    row["ms"] = (time.perf_counter() - start) * 1000
                row.update(ranked=[(doc, float(score)) for doc, score in ranked],
                           candidates=candidates, error=None)
            except IndexError as exc:
                row.update(ranked=None, candidates=None,
                           error={"error": type(exc).__name__, "message": str(exc)})
            row.update({name: dict(counts) for name, counts in events.items()})
            rows.append(row)
            peak_bytes = max(peak_bytes, sum(array.nbytes for cache in states.values()
                                             for entry in cache.values() for array in entry
                                             if isinstance(array, np.ndarray)))
            remaining[q.n_tokens] -= 1
            if not remaining[q.n_tokens]:
                # This shape cannot be accessed again in this pass. Evicting it
                # bounds retained CPU scratch without changing any future output.
                for name, state in states.items():
                    shape_slot = 1 if name == "_WORKER_STATE" else 0
                    for key in list(state):
                        if key[shape_slot] == q.n_tokens:
                            del state[key]
    return rows, peak_bytes


def run_native_sequence(queries, query_ids, warmup, invoke):
    """Timed native calls, then equivalent untimed replay for candidates and stale scans."""
    warmup = min(warmup, len(query_ids))
    timed, peak_bytes = _pass(queries, query_ids, warmup, invoke, capture=False)
    replay, _ = _pass(queries, query_ids, warmup, invoke, capture=True)
    errors = []
    mismatches = []
    stale = []
    audited = {}
    warmup_notes = []
    for raw, observed in zip(timed, replay, strict=True):
        qid = raw["query_id"]
        when = "warmup" if raw["warmup"] else "measured"
        match = raw["ranked"] == observed["ranked"] and raw["error"] == observed["error"]
        if not match:
            mismatches.append(qid)
        if raw["error"] is not None or observed["error"] is not None:
            errors.append({"query_id": qid, "phase": when,
                           **(raw["error"] or observed["error"]),
                           "pass": "timed" if raw["error"] is not None else "audit"})
        if not raw["warmup"]:
            if observed["stale_scans"]:
                stale.append(qid)
            audited[qid] = {**raw, "candidates": observed["candidates"] if match else None,
                            "empty_scans": observed["empty_scans"], "stale_scans": observed["stale_scans"],
                            "replay_match": match}
        elif observed["empty_scans"]:
            warmup_notes.append({"query_id": qid, "empty_scans": observed["empty_scans"],
                                 "stale_scans": observed["stale_scans"]})
    status = ("invalid_native_execution" if errors else "invalid_native_replay" if mismatches else
              "invalid_native_stale_scores" if stale else "ok")
    return {"status": status, "rows": audited, "errors": errors, "audit_mismatches": mismatches,
            "stale_query_ids": stale, "warmup_notes": warmup_notes, "peak_native_scratch_bytes": peak_bytes}
