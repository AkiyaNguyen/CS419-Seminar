"""Nonnegative SSR token postings and exact Eq. 4 / additive Eq. 12 search."""

from dataclasses import dataclass
import heapq

import numpy as np
from numba import njit


@dataclass
class Postings:
    offsets: np.ndarray  # one row per latent, including missing latents
    docs: np.ndarray
    tokens: np.ndarray
    values: np.ndarray


def compact(rows, n_latents, *, top8_filter=None):
    """Build one bounded-size shard, with stable (latent, doc, token) ordering."""
    lengths = np.asarray([len(row.indices) for row in rows], dtype=np.int64)
    if lengths.max(initial=0) > 32768:
        raise ValueError("int16 token positions allow at most 32768 tokens per document")
    if len(rows):
        indices = np.concatenate([row.indices for row in rows])
        values = np.concatenate([row.values for row in rows])
    else:
        indices = np.empty((0, 0), dtype=np.int32)
        values = np.empty((0, 0), dtype=np.float32)
    if (not np.isfinite(values).all() or np.any(values < 0)
            or np.any((values > 0) & ((indices < 0) | (indices >= n_latents)))):
        raise ValueError("expected finite nonnegative codes with valid active latent IDs")
    token_rows, slots = np.nonzero(values > 0)
    latents, activations = indices[token_rows, slots], values[token_rows, slots]
    if top8_filter is not None and len(latents):
        # Upstream global builder gets lexicographic COO rows before argpartition.
        order = np.lexsort((latents, token_rows))
        token_rows, latents, activations = top8_filter(
            token_rows[order], latents[order], activations[order], 8)
    order = np.argsort(latents, kind="stable")
    doc_starts = np.r_[0, np.cumsum(lengths)]
    doc = np.searchsorted(doc_starts[1:], token_rows, side="right")
    counts = np.bincount(latents, minlength=n_latents)
    return Postings(np.r_[0, np.cumsum(counts)], doc[order].astype(np.int32),
                    (token_rows - doc_starts[doc])[order].astype(np.int16),
                    activations[order].astype(np.float32, copy=False))


@njit(cache=True)
def _seek(docs, lo, hi, target):
    while lo < hi:
        mid = (lo + hi) // 2
        if docs[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _exact(offsets, docs, tokens, values, qi, qv, max_tokens, candidates, masked, scores):
    acc = np.zeros(max_tokens, dtype=np.float32)
    stamp = np.full(max_tokens, -1, dtype=np.int64)
    touched = np.empty(max_tokens, dtype=np.int32)
    width = qi.shape[1]
    ptr = np.empty(width, dtype=np.int64)
    end = np.empty(width, dtype=np.int64)
    weights = np.empty(width, dtype=np.float32)
    generation = 0
    for qt in range(qi.shape[0]):
        lanes = 0
        for j in range(width):
            latent = qi[qt, j]
            if latent >= 0 and qv[qt, j] > 0 and offsets[latent] < offsets[latent + 1]:
                ptr[lanes], end[lanes] = offsets[latent], offsets[latent + 1]
                weights[lanes] = qv[qt, j]
                lanes += 1
        slot = 0
        while lanes:
            doc = 2147483647
            for lane in range(lanes):
                if ptr[lane] < end[lane]:
                    doc = min(doc, docs[ptr[lane]])
            if doc == 2147483647:
                break
            if masked:
                slot = _seek(candidates, slot, len(candidates), doc)
                if slot == len(candidates):
                    break
                doc = candidates[slot]
            else:
                slot = doc
            size = 0
            best = np.float32(0)
            for lane in range(lanes):
                p = ptr[lane]
                stop = end[lane]
                if p < stop and docs[p] < doc:
                    p = _seek(docs, p + 1, stop, doc)
                while p < stop and docs[p] == doc:
                    token = tokens[p]
                    product = weights[lane] * values[p]
                    if stamp[token] != generation:
                        stamp[token] = generation
                        touched[size] = token
                        size += 1
                        acc[token] = product
                    else:
                        acc[token] += product
                    p += 1
                ptr[lane] = p
            for i in range(size):
                best = max(best, acc[touched[i]])
            scores[slot] += best
            generation += 1
            if masked:
                slot += 1


def top_ids(scores, k, ids=None):
    """Partial selection with deterministic ascending internal ID at the cutoff."""
    ids = np.arange(len(scores), dtype=np.int32) if ids is None else np.asarray(ids)
    k = min(k, len(ids))
    if k <= 0:
        return ids[:0]
    cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
    better = np.flatnonzero(scores > cutoff)
    equal = np.flatnonzero(scores == cutoff)
    equal = equal[np.argsort(ids[equal], kind="stable")[:k - len(better)]]
    selected = np.r_[better, equal]
    return ids[selected[np.lexsort((ids[selected], -scores[selected]))]]


@dataclass
class Impacts:
    offsets: np.ndarray
    docs: np.ndarray
    values: np.ndarray
    block_offsets: np.ndarray
    block_max: np.ndarray
    block_size: int


@njit(cache=True)
def _collapse(docs, values, out_docs, out_values):
    n = 0
    count_only = len(out_docs) == 0
    last = -1
    for i in range(len(docs)):
        if docs[i] != last:
            last = docs[i]
            if not count_only:
                out_docs[n], out_values[n] = last, values[i]
            n += 1
        elif not count_only:
            out_values[n - 1] = max(out_values[n - 1], values[i])
    return n


def make_impact_index(postings, block_size=64, allocate=np.empty):
    """Collapse full postings, optionally allocating the outputs as memmaps."""
    if block_size <= 0:
        raise ValueError("block size must be positive")
    latent_count = len(postings.offsets) - 1
    counts = np.zeros(latent_count, dtype=np.int64)
    none_doc = np.empty(0, dtype=np.int32)
    none_val = np.empty(0, dtype=np.float32)
    for latent in range(latent_count):
        start, stop = postings.offsets[latent:latent + 2]
        counts[latent] = _collapse(postings.docs[start:stop], postings.values[start:stop],
                                   none_doc, none_val)
    offsets = np.r_[0, np.cumsum(counts)]
    block_offsets = np.r_[0, np.cumsum((counts + block_size - 1) // block_size)]
    docs = allocate(int(offsets[-1]), np.int32)
    values = allocate(int(offsets[-1]), np.float32)
    bounds = allocate(int(block_offsets[-1]), np.float32)
    for latent in np.flatnonzero(counts):
        start, stop = postings.offsets[latent:latent + 2]
        first, end = offsets[latent:latent + 2]
        _collapse(postings.docs[start:stop], postings.values[start:stop],
                  docs[first:end], values[first:end])
        b_start, b_end = block_offsets[latent:latent + 2]
        bounds[b_start:b_end] = np.maximum.reduceat(values[first:end], np.arange(0, end - first, block_size))
    return Impacts(offsets, docs, values, block_offsets, bounds, block_size)


@njit(cache=True)
def _block_topk(lids, weights, offsets, docs, values, bo, bm, block_size, k):
    ptr, stop = offsets[lids].copy(), offsets[lids + 1]
    heap = [(0.0, np.int64(0))]
    heap.pop()
    skipped = 0
    evaluated = 0
    infinity_doc = 2147483647
    while True:
        first = infinity_doc
        for i in range(len(lids)):
            if ptr[i] < stop[i]:
                first = min(first, docs[ptr[i]])
        if first == infinity_doc:
            break
        last = infinity_doc
        bound = 0.0
        for i in range(len(lids)):
            if ptr[i] >= stop[i]:
                continue
            latent = lids[i]
            if docs[ptr[i]] > first:
                # This lane must contribute zero until its next posting.
                last = min(last, docs[ptr[i]] - 1)
            else:
                block = (ptr[i] - offsets[latent]) // block_size
                end = min(stop[i], offsets[latent] + (block + 1) * block_size)
                last = min(last, docs[end - 1])
                bound += weights[i] * bm[bo[latent] + block]
        if len(heap) == k and bound < heap[0][0]:
            for i in range(len(lids)):
                if ptr[i] < stop[i] and docs[ptr[i]] <= last:
                    pos = _seek(docs, ptr[i] + 1, stop[i], last + 1)
                    skipped += pos - ptr[i]
                    ptr[i] = pos
            continue
        # Score only complete documents, using all active terms in index order,
        # so the heap threshold is always a completed score.
        doc = first
        while doc <= last:
            score = 0.0
            next_doc = infinity_doc
            for i in range(len(lids)):
                pos = ptr[i]
                if pos < stop[i] and docs[pos] == doc:
                    score += weights[i] * values[pos]
                    evaluated += 1
                    pos += 1
                    ptr[i] = pos
                if pos < stop[i]:
                    next_doc = min(next_doc, docs[pos])
            entry = (score, -np.int64(doc))
            if len(heap) < k:
                heapq.heappush(heap, entry)
            elif entry > heap[0]:
                heapq.heapreplace(heap, entry)
            doc = next_doc
    return heap, skipped, evaluated


class PostingSearch:
    def __init__(self, postings, n_docs, max_tokens, impacts):
        self.postings = postings
        self.n_docs = n_docs
        self.max_tokens = max_tokens
        self.impacts = impacts

    def _query(self, query):
        if query.n_latents != len(self.postings.offsets) - 1:
            raise ValueError("query/index latent spaces differ")
        qi = np.asarray(query.indices, dtype=np.int32)
        qv = np.asarray(query.values, dtype=np.float32)
        if (qi.ndim != 2 or qv.shape != qi.shape or not np.isfinite(qv).all() or np.any(qv < 0)
                or np.any((qv > 0) & ((qi < 0) | (qi >= query.n_latents)))):
            raise ValueError("expected finite nonnegative query codes with valid active latent IDs")
        return qi, qv

    def mu_union(self, query):
        """Documents with μ_{D,u}>0 on any positive query latent.

        Full support over every query token. No top-4 cut and no candidate cap.
        """
        qi, qv = self._query(query)
        active = (qi >= 0) & (qv > 0)
        if not np.any(active):
            return np.empty(0, dtype=np.int32)
        impacts = self.impacts
        mask = np.zeros(self.n_docs, dtype=np.bool_)
        docs, values, offsets = impacts.docs, impacts.values, impacts.offsets
        for latent in np.unique(qi[active]):
            start, stop = offsets[int(latent):int(latent) + 2]
            if start == stop:
                continue
            chosen = docs[start:stop]
            keep = values[start:stop] > 0
            if np.any(keep):
                mask[chosen[keep]] = True
        return np.flatnonzero(mask).astype(np.int32)

    def exact(self, query, candidates=None):
        qi, qv = self._query(query)
        p = self.postings
        masked = candidates is not None
        selected = np.asarray(candidates if masked else [], dtype=np.int64)
        if selected.ndim != 1 or np.any((selected < 0) | (selected >= self.n_docs)):
            raise ValueError("invalid candidate IDs")
        unique, inverse = np.unique(selected.astype(np.int32), return_inverse=True)
        scores = np.zeros(len(unique) if masked else self.n_docs, dtype=np.float32)
        if len(scores) and self.max_tokens and len(qi):
            _exact(p.offsets, p.docs, p.tokens, p.values, qi, qv, self.max_tokens, unique, masked, scores)
        return scores[inverse] if masked else scores

    def coarse(self, query, k, *, stats=None):
        qi, qv = self._query(query)
        weights = {}
        for indices, values in zip(qi, qv):
            slots = np.lexsort((indices, -values))[:4]
            for slot in slots:
                if indices[slot] >= 0 and values[slot] > 0:
                    lid = int(indices[slot])
                    weights[lid] = weights.get(lid, 0.0) + float(values[slot])
        lids = np.asarray(sorted(weights), dtype=np.int32)
        p = self.impacts
        k = min(k, self.n_docs)
        if k <= 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
        heap, skipped, evaluated = _block_topk(
            lids, np.asarray([weights[lid] for lid in lids], dtype=np.float64),
            p.offsets, p.docs, p.values, p.block_offsets, p.block_max, p.block_size, k)
        if stats is not None:
            stats.update(skipped_postings=skipped, evaluated_postings=evaluated)
        ranked = sorted(heap, reverse=True)
        ids = [-doc for _, doc in ranked]
        scores = [score for score, _ in ranked]
        if len(ids) < k:
            present = set(ids)
            for doc in range(self.n_docs):
                if doc not in present:
                    ids.append(doc)
                    scores.append(0.0)
                    if len(ids) == k:
                        break
        return np.asarray(ids, dtype=np.int32), np.asarray(scores, dtype=np.float64)
