---
title: "An experiment report on sparse token retrieval"
fontsize: 11pt
geometry: margin=1in
numbersections: true
header-includes:
  - |
    \makeatletter
    \AtBeginDocument{\renewcommand{\@seccntformat}[1]{}}
    \makeatother
---

# Shared encoder

The three experiments use the released SSR-tok checkpoint `Y-Research-Group/SSR/SSR-tok`. The dictionary has 16,384 latents. Each non-CLS token is a top-$K$ sparse code, and token embeddings are L2-normalized. Queries are truncated at 192 tokens and documents at 512, with no query expansion. Encoding used one NVIDIA T4. Exact late interaction is token MaxSim: sum, over query tokens, of the maximum over document tokens of the sparse dot product. Query latencies in the first and third experiments were measured on CPU.

# 1. Query-only latent IDF

**Question.** SSR keeps late interaction and replaces each token vector with a sparse code. In the paper, quality flattens or falls as $K$ grows from 32 to 128, and frequent latents are a plausible cause. We test whether a query-only latent IDF improves exact MaxSim. The weight is

$$
w(u) = 1 + \ln\frac{N+1}{df_K(u)+1}.
$$

It multiplies the query after per-token L2 normalization. The weighted query is not renormalized.

**What we ran.** NFCorpus and SciFact were each encoded once at $K=128$ on the full BEIR test split. The runs at $K=32$ and $K=64$ are nested prefixes of that encoding, not separately trained models. $df_K(u)$ is the number of documents with a positive activation of latent $u$ at that width. There is no term-frequency factor. Document codes are unchanged, and both arms read the same token codes. The reported delta is IDF minus the unweighted base on the same queries. Each 95% interval is a query bootstrap with 10,000 resamples and seed 42.

**Setting.** NFCorpus has 3,633 documents and 323 queries. SciFact has 5,183 documents and 300 queries. Search is exact MaxSim over the whole collection. Warm latency is the CPU time of that search. Encoding used the single T4 above.

**Result.** Graded nDCG@10 uses linear gain. The IDF point estimate is slightly higher in every cell.

| Dataset | $K$ | nDCG@10 base | nDCG@10 IDF | **nDCG@10 gain** | Warm ms, base | Warm ms, IDF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| NFCorpus | 32 | 0.4403 | 0.4481 | **+0.0077** | 36.4 | 36.3 |
| NFCorpus | 64 | 0.4238 | 0.4289 | **+0.0052** | 96.4 | 95.9 |
| NFCorpus | 128 | 0.4111 | 0.4132 | **+0.0021** | 185.2 | 186.8 |
| SciFact | 32 | 0.8783 | 0.8851 | **+0.0068** | 236.4 | 237.8 |
| SciFact | 64 | 0.8487 | 0.8561 | **+0.0074** | 594.6 | 600.9 |
| SciFact | 128 | 0.8275 | 0.8327 | **+0.0053** | 1171.4 | 1186.7 |

Every IDF-minus-base 95% interval for nDCG@10 and for recall@100 includes 0. Warm latency is essentially unchanged: the mean IDF/base ratio runs from about 0.995 to 1.013. Wider codes score lower. Against $K=32$, mean warm latency is about 2.5$\times$ at $K=64$ on SciFact and about 2.6$\times$ on NFCorpus, and about 5$\times$ at $K=128$ on both collections.

**Conclusion.** The nDCG@10 point estimate is slightly higher, and the interval includes zero. Larger $K$ is slower and weaker.

# 2. Where the vector is read

**Question.** Retrieval might read the transformer's token vector, the sparse code, or the dictionary reconstruction. The paper scores the sparse code that sits between the encoder and the decoder. The check is whether that code retrieves better than the centered pre-SAE vector and the decoded reconstruction.

**What we ran.** All three representations were scored with exact MaxSim and no candidate filter, at $K=32$, on the NFCorpus test set only. Pre-SAE is the centered vector that enters the SAE after the late-interaction token encoder, then L2-normalized. It is not raw text before the transformer. Decoded is the checkpoint dictionary applied to the same sparse codes, then L2-normalized. An independent second run repeated the comparison. The two runs agree on every metric below. They are replicates. No confidence intervals were computed.

**Setting.** The collection is the NFCorpus test set, 3,633 documents and 323 queries. $K=32$. Every document is scored.

**Result.** The same order appears on every metric: sparse, then decoded, then pre-SAE.

| Representation | Graded nDCG@10 | Binary nDCG@10 | MRR@10 | Recall@10 | Recall@100 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Sparse code | 0.4395 | 0.4286 | 0.7196 | 0.2371 | 0.3696 |
| Decoded | 0.3582 | 0.3491 | 0.6133 | 0.1854 | 0.3190 |
| Pre-SAE | 0.2341 | 0.2326 | 0.4088 | 0.1263 | 0.2523 |

Mean top-10 overlap is 0.517 between the sparse code and the decoding, 0.283 between the sparse code and the pre-SAE vector, and 0.2257 between the decoding and the pre-SAE vector.

**Conclusion.** On this collection the sparse code is the stronger representation. The scope is one dataset, and the figures are point estimates.

# 3. Exhaustive MaxSim and SSR++

**Question.** SSR++ is the paper's way of skipping passages. Its coarse score sums $q_i(u)\,\mu_{D,u}$ over the top four latents of each query token, drops posting blocks by an upper bound, and then runs exact MaxSim on the passages that remain. $\mu_{D,u}$ is the maximum activation of latent $u$ over tokens in the document. The paper's SSR, before that cut, opens every positive latent, unions the documents with $\mu_{D,u}>0$, and only then computes token MaxSim. We ask whether that union changes the ranking relative to one-pass exhaustive MaxSim, and whether SSR++'s tighter cut keeps nDCG while lowering latency.

**What we ran.** One index holds 500,000 passages from the MS MARCO passage collection: every judged passage for 100 development queries, plus reservoir-sampled distractors, with seed 42. The official collection has 8,841,823 passages, so those nDCG values are comparable only inside this slice. Exhaustive MaxSim, SSR, and SSR++ all use this index and these 100 queries. SSR opens every positive latent, unions the documents with $\mu_{D,u}>0$, and then runs exact MaxSim. SSR++ keeps the top four latents per query token, drops posting blocks by an upper bound, and runs exact MaxSim on a pool of 2,000 candidates, with blocks of 64. Each latency is the mean over the 100 queries.

**Setting.** Codes use $K=32$ under the shared encoder. Search used PyTorch 2.11.0+cpu and four threads. The slice was encoded on one T4; the latencies are CPU times.

**Result.** The SSR union does not prune the slice: its median size is 500,000 documents, its mean size is 499,999, and its smallest size is 499,959. Top-10 ids and scores match exhaustive MaxSim, and the maximum absolute score gap is 0. Graded nDCG@10 is 0.553 mean and 0.631 median for both. Mean latency is 2156 ms for exhaustive MaxSim and 2476 ms for SSR, of which 104 ms builds the union and 2372 ms is the MaxSim on it. SSR++ has the same median and a mean of 0.537, a gap of 0.015 on the unrounded means, at 669 ms.

| Method | nDCG@10 mean | nDCG@10 median | Mean latency (ms) |
| :--- | ---: | ---: | ---: |
| Exhaustive MaxSim | 0.553 | 0.631 | 2156 |
| SSR | 0.553 | 0.631 | 2476 |
| SSR++ | 0.537 | 0.631 | 669 |

**Conclusion.** On this slice SSR reproduces exhaustive top-10 and drops almost no documents, so its mean latency is 1.15 times exhaustive MaxSim. SSR++ keeps the median nDCG@10 at 0.631, lowers the mean by 0.015, and lowers mean latency from 2156 ms to 669 ms.

# Limitations

The latent-IDF intervals include 0. The representation results are NFCorpus point estimates. Section 3 is one 500,000-passage slice scored on CPU. SSR++ is not an exact top-$k$ algorithm, because the top-4 coarse score can drop a document that exact MaxSim would have ranked at the top.
