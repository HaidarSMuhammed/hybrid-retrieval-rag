# Hybrid retrieval and evidence selection for scientific claims

BM25, IVF, HNSW, rank and score fusion, and ranking metrics written from scratch in NumPy/SciPy, evaluated on SciFact with pretrained encoders. Tuned convex fusion reaches test nDCG@10 0.727, against 0.664 for BM25 and 0.645 for dense retrieval; cross-encoder reranking adds nothing measurable on top.

![Three test claims: BM25 and dense top 10 merging into the fused top 10](results/hero.gif)

The animation shows one test claim for each outcome of fusion against the better of its two inputs (higher, equal, lower nDCG@10), taking the middle claim by id in each group. The group sizes are printed in the image.

## Setup

- **Corpus and queries:** BeIR/scifact, 5,183 abstracts, 809 train and 300 test claims.
- **Models (no training or fine-tuning):** `sentence-transformers/all-MiniLM-L6-v2` for dense retrieval, `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking and sentence scoring.
- **Selection:** BM25 parameters, fusion settings, rerank depth and blend weight, and the evidence rank penalty are chosen on train claims. Test claims are used only for reporting.
- **Hardware:** 4-core cloud CPU, 8 torch threads. The full run took 90 minutes.

## Retrieval results (300 test claims)

| Stage | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | p50 latency |
|---|---|---|---|---|---|
| BM25 | 0.664 | 0.631 | 0.784 | 0.903 | 0.12 ms |
| Dense, exact search | 0.645 | 0.605 | 0.783 | 0.925 | 32 ms |
| RRF, k=60 | 0.694 | 0.653 | 0.837 | 0.958 | 33 ms |
| RRF, k=1 (tuned) | 0.703 | 0.662 | 0.841 | 0.955 | 33 ms |
| **Convex fusion** | **0.727** | 0.690 | 0.854 | 0.958 | 32 ms |
| Cross-encoder only, top 50 | 0.695 | 0.661 | 0.829 | 0.958 | 6.7 s |
| Cross-encoder blended, top 50 | 0.729 | 0.693 | 0.857 | 0.958 | 6.7 s |

Paired bootstrap over queries (difference in nDCG@10, 95% interval):

| Comparison | Difference | 95% interval |
|---|---|---|
| dense - BM25 | -0.019 | [-0.056, 0.018] |
| convex - BM25 | +0.063 | [0.042, 0.086] |
| convex - dense | +0.082 | [0.056, 0.108] |
| convex - RRF k=60 | +0.033 | [0.019, 0.048] |
| cross-encoder only - convex | -0.032 | [-0.060, -0.005] |
| blend - convex | +0.002 | [-0.013, 0.017] |

![nDCG@10 and latency per stage](results/stages.png)

**What this shows**

- Fusion is where the quality comes from. The two retrievers are not distinguishable from each other, yet combining them helps clearly, and it costs almost nothing beyond the query encoding.
- The reranker, trained for web search, is worse than the fused ranking when used alone. Blended with it, the gain seen on the 100 tuning claims (0.731 against 0.694 for fusion alone) did not carry over to test.
- **BM25 ablation:** removing the S-stemmer lowers Recall@100 from 0.903 to 0.883 and leaves nDCG@10 unchanged (0.664). Stopword removal has little effect. Tuning k1 and b did not help on test (0.664, against 0.666 with k1=1.2, b=0.75).

## Approximate nearest neighbours

![Recall against cost for IVF, HNSW and exact search](results/ann.png)

| Index | Setting | Recall of exact top 10 | Similarity evaluations | p50 latency |
|---|---|---|---|---|
| Exact | - | 1.000 | 5,183 | 0.24 ms |
| IVF (71 cells) | nprobe 16 | 0.947 | 1,288 | 0.44 ms |
| HNSW (M=16) | ef 16 | 0.950 | 335 | 0.48 ms |
| HNSW (M=16) | ef 64 | 0.992 | 829 | 1.35 ms |

HNSW needs far fewer similarity evaluations than IVF at the same recall, but **at this corpus size neither index is worth using**: one matrix-vector product is faster than HNSW at every setting and faster than IVF at the same high recall. The graph traversal is Python code, so its latency is dominated by interpreter overhead. Recall values are means over 3 construction seeds. Build time was 0.2 s for IVF and 29 s for HNSW.

## Evidence selection under a token budget

For each claim, sentences from the top 10 retrieved abstracts (about 3,500 tokens) are scored and added greedily until the budget is full. The metric is the share of annotated rationale sentences that survive, on the 188 test claims that have them. The top 10 documents contain 0.974 of these sentences, which is the ceiling.

| Selection | 128 tokens | 256 | 512 | 1024 |
|---|---|---|---|---|
| Abstracts in rank order | 0.161 | 0.480 | 0.761 | 0.908 |
| BM25 | 0.431 | 0.567 | 0.654 | 0.789 |
| Dense | 0.443 | 0.599 | 0.692 | 0.789 |
| Cross-encoder | 0.530 | 0.641 | 0.733 | 0.829 |
| **Cross-encoder + rank penalty** | **0.539** | **0.733** | **0.839** | **0.928** |

![Gold evidence kept against context budget](results/evidence.png)

Scoring sentences on their own loses to simply reading the abstracts in rank order from 512 tokens up, because it ignores how much the retriever trusted the source document. Adding a penalty on document rank, `score = ce - lambda * log(rank)` with rank counted from 1, fixes this. Its gain over rank order is +0.378 at 128 tokens, +0.253 at 256 and +0.077 at 512 (all 95% intervals above zero).

Median selection time per claim: 3 ms for BM25, 1.5 s for dense, 2.5 s for the cross-encoder.

## Method

**BM25** as one sparse document-term matrix, so a query is a sum of columns:

    w(t, d) = log(1 + (N - df + 0.5) / (df + 0.5)) * tf (k1 + 1) / (tf + k1 (1 - b + b |d| / avgdl))

**Reciprocal rank fusion:** `sum over retrievers of 1 / (k + rank)`.

**Convex fusion:** `alpha * n(dense) + (1 - alpha) * n(bm25)`, where `n` maps the theoretical minimum (-1 for cosine, 0 for BM25) and the observed maximum of each query to [0, 1]. Train claims selected this normalisation over min-max and z-score, with alpha = 0.8.

**Indexes:** IVF uses spherical k-means cells and probes the closest ones. HNSW builds a layered proximity graph with the neighbour-diversity heuristic.

**Tests** check the metrics against hand-computed cases, BM25 against a naive implementation, ANN recall against brute force, and the fusion and budget logic on small examples.

## How to run

    pip install -r requirements.txt
    pytest -q tests
    python run.py --budget-min 120    # full evaluation, writes results/metrics.json and the charts
    python record.py                  # example rankings and the animation
    python visualise.py               # redraw figures from results/

`run.py` lowers the rerank depth when the predicted time exceeds `--budget-min` (default 28). The reported run used depth 50 of a requested 100.

## Limitations

- One small corpus with mostly one relevant document per claim. The conclusions, especially on ANN indexes, may not hold at larger scale or in other domains.
- Latencies were measured with 8 threads on 4 cores, so absolute times, mainly for the neural stages, are likely pessimistic.
- Rerank depth 100 was not evaluated. The dense encoder truncates long abstracts at 256 tokens.
- Two tuned values sit at the edge of their search grid (RRF k=1, rank penalty 8), so better values may lie beyond it.
- The rerank blend was tuned on only 100 train claims.
- The evidence step measures whether gold sentences are kept, not whether a generator then judges the claim correctly. Token counts cover sentences only, without titles.

## Data licence

SciFact is released under CC BY-NC 4.0 (non-commercial). Retrieval uses the BeIR copy; rationale labels come from the original release. The datasets are not included here, except for the three claims and the paper titles shown in the animation (`results/examples.json`, `results/hero.*`), which stay under the SciFact licence. The MIT licence covers the code.

## References

- Wadden et al. Fact or Fiction: Verifying Scientific Claims. EMNLP 2020.
- Thakur et al. BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. NeurIPS Datasets and Benchmarks 2021.
- Robertson and Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. 2009.
- Cormack, Clarke and Buettcher. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR 2009.
- Bruch, Gai and Ingber. An Analysis of Fusion Functions for Hybrid Retrieval. ACM TOIS 2023.
- Malkov and Yashunin. Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs. IEEE TPAMI.
- Reimers and Gurevych. Sentence-BERT. EMNLP 2019.
- Nogueira and Cho. Passage Re-ranking with BERT. 2019.
