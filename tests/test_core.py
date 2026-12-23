import math
from collections import Counter

import numpy as np

from hybridrag import metrics
from hybridrag.ann import HNSW, IVF, top_k
from hybridrag.bm25 import BM25, tokenize
from hybridrag.evidence import select, survival
from hybridrag.fusion import convex, ranks, rrf


def test_metrics_by_hand():
    ranked, rel = [5, 2, 9, 1], {2, 1}
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    assert math.isclose(metrics.ndcg(ranked, rel), dcg / (1 + 1 / math.log2(3)))
    assert metrics.ndcg([2, 1], rel) == 1.0
    assert metrics.ndcg(ranked, rel, k=1) == 0.0
    assert metrics.recall(ranked, rel, 2) == 0.5
    assert metrics.mrr(ranked, rel) == 0.5
    assert metrics.mrr(ranked, {7}) == 0.0


def test_bootstrap():
    assert metrics.bootstrap_ci([0.3] * 20, n=200) == [0.3, 0.3] or np.allclose(
        metrics.bootstrap_ci([0.3] * 20, n=200), 0.3)
    x = np.random.default_rng(0).normal(1.0, 1.0, 400)
    lo, hi = metrics.bootstrap_ci(x, n=4000)
    half = 1.96 * x.std() / math.sqrt(len(x))
    assert math.isclose((hi - lo) / 2, half, rel_tol=0.1) and lo < x.mean() < hi
    d = metrics.paired_difference(x + 0.2, x, n=200)
    assert np.allclose([d["diff"], *d["ci95"]], 0.2)


def test_bm25_matches_naive_reference():
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(30)]
    docs = [" ".join(rng.choice(words, rng.integers(3, 40))) for _ in range(60)]
    query = "w1 w2 w2 w7 unseen"
    k1, b = 1.4, 0.6
    toks = [tokenize(d) for d in docs]
    avg = sum(map(len, toks)) / len(toks)
    naive = []
    for t in toks:
        tf, score = Counter(t), 0.0
        for q in tokenize(query):
            df = sum(q in u for u in toks)
            if tf[q]:
                idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
                score += idf * tf[q] * (k1 + 1) / (tf[q] + k1 * (1 - b + b * len(t) / avg))
        naive.append(score)
    np.testing.assert_allclose(BM25(docs, k1, b).scores(query), naive, rtol=1e-12)


def test_tokenizer():
    assert tokenize("The cells and the studies of a virus") == ["cell", "study", "virus"]
    assert tokenize("The cells", stop=False, stem=False) == ["the", "cells"]


def clustered(n=1500, d=24, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(20, d))
    x = centres[rng.integers(20, size=n)] + 0.7 * rng.normal(size=(n, d))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def recall_at_10(search, x, queries):
    hits, evals = 0, 0
    for q in queries:
        ids, n = search(q)
        hits += len(set(ids.tolist()) & set(top_k(x @ q, 10).tolist()))
        evals += n
    return hits / (10 * len(queries)), evals / len(queries)


def test_ann_against_brute_force():
    x = clustered()
    x, queries = x[:1400], x[1400:]
    hnsw, ivf = HNSW(x, m=12, ef_construction=80), IVF(x, 30)
    assert sorted(np.concatenate(ivf.cells).tolist()) == list(range(len(x)))
    assert recall_at_10(lambda q: ivf.search(q, 10, 30), x, queries)[0] == 1.0
    r, n = recall_at_10(lambda q: hnsw.search(q, 10, 80), x, queries)
    assert r > 0.95 and n < 0.6 * len(x)
    low = recall_at_10(lambda q: ivf.search(q, 10, 1), x, queries)[0]
    assert low <= recall_at_10(lambda q: ivf.search(q, 10, 8), x, queries)[0]
    degrees = [len(v) for v in hnsw.graph[0].values()]
    assert max(degrees) <= 2 * hnsw.m and len(degrees) == len(x)


def test_fusion():
    lex, dense = np.array([3.0, 0.0, 1.0]), np.array([0.1, 0.9, 0.5])
    assert ranks(lex).tolist() == [1, 3, 2]
    np.testing.assert_allclose(rrf(lex, dense, k=1), [1 / 2 + 1 / 4, 1 / 2, 1 / 3 + 1 / 3])
    for kind in ("minmax", "tmm", "z"):
        assert ranks(convex(lex, dense, 0.0, kind)).tolist() == ranks(lex).tolist()
        assert ranks(convex(lex, dense, 1.0, kind)).tolist() == ranks(dense).tolist()
    np.testing.assert_allclose(convex(lex, dense, 0.0, "tmm"), [1, 0, 1 / 3])


def test_evidence_budget():
    scores, costs = [0.9, 0.8, 0.1], [6, 5, 4]
    assert select(scores, costs, 10) == {0, 2}
    assert select(scores, costs, 100) == {0, 1, 2}
    assert select(scores, costs, 3) == set()
    share, full = survival({(0, 1), (0, 2)}, [{(0, 1), (0, 3)}, {(0, 2)}])
    assert math.isclose(share, 2 / 3) and full == 1.0
