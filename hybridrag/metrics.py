"""Ranking metrics with binary relevance, and a paired bootstrap."""
import numpy as np


def ndcg(ranked, relevant, k=10):
    dcg = sum(1 / np.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1 / np.log2(i + 2) for i in range(min(k, len(relevant))))
    return float(dcg / ideal)


def recall(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr(ranked, relevant, k=10):
    return next((1 / (i + 1) for i, d in enumerate(ranked[:k]) if d in relevant), 0.0)


def per_query(rankings, qrels, depths=(1, 5, 10, 20, 50, 100)):
    """rankings and qrels are aligned lists; returns {metric: array over queries}."""
    pairs = list(zip(rankings, qrels))
    out = {"ndcg@10": [ndcg(r, q) for r, q in pairs], "mrr@10": [mrr(r, q) for r, q in pairs]}
    for k in depths:
        out[f"recall@{k}"] = [recall(r, q, k) for r, q in pairs]
    return {m: np.array(v) for m, v in out.items()}


def bootstrap_ci(values, n=10000, level=0.95, seed=0):
    """Percentile interval of the mean, resampling queries."""
    values = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(len(values), size=(n, len(values)))
    means = values[idx].mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return [float(lo), float(hi)]


def paired_difference(a, b, **kw):
    """Mean of a - b per query with its bootstrap interval."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return {"diff": float(d.mean()), "ci95": bootstrap_ci(d, **kw)}
