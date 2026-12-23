"""Rank and score fusion of two retrievers over the whole corpus (one query)."""
import numpy as np


def ranks(scores):
    """1-based rank of every document."""
    r = np.empty(len(scores), dtype=int)
    r[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return r


def rrf(lex, dense, k=60, depth=1000):
    """Reciprocal rank fusion. A document outside a list's depth, or with no
    lexical match at all, gets nothing from that list."""
    out = np.zeros(len(lex))
    for scores, valid in ((lex, lex > 0), (dense, np.ones(len(dense), bool))):
        r = ranks(scores)
        out += np.where(valid & (r <= depth), 1.0 / (k + r), 0.0)
    return out


def normalise(scores, kind, floor):
    """minmax: observed range; tmm: theoretical minimum, observed maximum; z: standardise."""
    if kind == "z":
        return (scores - scores.mean()) / (scores.std() + 1e-12)
    lo = floor if kind == "tmm" else scores.min()
    return (scores - lo) / (scores.max() - lo + 1e-12)


def convex(lex, dense, alpha, kind="tmm"):
    """alpha weights the dense side. BM25 is bounded below by 0, cosine by -1."""
    return alpha * normalise(dense, kind, -1.0) + (1 - alpha) * normalise(lex, kind, 0.0)
