"""Okapi BM25 (Lucene IDF variant) as one precomputed sparse matrix."""
import re
from collections import Counter

import numpy as np
from scipy import sparse

STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the "
    "their then there these they this to was will with".split())


def s_stem(w):
    """Harman's S-stemmer: conflates English plurals only."""
    if len(w) > 3 and w.endswith("ies") and w[-4] not in "ae":
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("es") and w[-3] not in "aeo":
        return w[:-1]
    if len(w) > 2 and w.endswith("s") and w[-2] not in "us":
        return w[:-1]
    return w


def tokenize(text, stop=True, stem=True):
    words = re.findall(r"[a-z0-9]+", text.lower())
    if stop:
        words = [w for w in words if w not in STOPWORDS]
    return [s_stem(w) for w in words] if stem else words


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75, stop=True, stem=True):
        self.tok = lambda t: tokenize(t, stop, stem)
        self.vocab, rows, cols, tfs = {}, [], [], []
        lengths = np.zeros(len(docs))
        for i, doc in enumerate(docs):
            counts = Counter(self.tok(doc))
            lengths[i] = sum(counts.values())
            for term, tf in counts.items():
                rows.append(i)
                cols.append(self.vocab.setdefault(term, len(self.vocab)))
                tfs.append(tf)
        rows, cols, tfs = np.array(rows), np.array(cols), np.array(tfs, dtype=float)
        n = len(docs)
        df = np.bincount(cols, minlength=len(self.vocab))
        idf = np.log1p((n - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        weights = idf[cols] * tfs * (k1 + 1) / (tfs + norm[rows])
        self.matrix = sparse.csc_matrix((weights, (rows, cols)), shape=(n, len(self.vocab)))

    def scores(self, query):
        """Scores of all documents; a repeated query term counts each time."""
        out = np.zeros(self.matrix.shape[0])
        ptr, ind, val = self.matrix.indptr, self.matrix.indices, self.matrix.data
        for term in self.tok(query):
            j = self.vocab.get(term)
            if j is not None:
                out[ind[ptr[j]:ptr[j + 1]]] += val[ptr[j]:ptr[j + 1]]
        return out
