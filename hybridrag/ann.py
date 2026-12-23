"""Approximate maximum-cosine search over unit vectors: IVF and HNSW in NumPy.

Both indexes return (ids, n_similarity_evaluations) so that cost can be compared
independently of interpreter overhead.
"""
import heapq

import numpy as np


def top_k(scores, k):
    """Indices of the k largest scores, best first."""
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")]


class IVF:
    """Inverted file over spherical k-means cells."""

    def __init__(self, x, n_cells, iters=20, seed=0):
        rng = np.random.default_rng(seed)
        self.x = x
        c = x[rng.choice(len(x), n_cells, replace=False)].copy()
        for _ in range(iters):
            assign = np.argmax(x @ c.T, axis=1)
            for j in range(n_cells):
                members = x[assign == j]
                total = members.sum(0) if len(members) else x[rng.integers(len(x))]
                c[j] = total / np.linalg.norm(total)
        assign = np.argmax(x @ c.T, axis=1)
        self.centroids = c
        self.cells = [np.flatnonzero(assign == j) for j in range(n_cells)]

    def search(self, q, k, nprobe):
        probe = top_k(self.centroids @ q, nprobe)
        ids = np.concatenate([self.cells[j] for j in probe])
        if len(ids) == 0:
            return ids, len(self.centroids)
        return ids[top_k(self.x[ids] @ q, k)], len(self.centroids) + len(ids)


class HNSW:
    """Hierarchical navigable small world graph (Malkov and Yashunin)."""

    def __init__(self, x, m=16, ef_construction=100, seed=0):
        self.x, self.m = x, m
        rng = np.random.default_rng(seed)
        levels = (-np.log(1 - rng.random(len(x))) / np.log(m)).astype(int)
        self.graph = []  # graph[level][node] -> neighbour list
        self.entry = 0
        for i, level in enumerate(levels):
            self._insert(i, int(level), ef_construction)

    def _search_layer(self, q, entries, ef, level):
        sims = self.x[entries] @ q
        visited, n_eval = set(entries), len(entries)
        frontier = [(-s, e) for s, e in zip(sims.tolist(), entries)]  # best first
        best = [(s, e) for s, e in zip(sims.tolist(), entries)]       # worst first
        heapq.heapify(frontier)
        heapq.heapify(best)
        while len(best) > ef:
            heapq.heappop(best)
        while frontier:
            neg, node = heapq.heappop(frontier)
            if -neg < best[0][0] and len(best) >= ef:
                break
            new = [j for j in self.graph[level][node] if j not in visited]
            if not new:
                continue
            visited.update(new)
            n_eval += len(new)
            for s, j in zip((self.x[new] @ q).tolist(), new):
                if len(best) < ef or s > best[0][0]:
                    heapq.heappush(frontier, (-s, j))
                    heapq.heappush(best, (s, j))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted(best, reverse=True), n_eval

    def _select(self, candidates, m):
        """Keep a candidate only if it is closer to the base than to any kept neighbour,
        which preserves long edges between clusters. Pruned ones fill spare slots."""
        kept, pruned = [], []
        for sim, j in candidates:
            if len(kept) == m:
                break
            if not kept or (self.x[kept] @ self.x[j]).max() < sim:
                kept.append(j)
            else:
                pruned.append(j)
        return kept + pruned[:m - len(kept)]

    def _insert(self, i, level, ef):
        q, top = self.x[i], len(self.graph) - 1
        while len(self.graph) <= level:
            self.graph.append({})
        for l in range(top + 1, level + 1):
            self.graph[l][i] = []
        if top >= 0:
            entries = [self.entry]
            for l in range(top, level, -1):
                entries = [self._search_layer(q, entries, 1, l)[0][0][1]]
            for l in range(min(level, top), -1, -1):
                found, _ = self._search_layer(q, entries, ef, l)
                cap = 2 * self.m if l == 0 else self.m
                links = self._select(found, self.m)
                self.graph[l][i] = links
                for j in links:
                    nb = self.graph[l][j]
                    nb.append(i)
                    if len(nb) > cap:
                        sims = self.x[nb] @ self.x[j]
                        order = np.argsort(-sims, kind="stable")
                        self.graph[l][j] = self._select(
                            [(float(sims[o]), nb[o]) for o in order], cap)
                entries = [e for _, e in found]
        if level > top:
            self.entry = i

    def search(self, q, k, ef):
        entries, total = [self.entry], 0
        for l in range(len(self.graph) - 1, 0, -1):
            found, n = self._search_layer(q, entries, 1, l)
            entries, total = [found[0][1]], total + n
        found, n = self._search_layer(q, entries, max(ef, k), 0)
        return np.array([j for _, j in found[:k]]), total + n
