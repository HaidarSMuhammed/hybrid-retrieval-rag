"""Build the retrieval and evidence pipeline on SciFact and evaluate every stage.

All choices (BM25 parameters, fusion, rerank depth and blend, evidence prior) are
made on train queries. Test queries are only used for reporting.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from hybridrag import data, evidence, metrics
from hybridrag.ann import HNSW, IVF, top_k
from hybridrag.bm25 import BM25
from hybridrag.fusion import convex, rrf
from visualise import charts

DENSE = "sentence-transformers/all-MiniLM-L6-v2"
CROSS = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OUT = Path("results")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save(res):
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))


def timed(fn, items):
    """Apply fn to each item one at a time; return outputs and latency summary."""
    out, ms = [], []
    for item in items:
        t = time.perf_counter()
        out.append(fn(item))
        ms.append((time.perf_counter() - t) * 1000)
    return out, {"p50_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95))}


def mean_ndcg(score_rows, rel):
    return float(np.mean([metrics.ndcg(top_k(s, 10).tolist(), r) for s, r in zip(score_rows, rel)]))


def summarise(rankings, rel):
    pq = metrics.per_query(rankings, rel)
    row = {m: float(v.mean()) for m, v in pq.items()}
    row["ci95"] = {m: metrics.bootstrap_ci(pq[m]) for m in ("ndcg@10", "mrr@10", "recall@100")}
    return row, pq


def embed(model, texts, name):
    path = data.DATA / f"{name}.npy"
    if path.exists():
        x = np.load(path)
        if len(x) == len(texts):
            return x, None
    t = time.time()
    x = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(path, x)
    return x, time.time() - t


def lexical_stage(docs, tr, te, res):
    default = BM25(docs)
    grid = {(k1, b): mean_ndcg([BM25.scores(m, q) for q in tr["text"]], tr["rel"])
            for k1 in (0.9, 1.2, 1.6, 2.0) for b in (0.4, 0.6, 0.75, 0.9)
            for m in [BM25(docs, k1, b)]}
    k1, b = max(grid, key=grid.get)
    res["selection"]["bm25"] = {"k1": k1, "b": b, "train_ndcg@10": grid[k1, b],
                                "default_train_ndcg@10": grid[1.2, 0.75]}
    ablation = {}
    for name, kw in (("full", {}), ("no-stemming", {"stem": False}),
                     ("no-stopword-removal", {"stop": False}),
                     ("neither", {"stem": False, "stop": False})):
        m = BM25(docs, k1, b, **kw)
        ablation[name] = summarise([top_k(m.scores(q), 100).tolist() for q in te["text"]], te["rel"])[0]
    ablation["default-k1-b"] = summarise(
        [top_k(default.scores(q), 100).tolist() for q in te["text"]], te["rel"])[0]
    res["ablation_bm25"] = ablation
    return BM25(docs, k1, b)


def ann_stage(x, q, rel, seeds, res):
    """Recall of the exact top 10, cost and end-effect on nDCG for both indexes."""
    exact = [set(top_k(x @ v, 10).tolist()) for v in q]
    _, lat = timed(lambda v: top_k(x @ v, 10), q)
    out = {"exact": {"evals": len(x), **lat,
                     "ndcg@10": mean_ndcg([x @ v for v in q], rel)}, "ivf": [], "hnsw": []}

    def sweep(indexes, param, values):
        rows = []
        for value in values:
            rec, evals, nd, p50 = [], [], [], []
            for index in indexes:
                found, lat = timed(lambda v: index.search(v, 10, value), q)
                rec.append(np.mean([len(set(ids.tolist()) & e) / 10
                                    for (ids, _), e in zip(found, exact)]))
                evals.append(np.mean([n for _, n in found]))
                nd.append(np.mean([metrics.ndcg(ids.tolist(), r) for (ids, _), r in zip(found, rel)]))
                p50.append(lat["p50_ms"])
            rows.append({param: value, "recall@10": float(np.mean(rec)),
                         "recall@10_std": float(np.std(rec)), "evals": float(np.mean(evals)),
                         "ndcg@10": float(np.mean(nd)), "p50_ms": float(np.mean(p50))})
            log(f"  {param}={value:4d} recall@10 {rows[-1]['recall@10']:.3f} "
                f"evals {rows[-1]['evals']:.0f} p50 {rows[-1]['p50_ms']:.2f} ms")
        return rows

    for name, build in (("ivf", lambda s: IVF(x, max(2, int(len(x) ** 0.5)), seed=s)),
                        ("hnsw", lambda s: HNSW(x, m=16, ef_construction=100, seed=s))):
        t = time.time()
        indexes = [build(s) for s in range(seeds)]
        out[f"{name}_build_seconds"] = (time.time() - t) / seeds
        log(f"{name}: built {seeds} indexes, {out[f'{name}_build_seconds']:.1f}s each")
        if name == "ivf":
            out["ivf_cells"] = len(indexes[0].centroids)
            out["ivf"] = sweep(indexes, "nprobe", [n for n in (1, 2, 4, 8, 16, 32) if n <= out["ivf_cells"]])
        else:
            out["hnsw"] = sweep(indexes, "ef", [10, 16, 32, 64, 128, 256])
    res["ann"] = out


def choose_fusion(lex, dense, tr, res):
    grid = {}
    for kind in ("minmax", "tmm", "z"):
        for alpha in np.round(np.linspace(0, 1, 41), 3):
            grid[kind, float(alpha)] = mean_ndcg(
                [convex(l, d, alpha, kind) for l, d in zip(lex, dense)], tr["rel"])
    kind, alpha = max(grid, key=grid.get)
    ks = {k: mean_ndcg([rrf(l, d, k) for l, d in zip(lex, dense)], tr["rel"])
          for k in (1, 5, 10, 20, 60, 100)}
    res["selection"]["convex"] = {
        "normalisation": kind, "alpha": alpha, "train_ndcg@10": grid[kind, alpha],
        "curve": {n: [[a, v] for (k, a), v in grid.items() if k == n] for n in ("minmax", "tmm", "z")}}
    res["selection"]["rrf"] = {"k": max(ks, key=ks.get), "train_ndcg@10_by_k": ks}
    return kind, alpha, max(ks, key=ks.get)


def zscore(v):
    return (v - v.mean()) / (v.std() + 1e-12)


def rerank_scores(cross, docs, texts, candidates):
    start, done = time.time(), []

    def one(pair):
        query, cand = pair
        scores = cross.predict([(query, docs[i]) for i in cand], batch_size=32,
                               show_progress_bar=False)
        done.append(len(cand))
        if len(done) % 50 == 0:
            log(f"  reranked {len(done)}/{len(texts)} queries, "
                f"{sum(done) / (time.time() - start):.0f} pairs/s")
        return scores

    out = timed(one, list(zip(texts, candidates)))
    log(f"  {sum(done)} pairs in {time.time() - start:.0f}s")
    return out


def blend(fused, ce, cand, depth, beta):
    """Reorder the first `depth` candidates; the tail keeps its fusion order."""
    head = cand[:depth]
    score = beta * zscore(ce[:depth]) + (1 - beta) * zscore(fused[head])
    return [head[i] for i in np.argsort(-score, kind="stable")] + cand[depth:]


def affordable_depth(cross, docs, query, a, n_train, n_test, elapsed):
    """Largest rerank depth whose predicted cost fits the wall-clock budget."""
    cross.predict([(query, docs[0])] * 8, show_progress_bar=False)  # warm-up
    t = time.time()
    cross.predict([(query, d) for d in docs[:64]], batch_size=32, show_progress_bar=False)
    rate = min(64, len(docs)) / (time.time() - t)
    remaining = a.budget_min * 60 - elapsed - 240  # reserve for the evidence stage
    for depth in sorted({a.depth, min(a.depth, 50), min(a.depth, 20)}, reverse=True):
        depths = [d for d in (10, 20, 50, 100) if d <= depth]
        pairs = (min(a.blend_queries, n_train) + n_test + min(a.evidence_train, n_train)) * depth
        pairs += min(30, n_test) * sum(depths)
        if pairs / rate <= remaining:
            break
    log(f"cross-encoder {rate:.0f} pairs/s, rerank depth {depth} (requested {a.depth})")
    return depth, rate


def evidence_stage(cross, dense_model, rankings, te, tr, sentences, gold, a, res):
    tokenizer = dense_model.tokenizer

    def prepare(split, ranked, limit=None):
        rows = []
        for qid, query, order in zip(split["ids"], split["text"], ranked):
            if qid not in gold or (limit and len(rows) == limit):
                continue
            pool = [(d, s) for d in order[:a.evidence_docs] for s in range(len(sentences[d]))]
            rank = {d: r for r, d in enumerate(order[:a.evidence_docs])}
            text = [sentences[d][s] for d, s in pool]
            cost = [len(ids) for ids in tokenizer(text, add_special_tokens=False)["input_ids"]]
            rows.append({"query": query, "pool": pool, "text": text, "cost": cost,
                         "rank": np.array([rank[d] for d, _ in pool]), "gold": gold[qid]})
        return rows

    def add_cross(rows):
        out, lat = timed(lambda r: cross.predict([(r["query"], s) for s in r["text"]],
                                                 batch_size=64, show_progress_bar=False), rows)
        for r, s in zip(rows, out):
            r["cross"] = s
        return lat

    train_rows, test_rows = prepare(tr, rankings["train"], a.evidence_train), prepare(te, rankings["test"])
    add_cross(train_rows)
    latency = {"cross-encoder": add_cross(test_rows)}
    log(f"evidence: {len(test_rows)} test and {len(train_rows)} train claims with rationales")

    def with_prior(r, lam):
        return r["cross"] - lam * np.log1p(r["rank"])

    def evaluate(rows, scores, budget):
        vals = [evidence.survival({r["pool"][i] for i in evidence.select(s, r["cost"], budget)},
                                  r["gold"]) for r, s in zip(rows, scores)]
        return np.array(vals).T  # (share of gold sentences, full rationale) per claim

    grid = {lam: float(np.mean([evaluate(train_rows, [with_prior(r, lam) for r in train_rows], b)[0].mean()
                                for b in (128, 256, 512)]))
            for lam in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)}
    lam = max(grid, key=grid.get)
    res["selection"]["evidence_doc_rank_penalty"] = {"lambda": lam, "train_recall_by_lambda": grid}

    def dense_scores(r):
        v = dense_model.encode([r["query"]] + r["text"], normalize_embeddings=True,
                               show_progress_bar=False)
        return v[1:] @ v[0]

    def bm25_scores(r):
        return BM25(r["text"]).scores(r["query"])  # IDF over the retrieved pool only

    scores = {"lead": [-np.arange(len(r["pool"])) for r in test_rows]}
    scores["bm25"], latency["bm25"] = timed(bm25_scores, test_rows)
    scores["dense"], latency["dense"] = timed(dense_scores, test_rows)
    scores["cross-encoder"] = [r["cross"] for r in test_rows]
    scores["cross-encoder+rank"] = [with_prior(r, lam) for r in test_rows]

    table, per = {}, {}
    for name, sc in scores.items():
        table[name] = []
        for budget in (64, 128, 256, 512, 1024, 2048):
            share, full = per[name, budget] = evaluate(test_rows, sc, budget)
            table[name].append({"budget": budget, "sentence_recall": float(share.mean()),
                                "ci95": metrics.bootstrap_ci(share),
                                "full_rationale": float(full.mean())})
    ceiling = [evidence.survival(set(r["pool"]), r["gold"]) for r in test_rows]
    res["evidence"] = {
        "claims": len(test_rows), "docs_in_pool": a.evidence_docs,
        "ceiling_sentence_recall": float(np.mean([c[0] for c in ceiling])),
        "ceiling_full_rationale": float(np.mean([c[1] for c in ceiling])),
        "mean_pool_tokens": float(np.mean([sum(r["cost"]) for r in test_rows])),
        "strategies": table, "latency_per_claim": latency,
        "cross+rank_minus_lead": {b: metrics.paired_difference(per["cross-encoder+rank", b][0],
                                                              per["lead", b][0])
                                  for b in (128, 256, 512)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=100, help="candidates scored by the cross-encoder")
    ap.add_argument("--budget-min", type=float, default=28,
                    help="rerank depth is reduced if the run would exceed this")
    ap.add_argument("--blend-queries", type=int, default=100, help="train queries for rerank tuning")
    ap.add_argument("--evidence-docs", type=int, default=10)
    ap.add_argument("--evidence-train", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3, help="index construction seeds")
    ap.add_argument("--max-docs", type=int, default=0, help="smoke test: truncate the corpus")
    ap.add_argument("--max-queries", type=int, default=0, help="smoke test: truncate queries")
    a = ap.parse_args()
    start = time.time()
    threads = int(os.environ.get("OMP_NUM_THREADS", min(8, os.cpu_count())))
    torch.set_num_threads(threads)
    OUT.mkdir(exist_ok=True)

    ids, docs, splits = data.load_beir()
    sentences, gold = data.load_rationales(ids)
    tr, te = splits["train"], splits["test"]
    if a.max_queries:
        for s in (tr, te):
            for key in s:
                s[key] = s[key][:a.max_queries]
    if a.max_docs:  # keeps every judged document so that the metrics stay defined
        judged = sorted(set().union(*tr["rel"], *te["rel"]))
        keep = sorted(set(judged) | set(range(a.max_docs)))
        new = {old: i for i, old in enumerate(keep)}
        ids, docs, sentences = ([seq[i] for i in keep] for seq in (ids, docs, sentences))
        for s in (tr, te):
            s["rel"] = [{new[d] for d in r} for r in s["rel"]]
        gold = {q: [{(new[d], j) for d, j in r} for r in sets]
                for q, sets in gold.items() if all(d in new for r in sets for d, _ in r)}
    log(f"{len(docs)} documents, {len(tr['ids'])} train and {len(te['ids'])} test queries")
    res = {"config": {**vars(a), "threads": threads, "dense_model": DENSE, "cross_model": CROSS},
           "data": {"documents": len(docs), "train_queries": len(tr["ids"]),
                    "test_queries": len(te["ids"])},
           "selection": {}, "stages": {}}

    bm25 = lexical_stage(docs, tr, te, res)
    log(f"bm25 selected {res['selection']['bm25']}")
    save(res)

    dense_model = SentenceTransformer(DENSE, device="cpu")
    tag = f"{len(docs)}"
    x, seconds = embed(dense_model, docs, f"docs-{tag}")
    res["data"]["corpus_encoding_seconds"] = seconds
    q_tr, _ = embed(dense_model, tr["text"], f"train-{len(tr['text'])}")
    q_te, enc_lat = timed(lambda t: dense_model.encode([t], normalize_embeddings=True,
                                                       show_progress_bar=False)[0], te["text"])
    q_te = np.stack(q_te)
    log("embeddings ready")
    ann_stage(x, q_te, te["rel"], a.seeds, res)
    save(res)

    lex_tr = [bm25.scores(q) for q in tr["text"]]
    dense_tr = [x @ v for v in q_tr]
    kind, alpha, k_rrf = choose_fusion(lex_tr, dense_tr, tr, res)
    log(f"fusion: convex {kind} alpha={alpha}, rrf k={k_rrf}")

    lex_te, lex_lat = timed(bm25.scores, te["text"])
    dense_te, dense_lat = timed(lambda v: x @ v, q_te)
    first_ms = lex_lat["p50_ms"] + dense_lat["p50_ms"] + enc_lat["p50_ms"]
    pq, rankings = {}, {}

    def stage(name, ranking, latency_ms):
        rankings[name] = ranking
        row, pq[name] = summarise(ranking, te["rel"])
        res["stages"][name] = {**row, "latency_p50_ms": latency_ms}
        log(f"{name:14s} ndcg@10 {row['ndcg@10']:.4f} recall@100 {row['recall@100']:.4f}")

    def full_ranking(score_rows):
        return [top_k(s, 1000).tolist() for s in score_rows]

    stage("bm25", full_ranking(lex_te), lex_lat["p50_ms"])
    stage("dense", full_ranking(dense_te), dense_lat["p50_ms"] + enc_lat["p50_ms"])
    for name, fn in (("rrf-60", lambda l, d: rrf(l, d, 60)),
                     ("rrf-tuned", lambda l, d: rrf(l, d, k_rrf)),
                     ("convex", lambda l, d: convex(l, d, alpha, kind))):
        fused, lat = timed(lambda p: fn(*p), list(zip(lex_te, dense_te)))
        stage(name, full_ranking(fused), first_ms + lat["p50_ms"])
    fused_te = fused
    res["latency_components"] = {"query_encoding": enc_lat, "bm25": lex_lat, "dense_exact": dense_lat,
                                 "convex_fusion": lat}
    save(res)

    cross = CrossEncoder(CROSS, device="cpu")
    a.depth, rate = affordable_depth(cross, docs, te["text"][0], a, len(tr["ids"]), len(te["ids"]),
                                     time.time() - start)
    res["config"].update(depth=a.depth, cross_pairs_per_second=rate)
    n_blend = min(a.blend_queries, len(tr["ids"]))
    sub = np.random.default_rng(0).permutation(len(tr["ids"]))[:n_blend]
    fused_tr = [convex(lex_tr[i], dense_tr[i], alpha, kind) for i in range(len(tr["ids"]))]
    cand_tr = [top_k(fused_tr[i], a.depth).tolist() for i in sub]
    ce_tr, _ = rerank_scores(cross, docs, [tr["text"][i] for i in sub], cand_tr)
    log("train queries reranked")
    depths = [d for d in (10, 20, 50, 100) if d <= a.depth]
    grid = {(d, b): float(np.mean([metrics.ndcg(blend(fused_tr[i], ce, c, d, b), tr["rel"][i])
                                   for i, ce, c in zip(sub, ce_tr, cand_tr)]))
            for d in depths for b in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)}
    best_depth, beta = max(grid, key=grid.get)
    res["selection"]["rerank"] = {"depth": best_depth, "beta": beta, "train_queries": n_blend,
                                  "train_ndcg@10": {f"depth={d},beta={b}": v for (d, b), v in grid.items()}}

    cand_te = [r[:a.depth] for r in rankings["convex"]]
    ce_te, _ = rerank_scores(cross, docs, te["text"], cand_te)
    log("test queries reranked")
    for d in depths:
        # latency is measured separately for each depth so batching effects are real
        _, lat = rerank_scores(cross, docs, te["text"][:30], [c[:d] for c in cand_te[:30]])
        base = res["stages"]["convex"]["latency_p50_ms"] + lat["p50_ms"]
        for label, b in (("ce", 1.0), ("blend", beta)):
            stage(f"{label}@{d}", [blend(f, ce, r, d, b) for f, ce, r in
                                   zip(fused_te, ce_te, rankings["convex"])], base)
    final = f"blend@{best_depth}"
    res["selection"]["final_stage"] = final
    res["paired_ndcg@10"] = {
        f"{a_} - {b_}": metrics.paired_difference(pq[a_]["ndcg@10"], pq[b_]["ndcg@10"])
        for a_, b_ in (("dense", "bm25"), ("convex", "bm25"), ("convex", "dense"),
                       ("convex", "rrf-60"), (final, "convex"), (f"ce@{best_depth}", "convex"))}
    save(res)

    ev_train = [i for i, q in enumerate(tr["ids"]) if q in gold][:a.evidence_train]
    full_tr = [top_k(fused_tr[i], 1000).tolist() for i in ev_train]
    ce_ev, _ = rerank_scores(cross, docs, [tr["text"][i] for i in ev_train],
                             [c[:best_depth] for c in full_tr])
    train_rank = [blend(fused_tr[i], ce, c, best_depth, beta)
                  for i, ce, c in zip(ev_train, ce_ev, full_tr)]
    ev_tr = {k: [tr[k][i] for i in ev_train] for k in ("ids", "text")}
    evidence_stage(cross, dense_model, {"train": train_rank, "test": rankings[final]},
                   te, ev_tr, sentences, gold, a, res)
    save(res)
    charts(res, OUT)
    res["config"]["run_minutes"] = (time.time() - start) / 60
    save(res)
    log("done")


if __name__ == "__main__":
    main()
