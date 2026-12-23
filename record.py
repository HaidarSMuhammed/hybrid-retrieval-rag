"""Save three test claims with their BM25, dense and fused top 10 for the animation.

No training and no reranking. Settings are read from results/metrics.json, and the
recomputed mean nDCG@10 must agree with the values stored there.
"""
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from hybridrag import data, metrics
from hybridrag.ann import top_k
from hybridrag.bm25 import BM25
from hybridrag.fusion import convex
from visualise import hero

OUT = Path("results")


def main():
    res = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    ids, docs, splits = data.load_beir()
    te = splits["test"]
    titles = [r["title"] for r in load_dataset("BeIR/scifact", "corpus", split="corpus")]
    sel = res["selection"]
    bm25 = BM25(docs, sel["bm25"]["k1"], sel["bm25"]["b"])
    model = SentenceTransformer(res["config"]["dense_model"], device="cpu")
    x = model.encode(docs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    q = model.encode(te["text"], normalize_embeddings=True, show_progress_bar=False)

    rows = []
    for qid, claim, rel, v in zip(te["ids"], te["text"], te["rel"], q):
        lex, dense = bm25.scores(claim), x @ v
        fused = convex(lex, dense, sel["convex"]["alpha"], sel["convex"]["normalisation"])
        columns = {k: top_k(s, 10).tolist() for k, s in (("bm25", lex), ("dense", dense), ("fused", fused))}
        ndcg = {k: metrics.ndcg(r, rel) for k, r in columns.items()}
        gap = ndcg["fused"] - max(ndcg["bm25"], ndcg["dense"])
        kind = "better" if gap > 1e-9 else "worse" if gap < -1e-9 else "same"
        shown = set().union(*columns.values())
        rows.append({"kind": kind, "claim_id": qid, "claim": claim, "columns": columns, "ndcg": ndcg,
                     "gold": sorted(rel), "titles": {d: titles[d] for d in shown}})

    mean = {k: float(np.mean([r["ndcg"][k] for r in rows])) for k in ("bm25", "dense", "fused")}
    for key, stage in (("bm25", "bm25"), ("dense", "dense"), ("fused", "convex")):
        stored = res["stages"][stage]["ndcg@10"]
        print(f"{stage}: nDCG@10 {mean[key]:.4f}, stored {stored:.4f}", flush=True)
        assert abs(mean[key] - stored) < 2e-3, "rankings do not reproduce the reported run"

    groups = {k: [r for r in rows if r["kind"] == k] for k in ("better", "same", "worse")}
    out = {"mean_ndcg@10": mean, "counts": {k: len(g) for k, g in groups.items()},
           "examples": [g[len(g) // 2] for g in groups.values() if g]}
    (OUT / "examples.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    # JSON turns document indices used as keys into strings; reload so both paths match
    hero(json.loads((OUT / "examples.json").read_text(encoding="utf-8")), OUT)


if __name__ == "__main__":
    main()
