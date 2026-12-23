"""Charts from results/metrics.json and the hero animation from results/examples.json."""
import argparse
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from PIL import Image

from hybridrag import style

LIGHT, GREEN = style.TEXT, "#0aac23"


def plain_log(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def ann_chart(res, out):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    ann = res["ann"]
    panels = (("evals", "similarity evaluations per query", [200, 500, 1000, 2000, 5000]),
              ("p50_ms", "median latency per query (ms)", [0.1, 0.2, 0.5, 1, 2, 4]))
    for axis, (key, label, ticks) in zip(ax, panels):
        for name, colour in (("hnsw", style.BLUE), ("ivf", style.ORANGE)):
            axis.plot([r[key] for r in ann[name]], [r["recall@10"] for r in ann[name]], "o-",
                      c=colour, ms=4, label=name.upper())
        axis.plot(ann["exact"][key], 1.0, "*", c=LIGHT, ms=12, ls="none", label="exact search")
        axis.set(xscale="log", xlabel=label)
        plain_log(axis.xaxis, ticks)
    ax[0].set_ylabel("recall of the exact top 10")
    ax[0].legend(loc="lower right")
    fig.suptitle(f"Approximate search on {res['data']['documents']:,} documents", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "ann.png", dpi=150)
    plt.close(fig)


def stage_chart(res, out):
    names = {"bm25": "BM25", "dense": "dense (MiniLM)", "rrf-60": "RRF, k=60", "rrf-tuned": "RRF, tuned k",
             "convex": "convex fusion", "ce@10": "cross-encoder, top 10", "blend@10": "blend, top 10",
             "ce@20": "cross-encoder, top 20", "blend@20": "blend, top 20",
             "ce@50": "cross-encoder, top 50", "blend@50": "blend, top 50"}
    stages = res["stages"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for y, (key, r) in enumerate(stages.items()):
        colour = style.BLUE if key == "convex" else style.ORANGE if key == "bm25" else \
            style.AQUA if key == "dense" else style.GREY
        lo, hi = r["ci95"]["ndcg@10"]
        ax.plot([lo, hi], [y, y], c=colour, lw=1.5)
        ax.plot(r["ndcg@10"], y, "o", c=colour, ms=6)
        ms = r["latency_p50_ms"]
        latency = f"{ms:.2f} ms" if ms < 1 else f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"
        ax.text(0.795, y, f"{r['ndcg@10']:.3f}", va="center", ha="right", color=LIGHT, fontsize=10)
        ax.text(0.845, y, latency, va="center", ha="right", color=style.MUTED, fontsize=10)
    ax.text(0.795, -0.9, "nDCG@10", ha="right", va="center", color=style.MUTED, fontsize=9)
    ax.text(0.845, -0.9, "p50 time", ha="right", va="center", color=style.MUTED, fontsize=9)
    ax.set(yticks=range(len(stages)), yticklabels=[names[k] for k in stages],
           xlim=(0.58, 0.85), ylim=(len(stages) - 0.4, -1.4),
           xlabel="test nDCG@10 with 95% bootstrap interval")
    ax.set_xticks([0.60, 0.65, 0.70, 0.75])
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Quality and latency by stage ({res['data']['test_queries']} test claims)")
    fig.tight_layout()
    fig.savefig(out / "stages.png", dpi=150)
    plt.close(fig)


def evidence_chart(res, out):
    ev = res["evidence"]
    looks = {"cross-encoder+rank": ("cross-encoder + rank prior", style.BLUE, "-"),
             "lead": ("abstracts in rank order", style.ORANGE, "-"),
             "cross-encoder": ("cross-encoder", style.AQUA, "-"),
             "dense": ("dense", style.GREY, "--"), "bm25": ("BM25", style.GREY, ":")}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for key, (label, colour, line) in looks.items():
        rows = ev["strategies"][key]
        ax.plot([r["budget"] for r in rows], [r["sentence_recall"] for r in rows], line, marker="o",
                ms=4, c=colour, label=label)
    ax.axhline(ev["ceiling_sentence_recall"], c=LIGHT, lw=1, ls=(0, (6, 4)),
               label=f"retrieval ceiling (top {ev['docs_in_pool']} documents)")
    ax.set(xscale="log", xlabel="context budget (tokens)", ylabel="share of gold evidence sentences kept",
           ylim=(0, 1.02))
    plain_log(ax.xaxis, [64, 128, 256, 512, 1024, 2048])
    ax.legend(loc="lower right")
    ax.set_title(f"Evidence that survives the budget ({ev['claims']} test claims)")
    fig.tight_layout()
    fig.savefig(out / "evidence.png", dpi=150)
    plt.close(fig)


def charts(res, out):
    style.use()
    ann_chart(res, out)
    stage_chart(res, out)
    evidence_chart(res, out)


# Hero animation. Coordinates are final-size pixels, y pointing down.
W, H = 960, 560
COLUMNS = (("bm25", "BM25", style.ORANGE, 16), ("dense", "Dense (MiniLM)", style.AQUA, 332),
           ("fused", "Fused", style.BLUE, 648))
CARD_W, CARD_H, TOP, STEP = 296, 29, 142, 33
KINDS = {"better": "fusion beats both retrievers", "same": "fusion ties the better retriever",
         "worse": "fusion loses to the better retriever"}


def shorten(text, n):
    return text if len(text) <= n else text[:n - 1].rsplit(" ", 1)[0] + "…"


def frame(data, ex, move, scale=2):
    """move in [0, 1]: cards travel from the two input lists to the fused list."""
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100 * scale)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.axis("off")

    def text(x, y, s, px, colour=LIGHT, **kw):
        ax.text(x, y, s, fontsize=px * 0.72, color=colour, va="center", parse_math=False, **kw)

    def card(x, y, rank, doc):
        gold = doc in ex["gold"]
        ax.add_patch(FancyBboxPatch((x, y), CARD_W, CARD_H, boxstyle="round,pad=0,rounding_size=5",
                                    fc="#10301a" if gold else "#161b22",
                                    ec=GREEN if gold else style.GRID, lw=1.4 if gold else 0.7))
        text(x + 8, y + CARD_H / 2, str(rank), 11, style.MUTED)
        text(x + 27, y + CARD_H / 2, shorten(ex["titles"][str(doc)], 41), 11)

    text(16, 24, "Hybrid retrieval of scientific evidence: two rankings fused into one", 19, weight="bold")
    text(16, 54, "Claim: " + shorten(ex["claim"], 118), 13)
    text(16, 78, f"Example where {KINDS[ex['kind']]}   |   green = document judged relevant", 12, style.MUTED)
    for key, label, colour, x in COLUMNS:
        text(x, 108, label, 15, colour, weight="bold")
        if key != "fused" or move >= 1:
            text(x + CARD_W, 108, f"nDCG@10 {ex['ndcg'][key]:.2f}", 12, ha="right")
        ax.plot([x, x + CARD_W], [124, 124], c=colour, lw=1.5)
    for key, _, _, x in COLUMNS[:2]:
        for i, doc in enumerate(ex["columns"][key]):
            card(x, TOP + i * STEP, i + 1, doc)
    if move > 0:
        ease = move * move * (3 - 2 * move)
        for i, doc in reversed(list(enumerate(ex["columns"]["fused"]))):
            sources = [(ex["columns"][k].index(doc), x) for k, _, _, x in COLUMNS[:2]
                       if doc in ex["columns"][k]]
            row, x0 = min(sources) if sources else (10, COLUMNS[2][3])
            card(x0 + (COLUMNS[2][3] - x0) * ease, TOP + (row + (i - row) * ease) * STEP, i + 1, doc)
    mean, c = data["mean_ndcg@10"], data["counts"]
    text(16, 494, f"Mean nDCG@10 over all {sum(c.values())} test claims:", 13)
    for (key, label, colour, _), x in zip(COLUMNS, (330, 480, 660)):
        text(x, 494, f"{label.split()[0]} {mean[key]:.3f}", 14, colour, weight="bold")
    text(16, 522, f"Fused list against the better of the two, per claim: higher on {c['better']}, "
                  f"equal on {c['same']}, lower on {c['worse']}.", 12, style.MUTED)
    text(16, 544, "One claim per outcome, the middle one by claim id in that group. Titles truncated. "
                  "Data: SciFact (CC BY-NC 4.0).", 11, style.MUTED)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return Image.open(buffer).convert("RGB")


def hero(data, out):
    style.use()
    frames, durations = [], []
    for ex in data["examples"]:
        for move, ms in [(0.0, 1100)] + [(i / 16, 70) for i in range(1, 16)] + [(1.0, 1800)]:
            frames.append(frame(data, ex, move).resize((W, H), Image.LANCZOS))
            durations.append(ms)
    sheet = Image.new("RGB", (W, H * 3))
    for i, f in enumerate((frames[0], frames[8], frames[16])):
        sheet.paste(f, (0, i * H))
    palette = sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    indexed = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    indexed[0].save(out / "hero.gif", save_all=True, append_images=indexed[1:], duration=durations,
                    loop=0, optimize=True)
    frame(data, data["examples"][0], 1.0).save(out / "hero.png", optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    out = ap.parse_args().results
    charts(json.loads((out / "metrics.json").read_text(encoding="utf-8")), out)
    examples = out / "examples.json"
    if examples.exists():
        hero(json.loads(examples.read_text(encoding="utf-8")), out)
    else:
        print("examples.json is missing: run record.py first to build the hero animation")


if __name__ == "__main__":
    main()
