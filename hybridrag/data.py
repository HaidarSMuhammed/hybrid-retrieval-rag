"""SciFact: BeIR retrieval split plus sentence-level rationales from the original release.

Data: Wadden et al., "Fact or Fiction: Verifying Scientific Claims" (CC BY-NC 4.0).
"""
import json
import tarfile
import urllib.request
from pathlib import Path

from datasets import load_dataset

RELEASE = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
DATA = Path("data")


def load_beir():
    corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
    queries = {str(r["_id"]): r["text"]
               for r in load_dataset("BeIR/scifact", "queries", split="queries")}
    ids = [str(r["_id"]) for r in corpus]
    index = {d: i for i, d in enumerate(ids)}
    docs = [f"{r['title']} {r['text']}".strip() for r in corpus]
    splits = {}
    qrels = load_dataset("BeIR/scifact-qrels")
    for split in ("train", "test"):
        rel = {}
        for r in qrels[split]:
            if r["score"] > 0:
                rel.setdefault(str(r["query-id"]), set()).add(index[str(r["corpus-id"])])
        qids = sorted(rel, key=int)
        splits[split] = {"ids": qids, "text": [queries[q] for q in qids],
                         "rel": [rel[q] for q in qids]}
    return ids, docs, splits


def load_rationales(doc_ids):
    """Returns (sentences per document index, {claim id: [set of (doc, sentence), ...]})."""
    path = DATA / "scifact_release.tar.gz"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(RELEASE, path)
    wanted = ("corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl")
    rows = {}
    with tarfile.open(path) as tar:  # read in memory; nothing is extracted to disk
        for member in tar.getmembers():
            name = Path(member.name).name
            if name in wanted:
                lines = tar.extractfile(member).read().decode("utf-8").splitlines()
                rows[name] = [json.loads(line) for line in lines]
    index = {d: i for i, d in enumerate(doc_ids)}
    sentences = [[] for _ in doc_ids]
    for r in rows["corpus.jsonl"]:
        if str(r["doc_id"]) in index:
            sentences[index[str(r["doc_id"])]] = [s.strip() for s in r["abstract"]]
    gold = {}
    for name in wanted[1:]:
        for claim in rows[name]:
            sets = [{(index[d], s) for s in ev["sentences"]}
                    for d, evs in claim["evidence"].items() for ev in evs]
            if sets:
                gold[str(claim["id"])] = sets
    return sentences, gold
