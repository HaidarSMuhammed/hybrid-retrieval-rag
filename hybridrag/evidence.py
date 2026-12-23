"""Sentence selection under a token budget and survival of gold evidence."""


def select(scores, costs, budget):
    """Greedy by score; a sentence that does not fit is skipped, not truncated."""
    chosen, used = set(), 0
    for i in sorted(range(len(scores)), key=lambda i: -scores[i]):
        if used + costs[i] <= budget:
            chosen.add(i)
            used += costs[i]
    return chosen


def survival(kept, rationales):
    """kept: set of (doc, sentence). rationales: list of sets, each sufficient on its own.
    Returns (share of gold sentences kept, whether any full rationale is kept)."""
    gold = set().union(*rationales)
    return len(gold & kept) / len(gold), float(any(r <= kept for r in rationales))
