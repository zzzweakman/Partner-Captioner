"""Deterministic speech and action metrics."""

import re
from collections import Counter
from functools import lru_cache


def words(text):
    return re.findall("[a-z0-9]+(?:'[a-z0-9]+)*", (text or "").lower().replace("’", "'"))


def edit_distance(ref, hyp):
    cost = list(range(len(hyp) + 1))
    for i, x in enumerate(ref, 1):
        row = [i]
        for k, y in enumerate(hyp, 1):
            row.append(min(row[-1] + 1, cost[k] + 1, cost[k - 1] + (x != y)))
        cost = row
    return cost[-1]


def matches(ref, hyp, tolerance=0.50):
    """Monotone one-to-one boundary matching; maximize matches then minimize total error."""
    ref, hyp = sorted(ref), sorted(hyp)

    @lru_cache(None)
    def best(i, j):
        if i == len(ref) or j == len(hyp):
            return (0, 0.0)
        candidates = [best(i + 1, j), best(i, j + 1)]
        delta = abs(ref[i] - hyp[j])
        if delta <= tolerance + 1e-9:
            count, score = best(i + 1, j + 1)
            candidates.append((count + 1, score - delta))
        return max(candidates)

    count, score = best(0, 0)
    return count, round(-score, 5)


def boundary(r, h):
    n, err = matches(r, h)
    return Counter(matched=n, ref=len(r), hyp=len(h), error=err)


def metric(c):
    n = c["matched"]
    return dict(
        ref=c["ref"],
        pred=c["hyp"],
        matched=n,
        precision=round(n / max(c["hyp"], 1), 4),
        recall=round(n / max(c["ref"], 1), 4),
        f1=round(2 * n / max(1, c["ref"] + c["hyp"]), 4),
        matched_mae_s=round(c["error"] / n, 4) if n else None,
    )


def dialogue(s):
    return words(" ".join(x.get("text") or "" for x in sorted(s, key=lambda x: x["start_seconds"])))


def scores(ref, pred, j):
    # Compare exact speaker labels per time bin. Reference unknown is excluded, not silence.
    score = Counter()

    def speakers(rows, t):
        return {r["speaker"] for r in rows if r["start_seconds"] <= t < r["end_seconds"]}

    for i in range(j["N"]):
        t = (i + 0.5) / j["fps"]
        rs = speakers(ref, t)
        if "unknown" in rs:
            continue
        ps = speakers(pred, t)
        score.update(ref=len(rs), hyp=len(ps), matched=len(rs & ps))
    return score
