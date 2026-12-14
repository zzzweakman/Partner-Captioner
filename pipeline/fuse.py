"""Aggregate visible facial evidence over short time windows."""

from statistics import median


def cues(lip, person):
    rows = []
    hop = round(lip["fps"] / 4)
    seq = lip[person]
    for k in range(0, len(seq), hop):
        ok = [v for v in seq[k : k + hop] if v is not None]
        if len(ok) < 2:
            rows.append(None)
            continue
        g, x, y = zip(*ok)
        rows.append(
            [
                round(100 * (max(g) - min(g))),
                round(100 * max(g)),
                round(100 * median(x)),
                round(100 * median(y)),
            ]
        )
    return rows
