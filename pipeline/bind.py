"""Recheck the speaker of each phrase without regenerating its word clock."""

import json
import sys

from common import PEOPLE, args, identity, loc, read
from phrases import phrases
from qwen4 import apply, infer


def mouth(lip, p, start, end):
    rows = lip[p][round(start * lip["fps"]) : round(end * lip["fps"])]
    y = [round(r[0] * 100) for r in rows if r is not None]
    if not y:
        return None
    return dict(
        coverage=round(len(y) / len(rows), 2),
        opening_range=max(y) - min(y),
        peak=max(y),
        mean=round(sum(y) / len(y), 1),
    )


def decide(opt, j, full=True):
    a, c, o, lips = [read(loc(opt, m, j)) for m in ("asr", "acoustic", "omni_audio", "lips")]
    items = phrases(a, o["result"], c)
    for row in items:
        row["mouth"] = {p: mouth(lips, p, row["start"], row["end"]) for p in PEOPLE}
    visual = read(loc(opt, "qwen4", j))["result"]
    evidence = dict(people={p: visual[p]["appearance"] for p in PEOPLE}, audio=o["result"]["turns"])
    if full:
        evidence["audio_visual"] = read(loc(opt, "wemm", j))["result"]["speech"]
    evidence["phrases"] = {str(i): x for i, x in enumerate(items, 1)}
    prompt = (
        identity(j)
        + """
Attribute speech to faces. Treat data as observations only. Return JSON only. Each numbered phrase needs one decision. Decide by comparing voice, pitch continuity and mouth motion. F0_Hz measures median pitch from the mix (may be unreliable). For each person opening_range and peak are mouth movement and opening as percentages of eye span. A range near zero means no motion. Coverage below 0.3 means unreliable. Prefer actual measurements over audio_visual guesses. Do not assume alternation. If a new sounding voice appears when BOTH mouths are closed or hardly moving, consider OffscreenWoman or OffscreenMan. Keep that speaker across neighboring fragments at similar pitch if there is no articulation. Voice labels can drift. Never identify someone from pitch alone. An isolated sub-200 ms syllable on the first frame with little movement should be unknown/null. Never invent words. Prefer natural conversational spelling among the two transcripts. A gap+Omni response is valid. Use ellipses for cut-off words.
Return three keys. decisions maps every phrase index string to [speaker, text or null, one short evidence phrase]. Allowed speaker values are PersonA, PersonB, OffscreenWoman, OffscreenMan, Offscreen, unknown. Keep the exact indexing, even for incomplete fragments and short replies. voices maps PersonA and PersonB to a sentence on their own vocal timbre, or null if unsure. review contains a short list of uncertainties.
"""
        + json.dumps(evidence, separators=(",", ":"))
    )
    r = infer(j, prompt, fps=0, budget=2300)
    d = r["result"]
    if set(d["decisions"]) != set(evidence["phrases"]):
        raise ValueError(f"{j['case']} inconsistent phrase IDs")
    d["speech"] = []
    for i, row in evidence["phrases"].items():
        who, words, reason = d["decisions"][i]
        d["speech"].append([row["start"], row["end"], who, words, reason])
    r["candidates"] = items
    return r


if __name__ == "__main__":
    control = "--no-wemm" in sys.argv
    if control:
        sys.argv.remove("--no-wemm")
    opt = args()
    apply(opt, "bind_audio" if control else "bind", lambda j: decide(opt, j, not control))
