"""Read-only, post-evaluation triage. No reference or hand-written case decisions."""

import json

from shared import PEOPLE, ROOT, jobs, load, opts, save


def diagnose(j, row):
    lips = load(j, "lips")
    raw = load(j, "wemm")["result"].get("speech", [])
    valid = [t for t in raw if len(t) >= 3 and t[2] in PEOPLE]
    trials, conflicts = 0, 0
    warnings = []
    for turn in row["speech_segments"]:
        a, b, speaker = turn["start_seconds"], turn["end_seconds"], turn["speaker"]
        if speaker not in PEOPLE:
            continue
        for other in valid:
            overlap = min(b, float(other[1])) - max(a, float(other[0]))
            if overlap <= 0:
                continue
            trials += overlap
            if other[2] != speaker:
                conflicts += overlap
                warnings.append(
                    dict(
                        start=round(max(a, float(other[0])), 3),
                        end=round(min(b, float(other[1])), 3),
                        chosen=speaker,
                        alternate=other[2],
                    )
                )
    return dict(
        coverage={p: sum(x is not None for x in lips[p]) for p in PEOPLE},
        conflicts=warnings,
        conflict_seconds=round(conflicts, 3),
        compared_seconds=round(trials, 3),
    )


if __name__ == "__main__":
    rows = {
        d["source_id"]: d
        for d in map(json.loads, (ROOT / "tuned/global_event.jsonl").read_text().splitlines())
    }
    audit = {j["case"]: diagnose(j, rows[j["id"]]) for j in jobs(opts())}
    save(ROOT / "triage.json", audit)
    for case, r in audit.items():
        print(case, r["conflict_seconds"], "/", r["compared_seconds"], "s")
