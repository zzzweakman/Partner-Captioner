"""CPU replay of the frozen clocks and speaker experiments. Uses the production decision code."""

import json
import sys
from collections import Counter
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME / "pipeline"))
sys.path.insert(0, str(HOME / "pipeline/speaker"))
from common import PEOPLE, read  # noqa: E402
from evaluate import boundary, scores  # noqa: E402
from propose import decide_from_evidence  # noqa: E402

METHODS = {
    "unchanged": {},
    "head_av": dict(signal="head_av", use_voice=False),
    "face_v": dict(signal="face_v", use_voice=False),
    "face_av": dict(use_voice=False),
    "face_voice": dict(crosscheck=False),
    "combined": {},
    "strict_voice": dict(sim_min=0.40),
    "audio_late": dict(signal="audio_late", use_voice=False),
    "audio_early": dict(signal="audio_early", use_voice=False),
    "qwen_silent": {},
}


def unpack(rows):
    return [
        dict(start_seconds=a, end_seconds=b, speaker=p, segment_id=str(i), text=None)
        for i, (a, b, p) in enumerate(rows)
    ]


def replay(d, method):
    rows = unpack(d["turns"])
    votes = d["silent_votes"]
    if method == "qwen_silent":
        for r, vote in zip(rows, votes, strict=True):
            if vote in PEOPLE:
                r["speaker"] = vote
    elif method != "unchanged":
        meta = dict(id=d["case"], fps=d["fps"], N=d["frames"], turns=rows)
        pack = dict(
            source_id=meta["id"],
            fps=d["av_fps"],
            curves=d["curves"],
            voice_similarity=d["voice_similarity"],
            turn_clock=[item[:2] for item in d["turns"]],
        )
        direct = {p: list(map(int, d["detections"][p])) for p in PEOPLE}
        decisions = decide_from_evidence(meta, pack, direct, votes, **METHODS[method])
        for r, q in zip(rows, decisions, strict=True):
            r["speaker"] = q["suggested"]
    return rows


def metric(c):
    return dict(c, f1=round(2 * c["hit"] / max(1, c["gold"] + c["pred"]), 6))


def run():
    clips = [
        json.loads(line) for line in (HOME / "examples/observations.jsonl").read_text().splitlines()
    ]
    expected = read(HOME / "docs/results/speaker.json")
    caption = read(HOME / "docs/results/captions.json")
    held = {"L03", "L07", "L09"}
    for group in ["long10", "r2"]:
        samples = [d for d in clips if d["group"] == group]
        print(group, "—", len(samples), "clips")
        for method in METHODS:
            if group == "r2" and method == "qwen_silent":
                continue
            total = Counter()
            found = {}
            for d in samples:
                rows = replay(d, method)
                cnt = scores(unpack(d["reference"]), rows, dict(fps=d["fps"], N=d["frames"]))
                c = Counter(
                    hit=cnt["matched"],
                    gold=cnt["ref"],
                    pred=cnt["hyp"],
                    turns=len(rows),
                    edits=sum(
                        s["speaker"] != item[2] for s, item in zip(rows, d["turns"], strict=True)
                    ),
                )
                total.update(c)
                found[d["case"]] = metric(c)
            if dict(all=metric(total), per_case=found) != expected[group][method]:
                raise ValueError(f"Speaker regression in {group}/{method}")
            print(f"  {method:15} {metric(total)['f1']:.2%}   {total['edits']} changes")
    for key in ["base", "tuned"]:
        for group in ["dev", "held", "all"]:
            cuts, voice = Counter(), Counter()
            for d in clips:
                if d["group"] != "long10":
                    continue
                if group != "all" and (d["case"] in held) != (group == "held"):
                    continue
                for p in PEOPLE:
                    cuts.update(boundary(d["ref_cuts"][p], d[key + "_cuts"][p]))
                voice.update(
                    scores(
                        unpack(d["reference"]),
                        unpack(d["base" if key == "base" else "turns"]),
                        dict(N=d["frames"], fps=d["fps"]),
                    )
                )
            for kind, count in [("cut_f1", cuts), ("speaker_f1", voice)]:
                f = round(2 * count["matched"] / max(1, count["ref"] + count["hyp"]), 5)
                if f != caption[key][group][kind]:
                    raise ValueError((key, group, kind, f))
            print(f"  {key:7} {group:5} cuts {caption[key][group]['cut_f1']:.2%}  speakers {f:.2%}")
    print("PASS — all recorded speaker and boundary checks matched.")


if __name__ == "__main__":
    run()
