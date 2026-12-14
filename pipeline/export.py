"""Compile a model draft to the Global + Event primary schema. No human labels are read."""

import json
import os
import re
from collections import Counter

from common import PEOPLE, args, jobs, loc, read, save

SPEAKERS = (*PEOPLE, "OffscreenMan", "OffscreenWoman", "Offscreen", "unknown")


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def clean(text):
    check(isinstance(text, str) and text.strip(), f"empty description {text!r}")
    return " ".join(text.split())


def events(j, p, rows):
    starts = [round(float(t) * j["fps"]) for t, _ in rows] + [j["N"]]
    check(starts[0] == 0 and len(rows), f"{p} does not start at 0")
    track = []
    for i, ((_, text), a, b) in enumerate(zip(rows, starts, starts[1:]), 1):
        text = clean(text)
        check(
            0 <= a < b <= j["N"] and text.startswith((p + " ", p + "'s ", p + "’s ")),
            (j["case"], p, a, b, text),
        )
        track.append(
            dict(
                event_id=f"{p}_{i}",
                start_frame=a,
                end_frame_exclusive=b,
                start_seconds=a / j["fps"],
                end_seconds=b / j["fps"],
                text=text,
                visibility="unknown",
                start_truncated=False,
                end_truncated=False,
            )
        )
    return track


def bounds(a, b, duration):
    a, b = float(a), float(b)
    check(0 <= a < b <= duration + 0.04, (a, b, duration))
    return a, min(duration, b)


def speech(rows, duration):
    out = []
    turn = 0
    for i, (a, b, who, text, *_) in enumerate(sorted(rows, key=lambda r: float(r[0])), 1):
        check(who in SPEAKERS, who)
        a, b = bounds(a, b, duration)
        check(a < b, "empty speech interval")
        text = clean(text) if text is not None else None
        if not out or who == "unknown" or who != out[-1]["speaker"] or a - out[-1]["end_seconds"] > 1.5:
            turn += 1
        out.append(
            dict(
                segment_id=f"u_{i:02}",
                turn_id=f"t_{turn:02}",
                speaker=who,
                text=text,
                language="en",
                start_seconds=a,
                end_seconds=b,
                timing_precision="segment",
                timing_status="automatic",
                transcript_status="needs_review",
                start_truncated=a <= 0.1 and (text is None or text.startswith(("...", "…"))),
                end_truncated=b >= duration - 0.1 and (text is None or text.endswith(("...", "…"))),
            )
        )
    return out


def activity(p, segments, sounds, duration):
    ranges = []
    for s in segments:
        if s["speaker"] in (p, "unknown"):
            ranges.append(
                (s["start_seconds"], s["end_seconds"], "speech" if s["speaker"] == p else "unknown")
            )
    for a, b, who, _ in sounds:
        if who in (p, "unknown"):
            ranges.append((a, b, "non_speech_vocalization" if who == p else "unknown"))
    points = sorted({0, duration} | {v for a, b, _ in ranges for v in (a, b)})
    track = []
    for start, end in zip(points, points[1:]):
        active = {state for a, b, state in ranges if a <= start and b >= end}
        state = next(
            (x for x in ("speech", "non_speech_vocalization", "unknown") if x in active), "silent"
        )
        if track and track[-1]["state"] == state:
            track[-1]["end_seconds"] = end
        else:
            track.append(dict(start_seconds=start, end_seconds=end, state=state))
    return track


def role_names(s):
    # Preserve the English article "A" while expanding shorthand in evidence.
    s = re.sub(
        r"\b([AB])(?=\s+(?:range|mean|coverage|mouth|based|is|has|may|seems|appears|speaks|clearly|nearly|opening|peak|near|articulates)\b|[’']s)",
        r"Person\1",
        s,
    )
    return re.sub(r"\bB\b", "PersonB", s)


def compile_record(j, d, binding, lang):
    sid = j["id"]
    check(lang == "English", f"{sid} expected English, ASR returned {lang!r}")
    transcript = speech(binding["speech"], j["dur"])
    sounds = []
    for start, end, who, note in d["sounds"]:
        check(who in SPEAKERS, who)
        a, b = bounds(start, end, j["dur"])
        sounds.append((a, b, who, clean(note)))
    roles = {}
    paragraphs = []
    directions = []
    for p, q in (PEOPLE, PEOPLE[::-1]):
        directions.append(
            dict(
                direction_id=f"{sid}__generate_{p[-1]}",
                target_id=p,
                user_id=q,
                erased_manifest_id=j["manifest"][p],
            )
        )
        roles[p] = f"Restore {p}. Preserve {q} and the visible background."
        appearance = clean(d[p]["appearance"])
        check(appearance.startswith(p + " "), appearance)
        voice = d[p].get("voice")
        if voice and any(s["speaker"] == p for s in transcript):
            appearance += " " + clean(voice)
        paragraphs.append(appearance)
    paragraphs.append(clean(d["setting"]))
    notes = [role_names(n) for n in dict.fromkeys(binding.get("review", []) + d.get("review", []))]
    quality = dict(
        status="draft",
        binding="needs_review",
        speech_alignment="needs_review",
        behavior_timing="needs_review",
        audio_video_sync="needs_review",
        reviewer=None,
        notes=notes,
    )
    return dict(
        schema="partner.global_event.pilot.v2",
        revision=1,
        case_number=j["case"],
        sample_kind="real",
        source_id=sid,
        source_group=j["source_group"],
        split=j["split"],
        source={k: v for k, v in j["source"].items() if k not in ("clip_path", "audio_path")},
        directions=directions,
        annotation_language="en",
        language="en",
        language_evidence=dict(dialogue_language=lang, method="Qwen3-ASR"),
        **{"global": dict(text="\n\n".join(paragraphs), role_by_target=roles)},
        events={p: events(j, p, d[p]["events"]) for p in PEOPLE},
        speech_segments=transcript,
        activity={p: activity(p, transcript, sounds, j["dur"]) for p in PEOPLE},
        non_speech_notes=[
            dict(
                start_seconds=a,
                end_seconds=b,
                evidence=f"{note} Possible source is {who}.",
                review_status="needs_review",
            )
            for a, b, who, note in sounds
        ],
        quality=quality,
        training_accepted=False,
    )


def verify(r):
    n = r["source"]["num_frames"]
    dur = r["source"]["duration_seconds"]
    for p in PEOPLE:
        track = r["events"][p]
        counts = [0] * n
        for e in track:
            for i in range(e["start_frame"], e["end_frame_exclusive"]):
                counts[i] += 1
        check(counts == [1] * n, "action coverage " + p)
        cursor = 0
        for s in r["activity"][p]:
            check(s["start_seconds"] == cursor < s["end_seconds"], "activity coverage " + p)
            cursor = s["end_seconds"]
        check(cursor == dur, "incomplete activity " + p)
    return dict(
        case=r["case_number"],
        frames=n,
        target_frames=n * 2,
        segments=len(r["speech_segments"]),
        **{p: len(r["events"][p]) for p in PEOPLE},
    )


def write_rows(path, rows):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))
    tmp.replace(path)


def run(opt):
    result = []
    queue = []
    checks = []
    v, b = "visual_review", "bind_audio"
    for j in jobs(opt):
        visual, asr, wemm = [read(loc(opt, k, j)) for k in [v, "asr", "wemm"]]
        check(all(r["source_id"] == j["id"] for r in (visual, asr, wemm)), j["id"])
        row = compile_record(j, visual["result"], visual["binding"], asr["language"])
        checks.append(verify(row))
        result.append(row)
        queue.append(
            dict(
                source_id=j["id"],
                case=j["case"],
                notes=row["quality"]["notes"],
                evidence=[[*x[:4], role_names(x[4])] for x in visual["binding"]["speech"]],
                non_speech=row["non_speech_notes"],
                conflicting_wemm_phrases=[
                    x[:4]
                    for x in wemm["result"]["speech"]
                    if not any(
                        x[2] == s["speaker"]
                        and float(x[0]) < s["end_seconds"]
                        and float(x[1]) > s["start_seconds"]
                        for s in row["speech_segments"]
                    )
                ],
            )
        )
    check(result, "no selected jobs")
    path = opt.out / "global_event.jsonl"
    if path.exists():
        old = {json.loads(line)["source_id"] for line in path.read_text().splitlines()}
        if old - {row["source_id"] for row in result}:
            raise ValueError("Select a new --out to export a subset")
    report = dict(
        stages=[v, b],
        sources=len(result),
        directions=len(result) * 2,
        events=sum(x[p] for x in checks for p in PEOPLE),
        checked_target_frames=sum(x["target_frames"] for x in checks),
        missing_or_multiple_events=0,
        segments=sum(x["segments"] for x in checks),
        speakers=Counter(s["speaker"] for r in result for s in r["speech_segments"]),
        per_source=checks,
    )
    write_rows(opt.out / "global_event.jsonl", result)
    write_rows(opt.out / "review_queue.jsonl", queue)
    save(opt.out / "checks.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    run(args())
