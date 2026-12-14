"""Work-order media and ID routing. Never opens a transcript or reference annotation."""

import argparse
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PARTNER_RUN", HERE.parent / "runs/demo")).resolve()
MODELS = Path(os.environ.get("PARTNER_MODELS", HERE.parent / "models")).resolve()
PEOPLE = ("PersonA", "PersonB")


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=Path, default=ROOT / "jobs.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "base")
    p.add_argument("--only", nargs="+", help="case numbers or source IDs")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def read(path):
    return json.loads(path.read_text())


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + f".{os.getpid()}.tmp")
    part.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    part.replace(path)


def jobs(opt):
    seen = set()
    for line in opt.jobs.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sid = r["source_id"]
        if opt.only and sid not in opt.only:
            continue
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", sid) or sid in seen:
            raise ValueError("Invalid or duplicate source_id")
        seen.add(sid)
        n = r["num_frames"]
        directory = opt.jobs.resolve().parent / "work" / sid
        source = dict(
            width=1280,
            height=720,
            num_frames=n,
            duration_seconds=n / 24,
            fps_num=24,
            fps_den=1,
            clip_path=str(directory / "watch.mp4"),
            audio_path=str(directory / "mix.wav"),
        )
        yield dict(
            id=sid,
            case=sid,
            source=source,
            video=source["clip_path"],
            audio=source["audio_path"],
            masks=str(directory / "person_masks.npz"),
            split=r.get("split", "unspecified"),
            source_group=r.get("source_group", sid),
            dur=n / 24,
            fps=24,
            N=n,
            anchors=r["anchors"],
            manifest={p: r.get("erased_manifest_id", {}).get(p) for p in PEOPLE},
        )
    if not seen:
        raise ValueError("No matching jobs in " + str(opt.jobs))


def loc(opt, stage, job):
    return opt.out / stage / (job["id"] + ".json")


def pending(opt, stage):
    return [j for j in jobs(opt) if opt.force or not loc(opt, stage, j).is_file()]


def identity(j):
    width = j["source"]["width"]
    centers = {
        name: round((a["bbox_xyxy"][0] + a["bbox_xyxy"][2]) / 2 / width * 100)
        for name, a in j["anchors"].items()
    }
    frames = [a["frame"] for a in j["anchors"].values()]
    when = (
        "At the first frame"
        if frames == [0, 0]
        else f"At their anchor frames {frames[0]} and {frames[1]} respectively"
    )
    return (
        f"Two tracked people in a {j['dur']:.3f} second clip. {when}, "
        f"PersonA is centered at {centers['PersonA']}% and PersonB at {centers['PersonB']}% of image width from the left. "
        "Keep these IDs fixed. Ignore incidental bystanders. Use English. All times are seconds from clip start. "
    )


def parse(text):
    text = text.rsplit("</think>", 1)[-1].strip()
    return json.JSONDecoder().raw_decode(text[text.index("{") :])[0]
