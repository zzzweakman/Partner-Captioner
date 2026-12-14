"""Prepare a run directory from local 720p CFR clips and packed binary track masks."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from common import PEOPLE, ROOT


def probe(video):
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,width,height,start_time,duration",
                "-of",
                "json",
                str(video),
            ]
        )
    )
    v = next((x for x in info["streams"] if x["codec_type"] == "video"), {})
    if (v.get("width"), v.get("height")) != (1280, 720) or not any(
        x["codec_type"] == "audio" for x in info["streams"]
    ):
        raise ValueError("Expected 1280x720 with a mixed audio track")
    pts = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(video),
            ]
        )
    )["frames"]
    if len(pts) < 2 or any(
        abs(float(f["best_effort_timestamp_time"]) - i / 24) > 0.001 for i, f in enumerate(pts)
    ):
        raise ValueError("Expected 24 fps CFR video starting at zero")
    # WeMM consumes the original container, while the other models receive a PCM mix.
    # Reject large offsets instead of silently padding away a source alignment error.
    audio = next(x for x in info["streams"] if x["codec_type"] == "audio")
    if (
        abs(float(audio.get("start_time", 0))) > 1 / 24
        or abs(float(audio["duration"]) - len(pts) / 24) > 1 / 24
    ):
        raise ValueError("Audio and video must start together and agree in length within one frame")
    return len(pts)


def anchors(path, n):
    result = {}
    with np.load(path, allow_pickle=False) as data:
        if list(data["shape"]) != [n, 720, 1280]:
            raise ValueError("Mask clock or image size mismatch")
        for p in PEOPLE:
            mask = data[p[-1]]
            if mask.dtype != np.uint8 or mask.shape != (n, 720, 160):
                raise ValueError("Expected uint8 np.packbits masks with bitorder='big'")
            valid = np.flatnonzero(mask.any(axis=(1, 2)))
            if not len(valid):
                raise ValueError(f"Empty track {p}")
            idx = int(valid[0])
            y, x = np.where(np.unpackbits(mask[idx], axis=-1, bitorder="big"))
            result[p] = dict(
                frame=idx, bbox_xyxy=[int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]
            )
    return result


def prepare(manifest):
    rows = []
    seen = set()
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sid = r["source_id"]
        if sid in seen or not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*", sid):
            raise ValueError("Bad or repeated source_id")
        seen.add(sid)
        video = manifest.parent / r["video"]
        masks = manifest.parent / r["masks"]
        n = probe(video)
        fields = {k: r[k] for k in ("source_group", "split", "erased_manifest_id") if k in r}
        rows.append(
            (
                dict(
                    source_id=sid,
                    num_frames=n,
                    anchors=anchors(masks, n),
                    video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                    masks_sha256=hashlib.sha256(masks.read_bytes()).hexdigest(),
                    **fields,
                ),
                video,
                masks,
            )
        )
    if not rows:
        raise ValueError("Empty manifest")
    descriptor = "".join(json.dumps(x[0], sort_keys=True) + "\n" for x in rows)
    jobfile = ROOT / "jobs.jsonl"
    if jobfile.exists() and jobfile.read_text() != descriptor:
        raise ValueError("Inputs changed. Choose a new PARTNER_RUN to avoid stale model outputs.")
    for r, video, masks in rows:
        out = ROOT / "work" / r["source_id"]
        out.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(video, out / "watch.mp4")
        shutil.copyfile(masks, out / "person_masks.npz")
        audio_filter = "aresample=48000:async=1:first_pts=0,apad,atrim=end_sample=" + str(
            r["num_frames"] * 2000
        )
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video),
                "-map",
                "0:a:0",
                "-af",
                audio_filter,
                "-c:a",
                "pcm_s16le",
                str(out / "mix.wav"),
            ],
            check=True,
        )
    jobfile.write_text(descriptor)
    print("Prepared", len(rows), "clip(s) in", ROOT)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    prepare(p.parse_args().manifest)
