"""Post-evaluation disagreement review on silent, paired head crops. No annotation changes."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

from shared import PEOPLE, ROOT, jobs, opts, read, save


def inputs():
    audit = read(ROOT / "triage.json")
    for j in jobs(opts()):
        conflicts = audit[j["case"]]["conflicts"]
        if conflicts:
            yield j, conflicts


def crop(j, spans):
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    out = ROOT / "work" / j["id"]
    head = ROOT / "review" / "media" / (j["case"] + "H.mp4")
    head.parent.mkdir(exist_ok=True, parents=True)
    # Follow the centre of the uppermost part of each silhouette. Keep native pixels.
    with np.load(j["masks"]) as z:
        masks = {p: z[p[-1]] for p in PEOPLE}
        n, h, w = z["shape"]
    centres = []
    size = 352
    for k in range(n):
        pair = []
        for p in PEOPLE:
            m = np.unpackbits(masks[p][k], axis=-1, count=w, bitorder="big")
            y = np.flatnonzero(m.any(1))
            if not len(y):
                pair.append(None)
                continue
            top = int(y[0])
            xs = np.nonzero(m[top : top + 100])[1]
            x = int(np.median(xs))
            pair.append([np.clip(x - size // 2, 0, w - size), np.clip(top - 18, 0, h - size)])
        centres.append(pair)
    cap = cv2.VideoCapture(j["source"]["clip_path"])
    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "704x352",
            "-r",
            "24",
            "-i",
            "-",
            "-i",
            j["video"],
            "-map",
            "0:v",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(head),
        ],
        stdin=subprocess.PIPE,
    )
    for k in range(n):
        ok, img = cap.read()
        if not ok:
            raise IOError("Incomplete source")
        panels = []
        for person in range(len(PEOPLE)):
            if centres[k][person] is None:
                panels.append(np.zeros((size, size, 3), dtype=img.dtype))
                continue
            points = [q[person] for q in centres[max(0, k - 3) : k + 4] if q[person] is not None]
            x, y = np.median(points, axis=0).astype(int)
            panels.append(img[y : y + size, x : x + size])
        pair_img = np.hstack(panels)
        enc.stdin.write(pair_img.tobytes())
    cap.release()
    enc.stdin.close()
    if enc.wait():
        raise IOError(head)
    for i, s in enumerate(spans):
        # Omit both soundtrack and all model / editorial attributions.
        path = out / f"silent_{i}.mp4"
        a, b = s["start"], s["end"]
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                str(max(0, a - 0.04)),
                "-i",
                str(head),
                "-to",
                str(b - a + 0.08),
                "-an",
                "-vf",
                "fps=24",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-threads",
                "3",
                str(path),
            ],
            check=True,
        )
    print(j["case"], len(spans), "disagreements")


def decide(task):
    from qwen4 import infer

    j, i, s = task
    dst = ROOT / "adjudication" / f"{j['id']}_{i}.json"
    if dst.exists():
        return
    prompt = """Inspect this short SILENT video with two synchronized close-ups. The LEFT panel always shows PersonA. The RIGHT panel always shows PersonB. A transcribed stretch of speech occupies this interval, but the speaker could be off camera. Which mouth visibly articulates syllables? Compare lips and jaw movements from frame to frame. Ignore camera/crop drift, a static open mouth, head shakes, smiles and blinks. One face may be turned away. Never infer speech from a hidden mouth. Return ONLY compact JSON with keys speaker (PersonA, PersonB, both, or unknown), PersonA and PersonB (one short English observation about each person's lip motion or lack of visibility). If no clear articulation, output unknown."""
    video = ROOT / "work" / j["id"] / f"silent_{i}.mp4"
    r = infer(dict(j, video=str(video)), prompt, 24, 1800)
    r.update(start=s["start"], end=s["end"])
    save(dst, r)
    print(j["case"], i, r["result"].get("speaker"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["crop", "infer"])
    arg = parser.parse_args()
    with ThreadPoolExecutor(4) as pool:
        if arg.stage == "crop":
            list(pool.map(lambda a: crop(*a), inputs()))
        else:
            list(pool.map(decide, [(j, i, s) for j, spans in inputs() for i, s in enumerate(spans)]))
