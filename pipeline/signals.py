"""Per-person motion from the original masks and RGB. Never reads annotations."""

import json
import wave
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import cv2
import numpy as np
from common import PEOPLE, jobs, save
from common import ROOT as root

cv2.setNumThreads(1)


def measure(j):
    cap = cv2.VideoCapture(j["source"]["clip_path"])
    with np.load(j["masks"]) as z:
        masks = {p: z[p[-1]] for p in PEOPLE}
        n, h, w = z["shape"]
    vectors = {p: [] for p in PEOPLE}
    outlines = {p: [] for p in PEOPLE}
    prev = None
    for k in range(n):
        ok, frame = cap.read()
        if not ok:
            raise ValueError("frame decode failed")
        small = {}
        for p in PEOPLE:
            m = np.unpackbits(masks[p][k], axis=-1, count=w, bitorder="big")[::4, ::4].copy()
            small[p] = m
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            paths = [
                cv2.approxPolyDP(c, 1.25, True).reshape(-1).tolist()
                for c in contours
                if cv2.contourArea(c) > 26
            ]
            outlines[p].append(paths)
        if k == n // 3:
            cv2.imwrite(
                str(root / "review/media" / f"{j['case']}.jpg"),
                cv2.resize(frame, (400, 225), interpolation=cv2.INTER_AREA),
            )
        if k % 3:
            continue
        gray = cv2.cvtColor(
            cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
        )
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 13, 3, 5, 1.2, 0)
            bg = cv2.dilate(np.maximum(*small.values()), np.ones((9, 9), np.uint8)) == 0
            if bg.sum() > 500:
                flow -= np.median(flow[bg], axis=0)
            speed = np.hypot(flow[..., 0], flow[..., 1])
            for p, m in small.items():
                y, x = np.where(m)
                if not len(y):
                    vectors[p].append(0)
                    continue
                vectors[p].append(round(float(np.percentile(speed[y, x], 94)), 3))
        prev = gray
    cap.release()
    with wave.open(j["audio"]) as f:
        samples = (
            np.frombuffer(f.readframes(f.getnframes()), np.int16)
            .reshape(n, 2000, -1)
            .astype(float)
            .mean(axis=2)
        )
    rms = np.sqrt(np.mean(samples**2, axis=1))
    heights = (
        np.clip(np.sqrt(rms / max(1e-9, np.quantile(rms, 0.975))) * 100, 0, 100).astype(int).tolist()
    )
    changes = {}
    for p, raw in vectors.items():
        v = np.convolve(raw, [0.2, 0.6, 0.2], mode="same")
        candidates = [
            i
            for i in range(1, len(v) - 1)
            if v[i - 1] <= v[i] > v[i + 1] and v[i] >= max(0.6, np.median(v) * 1.25)
        ]
        keep = []
        for i in sorted(candidates, key=lambda i: -v[i]):
            if any(abs(i - u[0]) < 5 for u in keep):
                continue
            start = i
            while (
                start > 0 and i - start < 6 and v[start - 1] > 0.32 * v[i] and v[start - 1] <= v[start]
            ):
                start -= 1
            keep.append((i, round(start / 8, 3), round((i + 0.5) / 8, 3), round(v[i], 2)))
            if len(keep) >= 9:
                break
        changes[p] = [q[1:] for q in sorted(keep)]
    data = dict(id=j["id"], case=j["case"], flow8=vectors, bursts=changes)
    save(root / "signals" / (j["id"] + ".json"), data)
    data.update(contours=outlines, wave=heights)
    (root / "work" / j["id"] / "overlay.json").write_text(json.dumps(data, separators=(",", ":")))
    print(j["case"], "done", flush=True)


if __name__ == "__main__":
    (root / "review/media").mkdir(exist_ok=True, parents=True)
    opt = SimpleNamespace(jobs=root / "jobs.jsonl", only=None)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(measure, jobs(opt)))
