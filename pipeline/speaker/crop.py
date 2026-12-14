"""Find faces inside the delivered tracks before comparing coarse and face-centred crops."""

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from inputs import ASSETS, PEOPLE, features, file, samples, save
from scipy.ndimage import median_filter

cv2.setNumThreads(1)


def match(dets, m):
    if dets is None:
        return None
    h, w = m.shape
    winner = None
    for det in dets:
        x, y, bw, bh, *pts = det[:-1] * 2
        xy = np.array(pts).reshape(5, 2)
        included = m[xy[:, 1].astype(int).clip(0, h - 1), xy[:, 0].astype(int).clip(0, w - 1)].mean()
        if included < 0.6 or min(bw, bh) < 25:
            continue
        score = float(included * det[-1])
        if not winner or score > winner[-1]:
            winner = [float(x + bw / 2), float(y + bh / 2), float(max(bw, bh)), score]
    return winner


def smooth(vals, n):
    idx = np.array([k for k, d in enumerate(vals) if d is not None], dtype=int)
    if not len(idx):
        return np.zeros((n, 3)), np.zeros(n, dtype=bool)
    arr = np.array([vals[k][:3] for k in idx])
    centers = np.stack([np.interp(np.arange(n), idx, col) for col in arr.T], axis=1)
    valid = np.abs(idx[None, :] - np.arange(n)[:, None]).min(1) <= 3
    return median_filter(centers, (7, 1), mode="nearest"), valid


def roi(gray, x, y, side):
    fac = 112 / side
    transform = np.array([[fac, 0, 56 - x * fac], [0, fac, 56 - y * fac]], dtype="f")
    return cv2.warpAffine(gray, transform, (112, 112), flags=cv2.INTER_LINEAR, borderValue=110)


def measure(j):
    if features(j).exists() and file(j, "boxes").exists():
        return
    t = time.monotonic()
    detector = cv2.FaceDetectorYN.create(str(ASSETS / "yunet.onnx"), "", (640, 360), 0.65, 0.30)
    with np.load(j["masks"]) as z:
        masks = {p: z[p[-1]] for p in PEOPLE}
        n, h, w = map(int, z["shape"])
    assert n == j["N"] and (w, h) == (1280, 720)
    raw = {p: [] for p in PEOPLE}
    rough = {p: [] for p in PEOPLE}
    cap = cv2.VideoCapture(j["source"]["clip_path"])
    grays = []
    for k in range(n):
        ok, img = cap.read()
        if not ok:
            raise IOError(j["case"])
        grays.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        _, dets = detector.detect(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA))
        for p in PEOPLE:
            m = np.unpackbits(masks[p][k], axis=-1, count=w, bitorder="big")
            raw[p].append(match(dets, m))
            rows = np.flatnonzero(m.any(1))
            if not len(rows):
                rough[p].append(None)
                continue
            top = int(rows[0])
            xs = np.nonzero(m[top : top + 100])[1]
            rough[p].append(
                [
                    float(np.clip(np.median(xs), 176, w - 176)),
                    float(np.clip(top + 158, 176, h - 176)),
                    352.0,
                ]
            )
    cap.release()
    coords = {}
    frames = np.zeros((2, 2, n, 112, 112), np.uint8)
    for i, p in enumerate(PEOPLE):
        face, valid = smooth(raw[p], n)
        head, hvalid = smooth(rough[p], n)
        coords[p] = []
        for k, gray in enumerate(grays):
            x, y, size = head[k]
            if hvalid[k]:
                frames[0, i, k] = roi(gray, x, y, size)
            if valid[k]:
                x, y, size = face[k]
                # LR-ASD first pads the face then takes the central half of that image.
                frames[1, i, k] = roi(gray, x, y + 0.2 * size, 0.70 * size)
                coords[p].append(
                    [
                        int(round(x)),
                        int(round(y + 0.20 * size)),
                        int(round(0.70 * size)),
                        raw[p][k] is not None,
                    ]
                )
            else:
                frames[1, i, k] = 110
                coords[p].append(None)
    features(j).parent.mkdir(parents=True, exist_ok=True)
    np.savez(features(j), frames=frames)
    save(
        file(j, "boxes"), dict(coords=coords, seconds=round(time.monotonic() - t, 3), source_id=j["id"])
    )
    print(
        j["case"],
        n,
        [(sum(q is not None for q in raw[p]), sum(q is not None for q in coords[p])) for p in PEOPLE],
        flush=True,
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(measure, samples()))
