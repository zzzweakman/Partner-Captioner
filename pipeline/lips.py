"""Frame-resolved mouth and head observations. Missing detections stay null."""

import time

from common import MODELS, PEOPLE, args, loc, pending, save


def run(opt):
    todo = pending(opt, "lips")
    if not todo:
        return
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODELS / "mediapipe/face_landmarker.task")
        ),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=2,
        min_face_detection_confidence=0.4,
        min_face_presence_confidence=0.4,
    )
    with vision.FaceLandmarker.create_from_options(options) as detector:
        for j in todo:
            t = time.monotonic()
            record = {
                "case": j["case"],
                "source_id": j["id"],
                "fps": j["fps"],
                "model": "MediaPipe FaceLandmarker",
                "features": ["lip_gap_per_eye_span", "nose_offset_per_eye_span", "nose_y"],
                **{p: [] for p in PEOPLE},
            }
            with np.load(j["masks"]) as z:
                masks = {p: z[p[-1]] for p in PEOPLE}
                height, width = z["shape"][1:]
            cap = cv2.VideoCapture(j["source"]["clip_path"])
            for k in range(j["N"]):
                ok, img = cap.read()
                if not ok:
                    raise ValueError("missing frame")
                for p in PEOPLE:
                    mask = np.unpackbits(masks[p][k], axis=-1, count=width, bitorder="big")
                    rows = np.flatnonzero(mask.any(1))
                    cols = np.flatnonzero(mask.any(0))
                    best = None
                    if len(cols):
                        y0 = max(0, rows.min() - 28)
                        y1 = min(height, rows.min() + max(180, int(len(rows) * 0.7)) + 30)
                        x0 = max(0, cols.min() - 28)
                        x1 = min(width, cols.max() + 29)
                        rgb = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
                        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                        score = 0
                        for face in result.face_landmarks:
                            v = np.array([[q.x * (x1 - x0) + x0, q.y * (y1 - y0) + y0] for q in face])
                            onmask = mask[
                                np.clip(v[:, 1].astype(int), 0, height - 1),
                                np.clip(v[:, 0].astype(int), 0, width - 1),
                            ].mean()
                            if onmask < 0.6 or onmask <= score:
                                continue
                            span = np.linalg.norm(v[33] - v[263])
                            if span < 12:
                                continue
                            score = onmask
                            best = [
                                round(float(a), 4)
                                for a in (
                                    np.linalg.norm(v[13] - v[14]) / span,
                                    (v[1, 0] - (v[33, 0] + v[263, 0]) * 0.5) / span,
                                    v[1, 1] / height,
                                )
                            ]
                    record[p].append(best)
            cap.release()
            record["seconds"] = round(time.monotonic() - t, 3)
            save(loc(opt, "lips", j), record)
            print(
                j["case"],
                record["seconds"],
                *[sum(v is not None for v in record[p]) for p in PEOPLE],
                flush=True,
            )


if __name__ == "__main__":
    run(args())
