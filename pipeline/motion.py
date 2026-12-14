"""Give the judge motion landmarks, not hard cuts. Pool ViT-L patch tokens inside each person's mask."""

import subprocess
import time

from common import MODELS, PEOPLE, args, loc, pending, save


def peaks(times, values, separation=0.85, limit=5):
    # A large change attracts a proposal, but gaze/meaning must still be reviewed on RGB.
    local = [k for k in range(1, len(values) - 1) if values[k - 1] <= values[k] > values[k + 1]]
    keep = []
    for k in sorted(local, key=lambda i: -values[i]):
        if all(abs(times[k] - times[i]) >= separation for i in keep):
            keep.append(k)
            if len(keep) == limit:
                break
    return [times[k] for k in keep]


def run(opt):
    needed = pending(opt, "motion")
    if not needed:
        return
    import numpy as np
    import torch
    from torch.nn.functional import cosine_similarity, interpolate
    from transformers import AutoModel

    path = MODELS / "vjepa2-vitl-fpc64-256"
    model = AutoModel.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0").eval()
    for j in needed:
        t = time.monotonic()
        num = 64
        ix = np.minimum(((np.arange(num) + 0.5) * j["N"] / num).astype(int), j["N"] - 1)
        src = j["source"]
        w, h = src["width"], src["height"]
        data = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-threads",
                "2",
                "-i",
                src["clip_path"],
                "-an",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ]
        )
        frames = np.frombuffer(data, dtype=np.uint8).reshape(j["N"], h, w, 3)[ix]
        frames = torch.as_tensor(frames, device="cuda").permute(0, 3, 1, 2)
        record = {
            "case": j["case"],
            "source_id": j["id"],
            "model": path.name,
            "sampled_frames": ix.tolist(),
        }
        with np.load(j["masks"]) as pack, torch.inference_mode():
            assert list(pack["shape"]) == [j["N"], h, w]
            for p in PEOPLE:
                masks = np.unpackbits(pack[p[-1]][ix], axis=-1, count=w, bitorder="big")
                y, x = np.where(masks.any(axis=0))
                if not len(x):
                    raise ValueError("missing mask " + p)
                # A fixed crop per track retains head and hand translations.
                x0, x1 = max(0, x.min() - 16), min(w, x.max() + 17)
                y0, y1 = max(0, y.min() - 16), min(h, y.max() + 17)
                part = frames[:, :, y0:y1, x0:x1].float() / 255
                m = torch.tensor(masks[:, None, y0:y1, x0:x1], device="cuda", dtype=torch.float32)
                pixels = interpolate(
                    part, (256, 256), mode="bilinear", align_corners=False, antialias=True
                )
                mean = pixels.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
                std = pixels.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
                enc = model.get_vision_features(((pixels - mean) / std).bfloat16().unsqueeze(0))
                tokens = enc.reshape(32, 256, -1).float()
                weight = interpolate(m, (16, 16), mode="area").reshape(32, 2, 256, 1).mean(1)
                vec = (tokens * weight).sum(1) / weight.sum(1).clamp_min(1)
                diff = (1 - cosine_similarity(vec[:-1], vec[1:])).tolist()
                times = [
                    round(float((ix[k * 2 - 1] + ix[k * 2] + 1) / 2 / j["fps"]), 3)
                    for k in range(1, 32)
                ]
                record[p] = {
                    "peaks": peaks(times, diff),
                    "curve": [[s, round(v, 6)] for s, v in zip(times, diff)],
                }
        record["seconds"] = round(time.monotonic() - t, 3)
        save(loc(opt, "motion", j), record)
        print(j["case"], *[record[p]["peaks"] for p in PEOPLE], flush=True)


if __name__ == "__main__":
    run(args())
