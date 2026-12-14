"""Recheck ASR gaps, record pitch and energy cues; never promote gap text automatically."""

import subprocess
import time

from common import MODELS, args, loc, pending, read, save


def run(opt):
    todo = pending(opt, "acoustic")
    if not todo:
        return
    import librosa
    import numpy as np
    import torch
    from qwen_asr import Qwen3ASRModel

    model = Qwen3ASRModel.from_pretrained(
        str(MODELS / "Qwen3-ASR-1.7B"),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_inference_batch_size=4,
        max_new_tokens=36,
    )
    for j in todo:
        t = time.monotonic()
        x = np.frombuffer(
            subprocess.check_output(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    j["audio"],
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "f32le",
                    "-",
                ]
            ),
            np.float32,
        ).copy()
        words = read(loc(opt, "asr", j))["words"]
        bounds = [(0, 0, "")] + words + [(j["dur"], j["dur"], "")]
        spans = [(a[1], b[0]) for a, b in zip(bounds, bounds[1:]) if b[0] - a[1] >= 0.4]
        gaps = []
        if spans:
            audio = [(x[round(a * 16000) : round(b * 16000)], 16000) for a, b in spans]
            for (a, b), v in zip(
                spans, model.transcribe(audio=audio, language="English", return_time_stamps=False)
            ):
                gaps.append([a, b, v.text])
        # pYIN sees the full mix. Pitch alone cannot identify a person.
        hz, _, _ = librosa.pyin(x, fmin=65, fmax=400, sr=16000, frame_length=1024, hop_length=320)
        cue = []
        for start in range(0, len(x), 3200):
            window = x[start : start + 3200]
            db = round(10 * np.log10(float(np.mean(window**2)) + 1e-10))
            pitch = hz[start // 320 : start // 320 + 10]
            pitch = pitch[np.isfinite(pitch)]
            cue.append(
                [
                    round(start / 16000, 2),
                    round(float(np.median(pitch))) if len(pitch) >= 3 else None,
                    db,
                ]
            )
        save(
            loc(opt, "acoustic", j),
            dict(
                case=j["case"],
                source_id=j["id"],
                gaps=gaps,
                pitch_energy=cue,
                seconds=round(time.monotonic() - t, 3),
            ),
        )
        print(j["case"], gaps, flush=True)


if __name__ == "__main__":
    run(args())
