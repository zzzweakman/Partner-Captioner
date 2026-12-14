"""Transcribe the original stereo mix once and align words on the clip clock."""

import subprocess
import time

from common import MODELS, args, loc, pending, save


def run(opt):
    work = pending(opt, "asr")
    if not work:
        return
    import numpy as np
    import torch
    from qwen_asr import Qwen3ASRModel

    model = Qwen3ASRModel.from_pretrained(
        str(MODELS / "Qwen3-ASR-1.7B"),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_inference_batch_size=4,
        max_new_tokens=512,
        forced_aligner=str(MODELS / "Qwen3-ForcedAligner-0.6B"),
        forced_aligner_kwargs={"dtype": torch.bfloat16, "device_map": "cuda:0"},
    )
    for j in work:
        t = time.monotonic()
        data = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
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
        )
        x = np.frombuffer(data, dtype=np.float32).copy()
        if abs(len(x) / 16000 - j["dur"]) > 0.05:
            raise ValueError("mix and clip clocks differ")
        result = model.transcribe(audio=(x, 16000), language=None, return_time_stamps=True)[0]
        words = [
            [round(float(w.start_time), 3), round(float(w.end_time), 3), w.text]
            for w in (result.time_stamps or [])
        ]
        save(
            loc(opt, "asr", j),
            dict(
                source_id=j["id"],
                case=j["case"],
                language=result.language,
                model="Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B",
                text=result.text,
                words=words,
                seconds=round(time.monotonic() - t, 3),
            ),
        )
        print(j["case"], result.language, result.text, len(words), flush=True)


if __name__ == "__main__":
    run(args())
