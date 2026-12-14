"""Independent Omni words on the mix clock. Short-time band energy is corroboration, not a VAD label."""

import subprocess

import numpy as np
from common import MODELS, loc, pending, save
from scipy.signal import butter, sosfilt
from shared import load, opts


def measure(x):
    high = sosfilt(butter(3, [210, 4000], btype="bandpass", fs=16000, output="sos"), x)
    rms = 10 * np.log10(1e-9 + np.mean(high[: len(high) // 320 * 320].reshape(-1, 320) ** 2, axis=1))
    smooth = np.convolve(np.pad(rms, (1, 1), mode="edge"), np.ones(3) / 3, mode="valid")
    floor = np.percentile(smooth, 14)
    threshold = max(floor + 5, np.percentile(smooth, 93) - 21)
    mask = np.flatnonzero(smooth > threshold)
    bursts = []
    for section in np.split(mask, np.flatnonzero(np.diff(mask) > 11) + 1):
        if len(section) < 4:
            continue
        i = int(section[0])
        k = int(section[-1]) + 1
        peak = float(np.max(smooth[i:k]))
        idx = np.flatnonzero(smooth[i:k] > max(threshold, peak - 14))
        bursts.append(
            [round(i * 0.02, 2), round(k * 0.02, 2), round((i + idx[-1] + 1) * 0.02, 2), round(peak)]
        )
    return bursts, [round(x, 1) for x in rms.tolist()]


def run():
    import torch
    from qwen_asr import Qwen3ForcedAligner

    opt = opts("tuned")
    todo = pending(opt, "align")
    if not todo:
        return
    model = Qwen3ForcedAligner.from_pretrained(
        str(MODELS / "Qwen3-ForcedAligner-0.6B"), dtype=torch.bfloat16, device_map="cuda:0"
    )
    for j in todo:
        turns = load(j, "omni_audio")["result"]["turns"]
        x = np.frombuffer(
            subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-i",
                    j["audio"],
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-f",
                    "f32le",
                    "-",
                ]
            ),
            np.float32,
        ).copy()
        text = " ".join(s[1] for s in turns)
        words = []
        if text.strip():
            result = model.align(audio=(x, 16000), text=text, language="English")[0]
            words = [[float(v.start_time), float(v.end_time), v.text] for v in result.items]
        bursts, rms = measure(x)
        save(
            loc(opt, "align", j),
            dict(source_id=j["id"], case=j["case"], words=words, bursts=bursts, rms_db=rms),
        )
        print(j["case"], len(words), len(bursts), flush=True)


if __name__ == "__main__":
    run()
