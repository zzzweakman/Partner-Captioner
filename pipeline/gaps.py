"""Screen inter-phrase sounds on the waveform. Unconfirmed clips stay in review."""

import os
import subprocess

from common import MODELS
from shared import jobs, load, loc, opts, save


def run():
    import numpy as np
    from transformers import Qwen3OmniMoeProcessor
    from vllm import LLM, SamplingParams

    todo = list(jobs(opts()))
    if all(loc(opts("tuned"), "gaps", j).exists() for j in todo):
        return
    path = os.environ.get("CAPTION_OMNI", str(MODELS / "Qwen3-Omni-30B-A3B-Instruct"))
    proc = Qwen3OmniMoeProcessor.from_pretrained(path)
    q = """Which sound is most clearly audible? Output just ONE label from [breathing, sniff, sigh, laugh, cough, speech, music, noise, silence]. Only label a human sound if distinctly audible. Ignore tiny cut-off words at the edges. Return silence or noise if uncertain."""
    msg = proc.apply_chat_template(
        [dict(role="user", content=[dict(type="audio", audio="segment"), dict(type="text", text=q)])],
        tokenize=False,
        add_generation_prompt=True,
    )
    items = []
    records = {}
    keys = []
    for j in todo:
        raw = load(j, "acoustic")
        records[j["id"]] = []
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
        )
        for a, b, _ in raw["gaps"]:
            if b - a < 0.4:
                continue
            s = x[round((a + 0.03) * 16000) : round((b - 0.03) * 16000)].copy()
            if len(s) < 16000:
                s = np.pad(s, (int((16000 - len(s)) / 2), 16000 - len(s) - int((16000 - len(s)) / 2)))
            items.append(dict(prompt=msg, multi_modal_data={"audio": [s]}))
            keys.append((j["id"], a, b))
    if items:
        engine = LLM(
            model=path,
            trust_remote_code=True,
            dtype="bfloat16",
            tensor_parallel_size=1,
            seed=42,
            enforce_eager=True,
            limit_mm_per_prompt=dict(image=0, audio=1, video=1),
            max_model_len=16384,
            max_num_seqs=5,
            gpu_memory_utilization=0.78,
        )
        ans = engine.generate(items, sampling_params=SamplingParams(temperature=0, max_tokens=6))
        for (sid, a, b), result in zip(keys, ans):
            records[sid].append([a, b, result.outputs[0].text.strip().lower().strip(" .")])
    for j in todo:
        save(
            loc(opts("tuned"), "gaps", j),
            dict(source_id=j["id"], case=j["case"], prompt=q, labels=records[j["id"]]),
        )


if __name__ == "__main__":
    run()
