"""Batched Qwen3-Omni Thinker with aligned, explicit frame and waveform inputs."""

import os
import subprocess
import time

from common import MODELS, args, loc, parse, pending, read, save
from prompts import acoustic


def run(opt, audio_only=False):
    name = "omni_audio" if audio_only else "omni"
    todo = pending(opt, name)
    if not todo:
        return
    import numpy as np
    from transformers import Qwen3OmniMoeProcessor
    from vllm import LLM, SamplingParams

    path = os.environ.get("CAPTION_OMNI", str(MODELS / "Qwen3-Omni-30B-A3B-Instruct"))
    proc = Qwen3OmniMoeProcessor.from_pretrained(path)
    llm = LLM(
        model=path,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        seed=42,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 0, "audio": 1, "video": 1},
        max_model_len=16384,
        max_num_seqs=5,
        gpu_memory_utilization=0.78,
    )
    for i in range(0, len(todo), 5):
        batch = todo[i : i + 5]
        start = time.monotonic()
        inputs = []
        for j in batch:
            if audio_only:
                prompt = """Transcribe the audio faithfully in English. Separate each speaker turn and retain very short replies. Identify the voices by their sound alone. Do not invent names or complete a truncated phrase. Output ONLY a JSON object. The key turns contains a list of pairs [voice ID, exact spoken words] in order. Use Voice1, Voice2, Voice3 in order of first occurrence, reuse an ID for the same speaker. The key voices maps each voice ID to audible gender, pitch and timbre. The key sounds contains short descriptions of audible background and non-speech sounds. No timestamps."""
                media = dict(type="audio", audio=j["audio"])
            else:
                vis = read(loc(opt, "qwen4", j))["result"]
                prompt = acoustic(j, {k: vis[k]["appearance"] for k in ("PersonA", "PersonB")})
                media = dict(type="video", video=j["video"])
            msgs = [dict(role="user", content=[media, dict(type="text", text=prompt)])]
            raw = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

            def decode(path, params):
                return subprocess.check_output(
                    ["ffmpeg", "-v", "error", "-threads", "2", "-nostdin", "-i", path] + params + ["-"]
                )

            if not audio_only:
                video = (
                    np.frombuffer(
                        decode(
                            j["video"],
                            [
                                "-an",
                                "-vf",
                                "fps=4,scale=640:360",
                                "-pix_fmt",
                                "rgb24",
                                "-f",
                                "rawvideo",
                            ],
                        ),
                        np.uint8,
                    )
                    .reshape(-1, 360, 640, 3)
                    .copy()
                )
            audio = np.frombuffer(
                decode(j["audio"], ["-ac", "1", "-ar", "16000", "-f", "f32le"]), np.float32
            ).copy()
            if audio_only:
                inputs.append(dict(prompt=raw, multi_modal_data={"audio": [audio]}))
                continue
            inputs.append(
                dict(
                    prompt=raw,
                    multi_modal_data={"video": [video], "audio": [audio]},
                    mm_processor_kwargs={
                        "use_audio_in_video": True,
                        "fps": 4,
                        "do_sample_frames": False,
                    },
                )
            )
        answers = llm.generate(
            inputs,
            sampling_params=SamplingParams(temperature=0, repetition_penalty=1.07, max_tokens=1024),
        )
        duration = round(time.monotonic() - start, 3)
        for j, inp, out in zip(batch, inputs, answers):
            text = out.outputs[0].text
            r = dict(
                source_id=j["id"],
                case=j["case"],
                model=path,
                backend="vllm",
                batch_seconds=duration,
                requested_fps=None if audio_only else 4,
                input_tokens=len(out.prompt_token_ids),
                output_tokens=len(out.outputs[0].token_ids),
                answer=text,
                prompt=inp["prompt"],
            )
            try:
                r["result"] = parse(text)
            except ValueError:
                save(loc(opt, name + "_invalid", j), r)
                raise ValueError("Invalid Omni output for " + j["case"])
            save(loc(opt, name, j), r)
            print(j["case"], duration, r["output_tokens"], flush=True)


if __name__ == "__main__":
    import sys

    flag = "--audio-only"
    audio_only = flag in sys.argv
    if audio_only:
        sys.argv.remove(flag)
    run(args(), audio_only)
