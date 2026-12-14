"""One forward generation per model and source using stage-specific environments."""

import sys
import time

from common import MODELS, args, loc, parse, pending, read, save
from prompts import acoustic, visual

FPS = 4


def load_engine(name):
    import torch
    from transformers import AutoModel, AutoProcessor

    if name == "keye":
        from keye_vl_utils import process_vision_info

        path = str(MODELS / "Keye_VL_1_5_8B")
        processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        model = AutoModel.from_pretrained(
            path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="cuda:0",
        ).eval()
        model.lm_head.register_forward_pre_hook(lambda _, xs: (xs[0][:, -1:, :],))

        def prepare(j, prompt):
            messages = [
                dict(
                    role="user",
                    content=[
                        dict(type="video", video=j["video"], fps=FPS, max_frames=64, max_pixels=245760),
                        dict(type="text", text=prompt + " /no_think"),
                    ],
                )
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            imgs, vids, kw = process_vision_info(messages)
            return processor(
                text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt", **kw
            )
    elif name == "wemm":
        from transformers import AutoModelForImageTextToText

        path = str(MODELS / "WeMM-Video-35BA3B")
        processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            path, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda:0"
        ).eval()

        def prepare(j, prompt):
            msg = [
                dict(
                    role="user",
                    content=[
                        dict(
                            type="video_audio",
                            video=j["video"],
                            fps=FPS,
                            max_frames=64,
                            total_pixels=12582912,
                        ),
                        dict(type="text", text=prompt),
                    ],
                )
            ]
            return processor.apply_chat_template(
                msg,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
                enable_thinking=False,
            )
    else:
        raise ValueError(name)

    @torch.inference_mode()
    def infer(j, prompt):
        t = time.monotonic()
        inputs = prepare(j, prompt).to(model.device)
        if name == "wemm":
            inputs = inputs.to(model.dtype)
        tok = inputs["input_ids"].shape[1]
        print("prefill", j["case"], tok, list(inputs.keys()), flush=True)
        out = model.generate(**inputs, do_sample=False, max_new_tokens=1500)
        text = processor.tokenizer.decode(out[0, tok:], skip_special_tokens=True)
        return dict(
            source_id=j["id"],
            case=j["case"],
            model=path,
            requested_fps=FPS,
            input_tokens=tok,
            output_tokens=out.shape[1] - tok,
            seconds=round(time.monotonic() - t, 3),
            prompt=prompt,
            answer=text,
        )

    return infer


def run(opt, name):
    work = pending(opt, name)
    if not work:
        return
    engine = load_engine(name)
    failed = []
    for j in work:
        prompt = (
            visual(j)
            if name == "keye"
            else acoustic(
                j,
                {
                    p: read(loc(opt, "qwen4", j))["result"][p]["appearance"]
                    for p in ("PersonA", "PersonB")
                },
                read(loc(opt, "asr", j)),
            )
        )
        rec = engine(j, prompt)
        try:
            rec["result"] = parse(rec["answer"])
        except (ValueError, IndexError):
            save(loc(opt, name + "_invalid", j), rec)
            failed.append(j["id"])
            continue
        save(loc(opt, name, j), rec)
        print(name, j["case"], rec["seconds"], rec["output_tokens"], flush=True)
    if failed:
        raise ValueError("not JSON: " + str(failed))


if __name__ == "__main__":
    name = sys.argv.pop(1)
    run(args(), name)
