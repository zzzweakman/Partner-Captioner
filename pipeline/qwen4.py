"""Use the existing local Qwen4 visual service. Retain only the answer and usage."""

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from common import args, loc, parse, pending, save
from prompts import visual

URL = os.environ.get("CAPTION_QWEN4", "http://127.0.0.1:18741/v1")


def infer(j, prompt, fps=4, budget=8192):
    try:
        return request(j, prompt, fps, budget)
    except (ValueError, IndexError):
        return request(
            j, prompt + "\nUse compact valid JSON only. Check commas and escaped quotes.", fps, budget
        )


def request(j, prompt, fps, budget):
    content = [
        {"type": "video_url", "video_url": {"url": j["video"], "fps": fps, "max_frames": 128}},
        {"type": "text", "text": prompt},
    ]
    if fps == 0:
        content = content[1:]
    body = dict(
        model="Qwen/Qwen4-35B-A3B",
        messages=[dict(role="user", content=content)],
        temperature=0.15,
        seed=42,
        top_p=0.95,
        reasoning_effort="medium",
        max_tokens=budget,
        chat_template_kwargs={"reasoning_effort": "medium"},
    )
    if not fps:
        body.pop("reasoning_effort")
        body.update(
            temperature=0.1, chat_template_kwargs=dict(reasoning_effort="off", enable_thinking=False)
        )
    req = urllib.request.Request(
        URL + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=1200) as f:
            r = json.load(f)
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read().decode()[:1000]) from e
    choice = r["choices"][0]
    text = choice["message"].get("content") or ""
    if choice["finish_reason"] != "stop":
        raise ValueError("truncated " + j["case"])
    return dict(
        source_id=j["id"],
        case=j["case"],
        model=body["model"],
        fps=fps,
        prompt=prompt,
        temperature=body["temperature"],
        effort=body["chat_template_kwargs"]["reasoning_effort"],
        result=parse(text),
        usage=r.get("usage"),
        seconds=round(time.monotonic() - t, 3),
    )


def apply(opt, stage, fn):
    def generate(j):
        r = fn(j)
        save(loc(opt, stage, j), r)
        print(stage, j["case"], r["seconds"], r.get("usage", {}).get("completion_tokens"), flush=True)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(generate, pending(opt, stage)))


if __name__ == "__main__":
    apply(args(), "qwen4", lambda j: infer(j, visual(j)))
