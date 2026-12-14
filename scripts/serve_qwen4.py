"""Launch the Qwen4 endpoint used for visual and text reconciliation."""

import argparse
import json
import os
import sys
from pathlib import Path


def command(config, path, port):
    multimodal = {
        "video_preprocessing_device": "cpu",
        "video": {
            "fps": config["video_fps"],
            "max_frames": 1000000,
            "min_frames": 4,
            "min_pixels": config["video_shortest_edge"],
            "max_pixels": 921600,
            # SGLang's Qwen sampler multiplies total_pixels/nframes by temporal
            # factor 2. Halve it to match HF size.longest_edge (224 Ki video tokens).
            "total_pixels": config["video_longest_edge"] // 2,
            "size": {
                "longest_edge": config["video_longest_edge"],
                "shortest_edge": config["video_shortest_edge"],
            },
        },
    }
    return [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(path),
        "--served-model-name",
        config["model"],
        "--trust-remote-code",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tp-size",
        "1",
        "--context-length",
        str(config["context_length"]),
        "--mem-fraction-static",
        "0.85",
        "--max-running-requests",
        str(config["concurrency"]),
        "--chunked-prefill-size",
        "8192",
        "--cuda-graph-max-bs-decode",
        str(max(4, config["concurrency"])),
        "--reasoning-parser",
        "qwen4",
        "--qsa-indexer-dtype",
        "fp8_e4m3",
        "--ple-offload-embedding",
        "--linear-attn-prefill-backend",
        "flashinfer",
        "--linear-attn-decode-backend",
        "flashinfer",
        # FlashInfer 0.7.4's MTP verify kernel requires float32 state (also the
        # checkpoint's native default); BF16 weights/activations are unchanged.
        "--mamba-ssm-dtype",
        "float32",
        "--speculative-algorithm",
        "NEXTN",
        "--speculative-num-steps",
        "3",
        "--speculative-eagle-topk",
        "1",
        "--speculative-num-draft-tokens",
        "4",
        "--mm-processor-worker-num",
        "2",
        "--enable-token-space-processor",
        "--mm-process-config",
        json.dumps(multimodal, separators=(",", ":")),
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--port", type=int, default=18741)
    p.add_argument("--gpu", default="1")
    p.add_argument("--print-only", action="store_true")
    args = p.parse_args()
    config = dict(
        model="Qwen/Qwen4-35B-A3B",
        concurrency=8,
        context_length=1048576,
        video_fps=2,
        video_shortest_edge=4096,
        video_longest_edge=469762048,
    )
    cmd = command(config, args.model.resolve(), args.port)
    if args.print_only:
        print(json.dumps(cmd))
        sys.exit(0)
    if not (args.model / "config.json").is_file():
        p.error("Pass a local Qwen4-35B-A3B checkpoint directory.")
    os.environ.update(
        CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS="8", TOKENIZERS_PARALLELISM="false"
    )
    # Prefer the CUDA toolkit paired with this interpreter, if provided.
    local = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages/nvidia/cu13"
    )
    if (local / "bin/nvcc").exists():
        os.environ["CUDA_HOME"] = str(local)
        os.environ["PATH"] = str(local / "bin") + os.pathsep + os.environ["PATH"]
        os.environ["LD_LIBRARY_PATH"] = (
            str(local / "lib") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
        )
    os.execv(cmd[0], cmd)
