# 运行环境

[返回首页](../README.md) · [模型下载脚本](../env/fetch_models.sh) · [实测版本](../env/versions.json) · [样例与结果](results.md)

## 选一条运行路径

| 目的 | 最小准备 |
| --- | --- |
| 复算 15 条样本、重建样例草稿、跑单测 | Python 3.10 或以上，只用标准库 |
| 检查自己的视频和掩码 | Bash、FFmpeg、ffprobe、Python、NumPy |
| 从视频生成新草稿和说话人建议 | 下列模型、5 套 Python 环境、可见的 GPU、curl、FFmpeg 和 ffprobe |

生成样例时使用 Ubuntu 22.04.4、NVIDIA H200（每卡 143771 MiB）、驱动 595.71.05、FFmpeg 4.4.2 和系统 Python 3.10.12。建议独立一张卡常驻 Qwen4，另一张卡串行加载其余模型。Qwen4 服务当时占用约 130 GiB 显存，还会把部分参数放进主机内存。这里记录实测机器配置，未测最低显存。FFmpeg 要支持 libx264 和 AAC，TorchCodec 需要可加载的 FFmpeg 动态库。

## 模型和依赖

| 环境 | 实测 Python | 核心依赖 | 所负责的阶段 |
| --- | --- | --- | --- |
| [speech](../env/speech.txt) | 3.12.16 | PyTorch 2.10.0+cu129、Transformers 4.57.6、Qwen-ASR 0.0.6 | 输入、转写、对齐、口型、光流、说话人复核 |
| [keye](../env/keye.txt) | 3.10.12 | NVIDIA PyTorch 24.04、Transformers 4.52.4、FlashAttention 2.4.2 | Keye 视觉候选 |
| [wemm](../env/wemm.txt) | 3.12.16 | PyTorch 2.10.0+cu129、Transformers 5.2.0、TorchCodec 0.10.0+cu129 | WeMM 声画、V-JEPA 2 运动特征 |
| [omni](../env/omni.txt) | 3.12.13 | vLLM 0.19.0、Transformers 4.57.6 | Qwen3-Omni 纯音频听写和空隙复听 |
| [qwen4](../env/qwen4.lock.txt) | 3.12.16 | PyTorch 2.14.1、Transformers 5.19.0、SGLang 开发版 | 本机视觉和文本复核服务 |

实测用的是已配置好的独立环境。`env/versions.json` 记录关键包版本，`env/*.txt` 给出安装起点。Qwen4 附上当时的完整包列表。新机器从零安装所有 GPU 依赖尚未验证，特别要核对 CUDA、FlashAttention 和 PyTorch 的二进制兼容性。

以下命令在仓库根目录运行。使用已有环境时可直接跳到模型准备和路径配置。

```bash
mkdir -p envs
for name in speech wemm omni qwen4; do
    python3.12 -m venv "envs/$name"
done
envs/speech/bin/python -m pip install -r env/speech.txt -r pipeline/speaker/requirements.txt
envs/wemm/bin/python -m pip install -r env/wemm.txt
envs/wemm/bin/python -m pip install packaging ninja wheel
envs/wemm/bin/python -m pip install --no-build-isolation causal-conv1d==1.7.0
envs/omni/bin/python -m pip install -r env/omni.txt
SGLANG_BUILD_RUST_EXTS=none envs/qwen4/bin/python -m pip install --no-deps -r env/qwen4.lock.txt

# 在预装 NVIDIA PyTorch 24.04 和 flash-attn 2.4.2 的 Python 3.10 环境里执行
python3.10 -m venv --system-site-packages envs/keye
envs/keye/bin/python -m pip install -r env/keye.txt
```

Qwen4 使用 [SGLang b69214f](https://github.com/sgl-project/sglang/tree/b69214f35e86050e9e7663fefb0836c2b630b323) 及 FlashInfer 0.7.4。测试环境的 pip CUDA 工具链把 NVCC、CRT 和 NVVM 固定为 13.0.88。若首次 JIT 报找不到 `-lcudart`，检查当前虚拟环境中 `site-packages/nvidia/cu13` 下的 `lib64` 是否指向 `lib`，以及 `lib/libcudart.so` 是否指向 `libcudart.so.13`。服务只绑定本机回环地址。

## 准备模型

默认模型根目录是仓库下的 `models/`。可以复用已有目录或创建同名软链接。若下载新权重，请先检查存储空间和各模型的使用条件。部分模型需要加载上游 Python 实现，使用前应核对来源和版本。

| 本地目录名 | 上游模型 |
| --- | --- |
| `Qwen3-ASR-1.7B` | [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) |
| `Qwen3-ForcedAligner-0.6B` | [Qwen3-ForcedAligner](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) |
| `Qwen3-Omni-30B-A3B-Instruct` | [Qwen3-Omni Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) |
| `Qwen4-35B-A3B` | [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| `Keye_VL_1_5_8B` | [Keye-VL-1.5-8B](https://huggingface.co/Kwai-Keye/Keye-VL-1.5-8B) |
| `WeMM-Video-35BA3B` | [WeMM-Video](https://huggingface.co/tencent/WeMM-Video-35BA3B) |
| `vjepa2-vitl-fpc64-256` | [V-JEPA 2 ViT-L](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) · [实现](https://github.com/facebookresearch/vjepa2) |
| `mediapipe/face_landmarker.task` | [MediaPipe Face Landmarker](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) |

```bash
# 仅在缺少大模型时执行，会下载数百 GB 权重
PATH="$PWD/envs/speech/bin:$PATH" ./env/fetch_models.sh
# 说话人复核所用的 7 个文件，首次联网获取，之后只核对 SHA-256
./scripts/stage.sh assets
```

[下载脚本](../env/fetch_models.sh) 固定了六个模型的提交号和人脸模型的 SHA-256。原有 Omni 本地副本没有记录提交号，下载默认取 `main`，可用 `OMNI_REVISION` 指定。若设置了 `CAPTION_OMNI` 则直接使用已有目录。说话人支路用到 [LR-ASD](https://github.com/Junhua-Liao/LR-ASD)、[WeSpeaker ResNet34-LM](https://huggingface.co/Wespeaker/wespeaker-resnet34-LM) 和 [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)，下载地址和校验值在 [assets.json](../pipeline/speaker/assets.json)，缓存位于 `pipeline/speaker/assets/`。

## 启动和恢复

在两个终端分别进入仓库。若改了目录，在两个终端导出相同的 `PARTNER_MODELS` 和 `PARTNER_ENVS`。模型服务通过文件路径读取视频，需要能看到相同的工作目录。

**终端一** 启动 Qwen4，等待模型加载完成。

```bash
envs/qwen4/bin/python scripts/serve_qwen4.py --model models/Qwen4-35B-A3B --gpu 1 --port 18741
```

**终端二** 检查服务并运行所有阶段。

```bash
curl -fsS http://127.0.0.1:18741/v1/models
export PARTNER_RUN="$PWD/runs/demo"
export PARTNER_GPU=0
./run.sh examples/jobs.jsonl
```

| 变量 | 默认值或用途 |
| --- | --- |
| `PARTNER_RUN` | `runs/demo`，每个输入清单使用独立目录 |
| `PARTNER_MODELS`、`PARTNER_ENVS` | `models` 和 `envs`，建议使用绝对路径 |
| `SPEECH_PY`、`WEMM_PY`、`KEYE_PY`、`OMNI_PY` | 覆盖各阶段的 Python 可执行文件，默认取对应环境的 `bin/python` |
| `HOST_PY`、`SPEAKER_PY` | 默认分别使用 `python3` 和 speech 解释器 |
| `CAPTION_QWEN4` | `http://127.0.0.1:18741/v1`，模型名须为 `Qwen/Qwen4-35B-A3B` |
| `PARTNER_GPU` | 除 Qwen4 外各阶段共用的卡号，默认 `0` |

网络中断或服务退出后，恢复服务并重新运行同一条命令。耗时的模型阶段会跳过已有结果，输入准备、部分特征和导出会重做。清单、视频或掩码变动会触发输入签名检查。换模型、提示词或参数时请指定新 `PARTNER_RUN`，签名不包含这些设置。单独执行某一步可用 `./scripts/stage.sh final` 等命令，依赖顺序见 [run.sh](../run.sh)。
