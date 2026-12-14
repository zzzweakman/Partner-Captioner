# Partner Captioner

为双向人物视频生成模型制作英文 **Global + Event** 标注。输入一段带混音的双人视频和两条人物掩码，输出 PersonA、PersonB 两个生成方向的草稿、对白时间轴和说话人复核建议。

[环境配置](docs/environment.md) · [评测结果](docs/results.md) · [31 秒流程视频](docs/videos/workflow.mp4) · [9 秒走廊近景](examples/corridor.mp4) · [完整标注](examples/corridor.global_event.jsonl)

[![从语音、动作与声画证据到两条人物事件轨及说话人复核](docs/img/pipeline.png)](docs/img/pipeline.svg)

同一帧可以同时看到 PersonA 在听、PersonB 在说。训练时只需取当前目标人物的一条复合事件描述。视线、表情、手势和姿势合在这条描述里，动作轨不随每个词或每次张嘴重新切分。[下载可编辑管线图](docs/img/pipeline.svg)

## 先看一次运行结果

克隆后可用 Python 3.10 或以上版本直接回放。以下命令只使用标准库。

```bash
git clone https://github.com/zzzweakman/Partner-Captioner.git
cd Partner-Captioner
python3 scripts/replay.py > replay.jsonl
python3 scripts/benchmark.py
python3 -m unittest discover -s pipeline -v
```

- `replay.py` 从样例的[融合数据](examples/corridor_evidence.json)重新构建 JSONL，核对每个字段和两个方向的逐帧覆盖。预期为 216 帧、8 个事件、4 段对白。
- `benchmark.py` 回放 10 条长片与 5 条回归样本，重算动作切点和说话人分数。通过时最后一行以 `PASS` 开头。
- 单元测试覆盖动作边界、重叠发言、画外音、音色参照、缺失人脸和旧时间轴等情况。

### 逐帧看走廊里的对话

```bash
python3 -m http.server 8766 --bind 127.0.0.1 --directory examples
```

打开 [本机复核页](http://127.0.0.1:8766/)。点右侧对白可定位到句首，点轨道色块可查看该段动作。用上一帧、下一帧检查人物开口和动作变化。远程运行时可在本机使用 `ssh -N -L 8766:127.0.0.1:8766 user@server` 转发端口。

[![交互复核页，左侧双人近景与事件轨，右侧英文描述和逐句说话人](docs/img/review.png)](examples/index.html)

[流程演示 MP4](https://raw.githubusercontent.com/zzzweakman/Partner-Captioner/main/docs/videos/workflow.mp4) 用六段视频展示身份固定、词级对齐、说话人判断、动作切分、双向生成和错例复核。[近景 MP4](https://raw.githubusercontent.com/zzzweakman/Partner-Captioner/main/examples/corridor.mp4) 是可运行的样例，由 L09 的局部裁剪拼接而成。仓库没有附带整批原片、模型权重或声纹向量。

## 从自己的视频生成标注

先按[环境配置](docs/environment.md)准备解释器、模型和本地 Qwen4 服务。以下命令在仓库根目录运行。

```bash
# 终端一
envs/qwen4/bin/python scripts/serve_qwen4.py --model models/Qwen4-35B-A3B --gpu 1

# 终端二，服务就绪后运行
PARTNER_GPU=0 PARTNER_RUN="$PWD/runs/demo" ./run.sh examples/jobs.jsonl
```

### 输入格式

清单每行一条 JSON，路径相对清单所在目录。`source_id` 须唯一，由字母、数字、下划线或连字符组成，并以字母或数字开头。`split` 和 `source_group` 可选。当前导出器要求 ASR 将语言识别为英语。

```json
{"source_id":"corridor","video":"corridor.mp4","masks":"corridor_masks.npz","split":"demo"}
```

- **视频** 用 1280×720、24 fps 恒定帧率、首帧时间为零的 MP4，推荐 H.264 和 AAC。第一条音轨应是完整混音，音频起点和总长与视频的偏差各不超过一帧。准备阶段生成每帧 2,000 个采样点的 48 kHz PCM。
- **人物掩码** 由上游提供。`A` 和 `B` 固定对应 PersonA、PersonB，人物换位后仍保持原身份。每帧掩码与输入画面对齐。样例用左右区域分隔两张近景，普通场景请使用各自的跟踪掩码。
- **保存格式** 假设 `mask_a`、`mask_b` 是形状均为 `[N, 720, 1280]` 的二值数组，按宽度方向打包。

```python
import numpy as np

assert mask_a.shape == mask_b.shape and mask_a.shape[1:] == (720, 1280)
np.savez_compressed(
    "person_masks.npz",
    shape=np.asarray(mask_a.shape),
    A=np.packbits(mask_a > 0, axis=-1, bitorder="big"),
    B=np.packbits(mask_b > 0, axis=-1, bitorder="big"),
)
```

可以先用 `./scripts/stage.sh prepare examples/jobs.jsonl` 验证输入。换清单或模型时请指定新的 `PARTNER_RUN`，中断后可以在原目录用原命令续跑。

### 运行结果

| 相对 `PARTNER_RUN` 的文件 | 内容 |
| --- | --- |
| `base/global_event.jsonl` | 第一轮基础稿 |
| `tuned/global_event.jsonl` | 二次对齐和视觉复读后的完整草稿 |
| `tuned/global_event_checks.json` | 人物事件数、对白数和逐帧覆盖检查 |
| `tuned/global_event_review.jsonl` | 复核意见、对白证据、缺失面部特征的帧数 |
| `triage.json`、`adjudication/` | WeMM 与草稿的说话人分歧，以及有分歧时的静音复判 |
| `speaker/proposals/<source_id>.json` | [逐句建议示例](examples/corridor_proposals.json)，保留原归属和支持证据 |

`global.text` 依次描述 PersonA、PersonB 的位置、相貌、衣着和可确认的音色，最后写环境和氛围。`directions` 指定目标人物与保留人物。`events` 按人物分别覆盖整个视频，使用左闭右开的原帧区间。`speech_segments`、`activity` 和 `non_speech_notes` 独立保存，允许打断、重叠发言、画外音及未知发言者。

例如在第 120 帧为 PersonA 取条件时，可分别缓存下面三段文本。第 120 帧位于 PersonA 的第二个事件中，PersonB 此时也有自己的动作。

```python
import json
from pathlib import Path

row = json.loads(Path("examples/corridor.global_event.jsonl").read_text())
person, frame = "PersonA", 120
event = next(e for e in row["events"][person]
             if e["start_frame"] <= frame < e["end_frame_exclusive"])
parts = (row["global"]["text"], row["global"]["role_by_target"][person], event["text"])
print(*parts, sep="\n\n")
```

所有自动稿保持 `training_accepted=false`。说话人建议单独输出，复核通过前不会改写草稿。模型重复生成时切点可能变化，保存好与视频对应的标注版本。

## 当前效果与限制

| 10 条英文长片 | 词错率 ↓ | 动作切点 F1 ↑ | 说话人 F1 ↑ |
| --- | ---: | ---: | ---: |
| 基础稿 | 9.96% | 55.36% | 77.34% |
| 调校稿 | 6.27% | 60.80% | 78.51% |
| 计分时采纳 9 条说话人建议 | 6.27% | 60.80% | 94.93% |

9 条建议全部来自调试时已看过的 L03 和 L09。对初始留出的 3 条样本，调校稿的动作切点 F1 从 53.33% 降到 40.00%。目前数据量小，无法据此推断新片表现。[查看完整分组、消融实验和两次推理的差异](docs/results.md)

## 代码入口

| 任务 | 实现 |
| --- | --- |
| 调度与输入 | [运行顺序](run.sh) · [解释器路由](scripts/stage.sh) · [媒体与掩码校验](pipeline/prepare.py) |
| 语音 | [转写](pipeline/asr.py) · [语音补听](pipeline/omni_batch.py) · [独立对齐](pipeline/align_audio.py) |
| 图像与运动 | [Keye / WeMM](pipeline/multimodal.py) · [Qwen4](pipeline/qwen4.py) · [V-JEPA 2](pipeline/motion.py) · [光流](pipeline/signals.py) |
| 融合与导出 | [人物绑定](pipeline/bind.py) · [提示词](pipeline/prompts.py) · [调校](pipeline/tune.py) · [导出与校验](pipeline/export.py) |
| 说话人复核 | [局部裁剪](pipeline/speaker/crop.py) · [声画与音色](pipeline/speaker/extract.py) · [静音复判](pipeline/closeups.py) · [建议规则](pipeline/speaker/propose.py) |
