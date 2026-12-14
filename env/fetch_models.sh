#!/usr/bin/env bash
# Downloads all full checkpoints. The script is optional if models are already present.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${PARTNER_MODELS:-"$PWD/models"}
command -v hf >/dev/null
mkdir -p "$root/mediapipe"
download() {
    hf download "$1" --revision "$2" --local-dir "$root/$3" \
      --include '*.safetensors' '*.py' '*.json' '*.jinja' '*.model' '*.txt' '*.tiktoken' '*.jinja2' '*.vocab' 'LICENSE*'
}
download Qwen/Qwen3-ASR-1.7B 7278e1e70fe206f11671096ffdd38061171dd6e5 Qwen3-ASR-1.7B
download Qwen/Qwen3-ForcedAligner-0.6B c7cbfc2048c462b0d63a45797104fc9db3ad62b7 Qwen3-ForcedAligner-0.6B
download Kwai-Keye/Keye-VL-1.5-8B b4d413e4f42a3999af1f5ba0e281c7d51d6b93de Keye_VL_1_5_8B
download facebook/vjepa2-vitl-fpc64-256 b3c1679b7c34d3255ef3547f27c7b226aefab26f vjepa2-vitl-fpc64-256
download tencent/WeMM-Video-35BA3B 39451f402ac8f81db404bcc951ac2b2d25ae8d6a WeMM-Video-35BA3B
download Qwen/Qwen4-35B-A3B 849378c8db0d4537b7c6731738147378729d8920 Qwen4-35B-A3B
# The original local Omni checkout had no recorded revision.
if [[ -z "${CAPTION_OMNI:-}" ]]; then
  download Qwen/Qwen3-Omni-30B-A3B-Instruct "${OMNI_REVISION:-main}" Qwen3-Omni-30B-A3B-Instruct
fi
dest="$root/mediapipe/face_landmarker.task"
curl --fail --location --retry 2 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -o "$dest.part"
echo "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  $dest.part" | sha256sum --check
mv "$dest.part" "$dest"
