#!/usr/bin/env bash
# Use separate interpreters because the model runtimes require different Transformers releases.
set -euo pipefail
cd "$(dirname "$0")/.."
envs=${PARTNER_ENVS:-"$PWD/envs"}
speech=${SPEECH_PY:-"$envs/speech/bin/python"}
wemm=${WEMM_PY:-"$envs/wemm/bin/python"}
keye=${KEYE_PY:-"$envs/keye/bin/python"}
omni=${OMNI_PY:-"$envs/omni/bin/python"}
host=${HOST_PY:-python3}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${PARTNER_GPU:-0}
stage="$1"
shift
case "$stage" in
  prepare|signals|asr|audio_evidence|lips|align_audio) exec "$speech" -u "pipeline/$stage.py" "$@" ;;
  keye) exec "$keye" -u pipeline/multimodal.py keye "$@" ;;
  wemm) exec "$wemm" -u pipeline/multimodal.py wemm "$@" ;;
  motion) exec "$wemm" -u pipeline/motion.py "$@" ;;
  omni|gaps)
    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    export LD_LIBRARY_PATH="$(dirname "$omni")/../lib:${LD_LIBRARY_PATH:-}"
    if [[ "$stage" == omni ]]; then exec "$omni" -u pipeline/omni_batch.py --audio-only "$@"; fi
    exec "$omni" -u pipeline/gaps.py "$@" ;;
  qwen4|describe|export|diagnose) exec "$host" -u "pipeline/$stage.py" "$@" ;;
  bind) exec "$host" -u pipeline/bind.py --no-wemm "$@" ;;
  dialogue|visual|polish|final) exec "$host" -u pipeline/tune.py "${stage/final/export}" "$@" ;;
  closeups) exec "$speech" -u pipeline/closeups.py crop ;;
  adjudicate) exec "$host" -u pipeline/closeups.py infer ;;
  crop|extract) exec "${SPEAKER_PY:-$speech}" -u "pipeline/speaker/$stage.py" ;;
  propose|assets) exec "$host" -u "pipeline/speaker/$stage.py" ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
