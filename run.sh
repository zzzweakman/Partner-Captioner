#!/usr/bin/env bash
# Run from the repository root. See docs/environment.md for the five interpreters.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# != 1 ]]; then
  echo "Usage: ./run.sh examples/jobs.jsonl" >&2
  exit 2
fi
run_stage() {
  printf '\n>>> %s\n' "$1"
  scripts/stage.sh "$@"
}
run_stage prepare "$1"
run_stage assets
curl --fail --silent --show-error --max-time 10 "${CAPTION_QWEN4:-http://127.0.0.1:18741/v1}/models" \
  | grep -qF 'Qwen/Qwen4-35B-A3B' || {
    echo 'Start the local Qwen4 service first. See docs/environment.md.' >&2
    exit 1
  }
for stage in asr audio_evidence lips motion keye omni qwen4 wemm bind describe export \
             signals align_audio gaps dialogue visual polish final diagnose closeups adjudicate \
             crop extract propose; do
  run_stage "$stage"
done
echo "Draft and review suggestions are in ${PARTNER_RUN:-runs/demo}/{tuned,speaker/proposals}."
