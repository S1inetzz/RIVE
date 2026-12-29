#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
case "$1" in
  sim) entry=classification.py; task=classify_objects_by_language ;;
  vxeval) entry=language_stack.py; task=stack_blocks_by_language ;;
  vxplaineval) entry=stack.py; task=stack_blocks ;;
  *) echo "Unknown simulation mode $1" >&2; exit 2 ;;
esac
sim="${RIVE_SIM:-$root/simulator}"
export MODE="$2" EVAL_NUM="$3" ROBODOJO_RUN_ID="$4" CUDA_VISIBLE_DEVICES="$7"
export PYTHONPATH="$root:$root/F-sim:$sim/work${PYTHONPATH:+:$PYTHONPATH}"
cd "$sim/work"
exec "$sim/full/bin/python" -u "$root/F-sim/$entry" \
  --task_name "$task" --num_envs "$5" --env_cfg_type arx_x5 --device_id 0 \
  --policy_name demo_policy --port 17122 --additional_info "$MODE" --seed "$6" \
  --headless --enable_cameras
