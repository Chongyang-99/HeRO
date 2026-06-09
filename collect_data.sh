#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HERO_ROOT="${SCRIPT_DIR}"
LOCAL_ROBOTWIN_TASK_ROOT="${HERO_ROOT}/pose_aware_tasks"

task_name="${1:-${TASK_NAME:-place_phone_stand_g}}"
task_config="${2:-${TASK_CONFIG:-demo_clean}}"
gpu_id="${3:-${GPU_ID:-0}}"
python_bin="${PYTHON_BIN:-python3}"

if [ -z "${ROBOTWIN_ROOT:-}" ] || [ ! -f "${ROBOTWIN_ROOT}/script/collect_data.py" ]; then
    printf 'ROBOTWIN_ROOT must contain script/collect_data.py: %s\n' "${ROBOTWIN_ROOT:-}" >&2
    exit 1
fi
if [ ! -d "${LOCAL_ROBOTWIN_TASK_ROOT}/envs" ] \
    || [ ! -d "${LOCAL_ROBOTWIN_TASK_ROOT}/task_config" ] \
    || [ ! -d "${LOCAL_ROBOTWIN_TASK_ROOT}/description/task_instruction" ]; then
    printf 'HeRO local RoboTwin ICRA task layer is incomplete: %s\n' "${LOCAL_ROBOTWIN_TASK_ROOT}" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="${gpu_id}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export ROBOTWIN_ROOT
export ROBOTWIN_TASK_ROOT="${LOCAL_ROBOTWIN_TASK_ROOT}"
export PYTHONPATH="${LOCAL_ROBOTWIN_TASK_ROOT}:${ROBOTWIN_ROOT}:${ROBOTWIN_ROOT}/script:${ROBOTWIN_ROOT}/description/utils:${PYTHONPATH:-}"

cd "${ROBOTWIN_ROOT}"
printf 'Collecting HeRO ICRA data\n'
printf '  task=%s config=%s gpu=%s\n' "${task_name}" "${task_config}" "${gpu_id}"
printf '  robotwin_root=%s local_task_root=%s\n' "${ROBOTWIN_ROOT}" "${LOCAL_ROBOTWIN_TASK_ROOT}"

"${python_bin}" "${HERO_ROOT}/scripts/collect_data.py" "${task_name}" "${task_config}"
