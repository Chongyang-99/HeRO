#!/usr/bin/env bash
set -euo pipefail

task_name="${1:?task name is required}"
setting="${2:?task config is required}"
max_num="${3:?max instruction number is required}"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python3}"

"${python_bin}" "${script_dir}/utils/generate_episode_instructions.py" \
    "${task_name}" \
    "${setting}" \
    "${max_num}"
