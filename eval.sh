#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HERO_ROOT="${SCRIPT_DIR}"
ROBOTWIN_TASK_ROOT="${ROBOTWIN_TASK_ROOT:-${HERO_ROOT}/pose_aware_tasks}"

policy_name="${POLICY_NAME:-HeRO}"
policy_dir_name="${policy_name##*.}"
task_name="${1:-${TASK_NAME:-place_phone_stand_g}}"
task_config="${2:-${TASK_CONFIG:-demo_clean}}"
ckpt_setting="${3:-${CKPT_SETTING:-${task_config}}}"
expert_data_num="${4:-${EXPERT_DATA_NUM:-100}}"
checkpoint_num="${5:-${CHECKPOINT_NUM:-300}}"
gpu_id="${6:-${GPU_ID:-0}}"
python_bin="${PYTHON_BIN:-python3}"
seed_list="${7:-${SEEDS:-0}}"
n_components="${N_COMPONENTS:-5}"
sample_num="${SAMPLE_NUM:-1024}"
feature_type="${FEATURE_TYPE:-HeRO}"
spatial_type="${SPATIAL_TYPE:-pca}"
use_spatial_cond="${USE_SPATIAL_COND:-True}"
use_pose_query="${USE_POSE_QUERY:-True}"
use_cleandift_key="${USE_CLEANDIFT_KEY:-us2_us5_us8}"
wandb_name="${WANDB_NAME:-${task_name}-HeRO-pose_query}"
note="${NOTE:-${wandb_name}}"
results_root="${RESULTS_ROOT:-${HERO_ROOT}/results}"
ckpt_path="${CKPT_PATH:-checkpoints/${task_name}_${ckpt_setting}_${expert_data_num}_${sample_num}_${n_components}_${feature_type}_0/${wandb_name}/${checkpoint_num}.ckpt}"
test_num="${TEST_NUM:-100}"

if [ -z "${ROBOTWIN_ROOT:-}" ] || [ ! -f "${ROBOTWIN_ROOT}/script/eval_policy.py" ]; then
    printf 'ROBOTWIN_ROOT must contain script/eval_policy.py: %s\n' "${ROBOTWIN_ROOT:-}" >&2
    exit 1
fi
if [ ! -d "${ROBOTWIN_TASK_ROOT}/envs" ] \
    || [ ! -d "${ROBOTWIN_TASK_ROOT}/task_config" ] \
    || [ ! -d "${ROBOTWIN_TASK_ROOT}/description/task_instruction" ]; then
    printf 'ROBOTWIN_TASK_ROOT must contain HeRO ICRA task files: %s\n' "${ROBOTWIN_TASK_ROOT}" >&2
    exit 1
fi
if [[ "${ckpt_path}" = /* ]]; then
    checkpoint_file="${ckpt_path}"
elif [ -f "${HERO_ROOT}/${ckpt_path}" ]; then
    checkpoint_file="${HERO_ROOT}/${ckpt_path}"
elif [ -f "${ROBOTWIN_ROOT}/policy/${policy_dir_name}/${ckpt_path}" ]; then
    checkpoint_file="${ROBOTWIN_ROOT}/policy/${policy_dir_name}/${ckpt_path}"
else
    checkpoint_file="${HERO_ROOT}/${ckpt_path}"
fi

if [ ! -f "${checkpoint_file}" ]; then
    printf 'Checkpoint not found: %s\n' "${checkpoint_file}" >&2
    exit 1
fi

read -r -a seeds <<< "${seed_list}"
export CUDA_VISIBLE_DEVICES="${gpu_id}"
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export CUROBO_LOG_LEVEL=WARN
export CUROBO_TORCH_COMPILE=0
export PYTHONWARNINGS=ignore::UserWarning
export ROBOTWIN_ROOT
export ROBOTWIN_TASK_ROOT
export EVAL_RESULT_ROOT="${results_root}"
export PYTHONPATH="${ROBOTWIN_TASK_ROOT}:${HERO_ROOT}:${HERO_ROOT}/hero:${HERO_ROOT}/hero/runtime:${HERO_ROOT}/thirdparty:${ROBOTWIN_ROOT}:${ROBOTWIN_ROOT}/script:${ROBOTWIN_ROOT}/description/utils:${ROBOTWIN_ROOT}/thirdparty:${ROBOTWIN_ROOT}/thirdparty/FoundationPose:${ROBOTWIN_ROOT}/thirdparty/Grounded-Segment-Anything:${ROBOTWIN_ROOT}/thirdparty/cleandift:${PYTHONPATH:-}"
mkdir -p "${EVAL_RESULT_ROOT}"
cd "${ROBOTWIN_ROOT}"

printf 'Evaluating HeRO policy\n'
printf '  task=%s config=%s checkpoint=%s gpu=%s seeds=%s\n' "${task_name}" "${task_config}" "${checkpoint_file}" "${gpu_id}" "${seed_list}"
printf '  robotwin_root=%s task_root=%s results_root=%s\n' "${ROBOTWIN_ROOT}" "${ROBOTWIN_TASK_ROOT}" "${EVAL_RESULT_ROOT}"
printf '  test_num=%s\n' "${test_num}"

for seed in "${seeds[@]}"; do
    PYTHONWARNINGS=ignore::UserWarning \
    "${python_bin}" "${HERO_ROOT}/scripts/eval_policy.py" --config "${HERO_ROOT}/deploy_policy.yml" \
        --overrides \
        --task_name "${task_name}" \
        --task_config "${task_config}" \
        --ckpt_setting "${ckpt_setting}" \
        --expert_data_num "${expert_data_num}" \
        --seed "${seed}" \
        --policy_name "${policy_name}" \
        --feature_type "${feature_type}" \
        --spatial_type "${spatial_type}" \
        --wandb_name "${wandb_name}" \
        --note "${note}" \
        --checkpoint_num "${checkpoint_num}" \
        --n_components "${n_components}" \
        --sample_num "${sample_num}" \
        --use_spatial_cond "${use_spatial_cond}" \
        --use_pose_query "${use_pose_query}" \
        --use_cleandift_key "${use_cleandift_key}" \
        --test_num "${test_num}" \
        --ckpt_path "${checkpoint_file}"
done
