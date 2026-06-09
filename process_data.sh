#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HERO_ROOT="${SCRIPT_DIR}"
ROBOTWIN_TASK_ROOT="${ROBOTWIN_TASK_ROOT:-${HERO_ROOT}/pose_aware_tasks}"
cd "${HERO_ROOT}"

task_name="${1:-${TASK_NAME:-place_phone_stand_g}}"
task_config="${2:-${TASK_CONFIG:-demo_clean}}"
expert_data_num="${3:-${EXPERT_DATA_NUM:-100}}"
n_components="${4:-${N_COMPONENTS:-5}}"
sample_num="${5:-${SAMPLE_NUM:-1024}}"
gpu_id="${6:-${GPU_ID:-0}}"
python_bin="${PYTHON_BIN:-python3}"
feature_type="${FEATURE_TYPE:-HeRO}"
pca_ed="${PCA_ED:-False}"
vis_data="${VIS_DATA:-False}"
raw_data_root="${RAW_DATA_ROOT:-${ROBOTWIN_TASK_ROOT}/data}"
output_root="${OUTPUT_ROOT:-${HERO_ROOT}/data/zarr_data}"
pca_root="${PCA_ROOT:-${HERO_ROOT}/PCA_Model}"
assets_root="${ASSETS_ROOT:-${ROBOTWIN_ROOT:+${ROBOTWIN_ROOT}/assets}}"
sam_checkpoint="${SAM_CHECKPOINT:-${ROBOTWIN_ROOT:+${ROBOTWIN_ROOT}/thirdparty/weights_for_g3flow/sam_vit_h_4b8939.pth}}"

if [ -z "${raw_data_root}" ] || [ -z "${assets_root}" ] || [ -z "${sam_checkpoint}" ]; then
    printf 'Set ROBOTWIN_ROOT, or set RAW_DATA_ROOT, ASSETS_ROOT, and SAM_CHECKPOINT explicitly.\n' >&2
    exit 1
fi
if [ ! -d "${raw_data_root}/${task_name}/${task_config}" ]; then
    printf 'Raw data directory not found: %s\n' "${raw_data_root}/${task_name}/${task_config}" >&2
    exit 1
fi
if [ ! -d "${assets_root}/objects" ]; then
    printf 'Assets objects directory not found: %s\n' "${assets_root}/objects" >&2
    exit 1
fi
if [ ! -f "${sam_checkpoint}" ]; then
    printf 'SAM checkpoint not found: %s\n' "${sam_checkpoint}" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${gpu_id}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

printf 'Processing HeRO data\n'
printf '  task=%s config=%s expert_data_num=%s gpu=%s\n' "${task_name}" "${task_config}" "${expert_data_num}" "${gpu_id}"
printf '  raw_data_root=%s output_root=%s pca_root=%s\n' "${raw_data_root}" "${output_root}" "${pca_root}"

"${python_bin}" "${HERO_ROOT}/scripts/process_hero_data.py" \
    "${task_name}" \
    "${task_config}" \
    "${expert_data_num}" \
    "${n_components}" \
    "${sample_num}" \
    "${feature_type}" \
    "${pca_ed}" \
    "${vis_data}" \
    --raw_data_root "${raw_data_root}" \
    --output_root "${output_root}" \
    --pca_root "${pca_root}" \
    --sam_checkpoint "${sam_checkpoint}" \
    --assets_root "${assets_root}"
