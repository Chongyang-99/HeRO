#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HERO_ROOT="${SCRIPT_DIR}"
cd "${HERO_ROOT}/hero"

task_name="${1:-${TASK_NAME:-place_phone_stand_g}}"
task_config="${2:-${TASK_CONFIG:-demo_clean}}"
expert_data_num="${3:-${EXPERT_DATA_NUM:-100}}"
seed="${4:-${SEED:-0}}"
gpu_id="${5:-${GPU_ID:-0}}"
python_bin="${PYTHON_BIN:-python3}"
n_components="${N_COMPONENTS:-5}"
sample_num="${SAMPLE_NUM:-1024}"
feature_type="${FEATURE_TYPE:-HeRO}"
use_cleandift_key="${USE_CLEANDIFT_KEY:-us2_us5_us8}"
batch_size="${BATCH_SIZE:-256}"
num_epochs="${NUM_EPOCHS:-300}"
checkpoint_every="${CHECKPOINT_EVERY:-100}"
debug="${DEBUG:-False}"
save_ckpt="${SAVE_CKPT:-True}"
wandb_mode="${WANDB_MODE:-offline}"
alg_name="${ALG_NAME:-HeRO}"
config_name="${CONFIG_NAME:-${alg_name}}"
addition_info="${ADDITION_INFO:-train}"
wandb_name="${WANDB_NAME:-${task_name}-HeRO-pose_query}"
data_root="${DATA_ROOT:-${HERO_ROOT}/data/zarr_data}"
zarr_path="${ZARR_PATH:-${data_root}/${task_name}_${task_config}_${expert_data_num}_${sample_num}_${n_components}_${feature_type}.zarr}"

exp_name="${task_name}-${alg_name}-${addition_info}"
run_dir="outputs/${exp_name}_seed${seed}"

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${gpu_id}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

printf 'Training HeRO policy\n'
printf '  task=%s config=%s expert_data_num=%s seed=%s gpu=%s\n' "${task_name}" "${task_config}" "${expert_data_num}" "${seed}" "${gpu_id}"
printf '  batch_size=%s num_epochs=%s checkpoint_every=%s wandb_mode=%s\n' "${batch_size}" "${num_epochs}" "${checkpoint_every}" "${wandb_mode}"
printf '  zarr_path=%s\n' "${zarr_path}"

"${python_bin}" train_hero.py --config-name="${config_name}.yaml" \
    task="${task_name}" \
    task_config="${task_config}" \
    hydra.run.dir="${run_dir}" \
    training.debug="${debug}" \
    training.seed="${seed}" \
    training.checkpoint_every="${checkpoint_every}" \
    training.num_epochs="${num_epochs}" \
    training.device="cuda:0" \
    dataloader.batch_size="${batch_size}" \
    exp_name="${exp_name}" \
    logging.mode="${wandb_mode}" \
    checkpoint.save_ckpt="${save_ckpt}" \
    n_components="${n_components}" \
    expert_data_num="${expert_data_num}" \
    sample_num="${sample_num}" \
    feature_type="${feature_type}" \
    wandb_name="${wandb_name}" \
    task.dataset.zarr_path="${zarr_path}" \
    task.dataset.use_cleandift_key="${use_cleandift_key}"
