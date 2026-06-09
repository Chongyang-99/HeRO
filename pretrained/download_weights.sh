#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pretrained_root="${HERO_PRETRAINED_ROOT:-${SCRIPT_DIR}}"
python_bin="${PYTHON_BIN:-python3}"

mkdir -p "${pretrained_root}"
export HERO_PRETRAINED_ROOT="${pretrained_root}"
export DOWNLOAD_SD21="${DOWNLOAD_SD21:-0}"
export HF_HOME="${HF_HOME:-${pretrained_root}/.hf_cache}"
mkdir -p "${HF_HOME}"

"${python_bin}" - <<'PY'
import os
import shutil
from huggingface_hub import hf_hub_download, snapshot_download

pretrained_root = os.environ["HERO_PRETRAINED_ROOT"]

grounding_dir = os.path.join(pretrained_root, "GroundingDINO")
os.makedirs(grounding_dir, exist_ok=True)
for filename in [
    "GroundingDINO_SwinB.cfg.py",
    "groundingdino_swinb_cogcoor.pth",
]:
    source = hf_hub_download(repo_id="ShilongLiu/GroundingDINO", filename=filename)
    target = os.path.join(grounding_dir, filename)
    shutil.copy2(source, target)
    print(target)

bert_dir = os.path.join(grounding_dir, "bert-base-uncased")
snapshot_download(
    repo_id="bert-base-uncased",
    local_dir=bert_dir,
    local_dir_use_symlinks=False,
    allow_patterns=[
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
    ],
)
bin_path = os.path.join(bert_dir, "pytorch_model.bin")
if os.path.exists(bin_path):
    os.remove(bin_path)
print(bert_dir)

cleandift_dir = os.path.join(pretrained_root, "CleanDIFT")
os.makedirs(cleandift_dir, exist_ok=True)
cleandift_source = hf_hub_download(
    repo_id="CompVis/cleandift",
    filename="cleandift_sd21_full.safetensors",
)
cleandift_target = os.path.join(cleandift_dir, "cleandift_sd21_full.safetensors")
shutil.copy2(cleandift_source, cleandift_target)
print(cleandift_target)

sd21_dir = os.path.join(pretrained_root, "StableDiffusion", "stable-diffusion-2-1")
if os.environ.get("DOWNLOAD_SD21", "0") == "1":
    snapshot_download(
        repo_id="stabilityai/stable-diffusion-2-1",
        local_dir=sd21_dir,
        local_dir_use_symlinks=False,
        allow_patterns=[
            "model_index.json",
            "vae/*",
        ],
    )
    print(sd21_dir)
PY

cat <<EOF

请在预处理或评测前设置：

export GROUNDINGDINO_CONFIG=${pretrained_root}/GroundingDINO/GroundingDINO_SwinB.cfg.py
export GROUNDINGDINO_CHECKPOINT=${pretrained_root}/GroundingDINO/groundingdino_swinb_cogcoor.pth
export BERT_BASE_UNCASED_PATH=${pretrained_root}/GroundingDINO/bert-base-uncased
export CLEANDIFT_CHECKPOINT=${pretrained_root}/CleanDIFT/cleandift_sd21_full.safetensors

HeRO 默认只需要 CompVis/cleandift 的 cleandift_sd21_full.safetensors，
会从该文件构建 CleanDIFT 所需的 VAE 和 UNet，不需要单独下载 Stable Diffusion 2.1。

如果你想手动下载 CleanDIFT checkpoint，可运行：

huggingface-cli download CompVis/cleandift cleandift_sd21_full.safetensors \\
  --local-dir ${pretrained_root}/CleanDIFT

若 Hugging Face 访问需要鉴权，先登录或使用 HF_TOKEN：

huggingface-cli login

或使用：

HF_TOKEN=<your_huggingface_token> huggingface-cli download CompVis/cleandift cleandift_sd21_full.safetensors \\
  --local-dir ${pretrained_root}/CleanDIFT

只有运行上游 CleanDIFT 完整 DiffusionPipeline 或 base-model 分支时，才需要额外准备 Stable Diffusion 2.1 VAE 兼容路径：

DOWNLOAD_SD21=1 bash pretrained/download_weights.sh

下载 VAE 后按需设置：

export STABLE_DIFFUSION_VAE_PATH=${pretrained_root}/StableDiffusion/stable-diffusion-2-1/vae
EOF
