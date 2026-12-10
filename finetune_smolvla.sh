#!/bin/bash
# Fine-tune SmolVLA on the so101 dataset (LeRobot 0.7.x). Run on the GPU pod.
# Set HF_TOKEN in your shell first (never commit it).
set -e
DATASET_ID="Sadrev25/so101_duplo_mujoco_456_v3"
OUT_DIR="outputs/train/smolvla_so101_duplo"
STEPS="${STEPS:-12000}"
cd /workspace
pip install -q uv
uv venv /workspace/venv --python 3.12
source /workspace/venv/bin/activate
uv pip install "lerobot[training,smolvla]"
python - <<'PY'
import torch
print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("Sadrev25/so101_duplo_mujoco_456_v3")
print("episodes:", ds.num_episodes, "frames:", ds.num_frames)
print("task:", ds[0].get("task"))
print("Dataset loads OK.")
PY
# NOTE: optimizer_lr=1e-5 is what this run used; the SmolVLA default is 1e-4 (not tuned).
lerobot-train \
  --policy.path=lerobot/smolvla_base --policy.empty_cameras=2 \
  --policy.chunk_size=30 --policy.n_action_steps=30 --policy.optimizer_lr=1e-5 \
  --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=${DATASET_ID} --batch_size=64 --num_workers=8 \
  --steps=${STEPS} --save_freq=2000 --log_freq=100 \
  --job_name=smolvla_so101_duplo --output_dir=${OUT_DIR}
