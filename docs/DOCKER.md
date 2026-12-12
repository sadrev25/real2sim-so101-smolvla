# Run the policy in Docker

A container that runs the published fine-tuned SmolVLA checkpoint in the SO-101 MuJoCo sorting scene and writes a
results file. Same scene, same start poses, same seed, same scoring rule: anyone can reproduce the numbers in the README.

## Quick start (CPU, no GPU needed)

```bash
docker build -t so101-smolvla-sim .
mkdir -p out

# 3 episodes (about 3-5 min per episode on a CPU)
docker run --rm -v "$PWD/out:/out" -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    so101-smolvla-sim eval --episodes 3
```

`out/results.csv` has one row per episode. The summary (dwell success, confusion tables) is printed at the end.
Mounting `~/.cache/huggingface` avoids downloading the checkpoint (about 0.9 GB) every run.

## Reproduce the README comparison

```bash
# fine-tuned model, 30 episodes, seed 0
docker run --rm -v "$PWD/out:/out" -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    so101-smolvla-sim eval --episodes 30 --seed 0 --out /out/results_ft.csv

# the same episodes with the NOT fine-tuned base weights (same config and normalisation)
docker run --rm -v "$PWD/out:/out" -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    so101-smolvla-sim eval --episodes 30 --seed 0 --weights lerobot/smolvla_base --out /out/results_base.csv

# tables with 95% intervals and a paired comparison
docker run --rm -v "$PWD/out:/out" so101-smolvla-sim compare \
    "fine-tuned 12k=/out/results_ft.csv" "base, not fine-tuned=/out/results_base.csv"
```

## Try your own policy or checkpoint

- A checkpoint on your machine: mount it and pass `--ckpt`
  `-v /path/to/pretrained_model:/ckpt` ... `eval --ckpt /ckpt`
- A different Hub repo or a pinned revision: `-e HUB_REPO=your/repo -e HUB_REVISION=<commit>`
- Fine-tune your own: `finetune_smolvla.sh` and the dataset `Sadrev25/so101_duplo_mujoco_456_v3` (see the main README).

Scoring a different policy class needs a small change in `policy_action()` in `mujoco_inference.py`
(observation in, joint targets out).

## Options

| Flag | Meaning |
|---|---|
| `--episodes N`, `--seed S` | Same seed = same start poses and targets, so two runs are paired |
| `--weights <hub id or path>` | Swap the model weights (e.g. the base model) while keeping config and normalisation |
| `--no-residual` | Turn off the learned residual physics correction |
| `--video /out/run.gif` | Save a gif of the first episode |
| `--trace /out/trace.npz` | Save end-effector paths (plot with `plot_trace.py`) |

## GPU

The image is CPU-only to stay small. For a GPU, build from a CUDA base image, install the CUDA build of PyTorch and
run with `--gpus all -e MUJOCO_GL=egl` (needs the NVIDIA container toolkit).

## Notes

- Headless rendering uses OSMesa (software OpenGL), so no display is needed. It is slow, which is why a CPU
  episode takes minutes.
- The checkpoint repo must be public, and `HUB_REVISION` pins the exact commit for long-term reproducibility.
- Everything here is simulation only; see Limitations in the main README.
