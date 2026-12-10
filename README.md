# Real-to-Sim SO-101: teleop demos → MuJoCo → fine-tuned SmolVLA

An end-to-end robot-learning pipeline, built and run on a small budget: 456 real teleoperation demos of an SO-101 arm
are replayed in MuJoCo, turned into a LeRobot dataset, used to fine-tune **SmolVLA** (450M-parameter vision-language-action
model) on a rented A100, and evaluated in closed loop in simulation.

```
real teleop demos (456) ─▶ MuJoCo replay + learned residual physics ─▶ camera frames, states, actions
   ─▶ LeRobot v3 dataset (HF Hub) ─▶ SmolVLA fine-tune (rented A100, ~3.2 h, ~$7) ─▶ offline + closed-loop evaluation
```

**Task:** sort a Duplo brick into one of three bowls (*normal / marked / discard*), selected by a sentence such as
"pick the duplo brick and place it in the marked bowl".

> **Status: preliminary, simulation only.** Read [Limitations](#limitations) before drawing conclusions.

## What was achieved

- **Data pipeline:** 456 real demos → 105,871 frames of 128×128 overhead camera, 6-D joint state and action, replayed in
  MuJoCo with a learned residual physics correction (sim joint-tracking error 0.92° mean on replayed demos).
- **Language labels from the data itself:** each episode's target bowl was recovered from the demo's final end-effector
  position (forward kinematics, clustered into three bowls: 133 normal / 176 marked / 147 discard).
- **Dataset published** in the current LeRobot v3.0 format.
- **SmolVLA fine-tuned** for 12,000 steps (batch 64) on one A100 80 GB at ≈0.96 s/step, ≈18 GB VRAM, **≈3.2 h, ≈$7**.
  Checkpoints saved every 2,000 steps; 8k and 12k were compared.
- **Evaluation harness:** an offline action-error check and a closed-loop MuJoCo evaluation with a scoring rule that does not
  depend on when an episode is cut off.

## Results (preliminary)

**Offline** — 27 action chunks from 9 training episodes; mean |error| over the 30-step chunk, joints 1–5, degrees:

| Predictor | Error |
|---|---|
| SmolVLA, 12k steps | 9.80° |
| SmolVLA, 8k steps | 10.06° |
| Hold-still baseline | 13.14° |
| Mean-action baseline | 22.05° |

**8k and 12k are indistinguishable** at this sample size (0.26° apart), so 8k would have saved about 1.1 GPU-hours (≈$2.40).
Changing only the instruction changes the predicted chunk by ≈6.5° on average, so the model does use the language.

**Closed loop in MuJoCo, 12k checkpoint, n = 6 episodes (too few for a rate):** the first bowl the arm held for ≥15 steps
was the target in **4/6** episodes (discard 2/2, normal 1/2, marked 1/2; chance = 1/3; 95% interval ≈ 30–90%).

Evaluation notes, reported for transparency:
- A "where does the arm end" score gave 2/3 and then 2/6; letting episodes run to 450 steps gave **0/6**. The policy has no learned
  "stop" (demos end at the bowl), so it drifts after arriving and end-of-episode scoring mostly measured the cut-off time.
  The dwell-based metric above fixes this.
- The same start state and sentence gave a success once and a failure once: the policy samples noise when planning.
  `mujoco_inference.py` seeds it; compare settings only with many episodes.

**Still to do (TBD):** 30+ episodes per setting; 8k vs 12k; residual correction on vs off; failure analysis.

## Compute, cost and setup (industrial notes)

| Item | Value |
|---|---|
| GPU | 1× A100 SXM 80 GB, rented per second (RunPod), ≈$2.20/h |
| Speed / memory | ≈0.96 s/step, ≈18 GB VRAM at batch 64 (the GPU, not data loading, is the bottleneck) |
| Training run | 12,000 steps ≈ 3.2 h ≈ $7 |
| Not counted | earlier pod time and failed attempts (not measured) |
| Local machine | 7 GB RAM laptop, CPU only; ≈3 min per 250-step episode, so large sweeps belong on a rented GPU |

The full step-by-step setup, with the problems actually hit and how they were solved, is in **[docs/RUNBOOK.md](docs/RUNBOOK.md)**.
Key lessons:
- Keep the dataset format in step with the library version (LeRobot 0.7 needs v3.0 and Python ≥ 3.12).
- Never rely on the pod's disk: stream checkpoints to the Hub while training, and stop or terminate the pod automatically.
- Seed the policy's sampling noise and pick a scoring rule that does not depend on episode length.
- Keep tokens in environment variables only; use read-only tokens where possible and revoke temporary ones.

## Pipeline scripts
| Step | Script | What it does |
|---|---|---|
| 1 | `replay_demos.py` | Replays each real demo in MuJoCo with the residual correction; records frames, states, actions. |
| 2 | `rebuild_lerobot_v3.py` | Writes (and optionally pushes) the LeRobot v3.0 dataset with per-episode sentences. |
| 3 | `finetune_smolvla.sh` | Sets up a Python 3.12 environment on the pod and fine-tunes SmolVLA. |
| 4 | `watch_and_save.sh` | Uploads checkpoints to the Hub every 10 min; stops the pod when training ends. |
| 5 | `offline_eval.py` | Predicted vs real action chunks; instruction-sensitivity test. |
| 6 | `mujoco_inference.py` | Closed-loop rollouts, dwell-based scoring, `--sanity` mode for the sim loop, `--trace` for paths. |
| 7 | `plot_trace.py` | Top-down plot of end-effector paths against the bowls. |

## Limitations
- **Simulation only.** No policy has run on a real robot.
- **The gripper joint is a phantom in this MuJoCo model** (no jaw geometry), so bricks are never grasped or lifted. Success is
  trajectory-level sorting (which bowl the arm settles at), **not** pick-and-place.
- **The bowls look identical and are always in the same place**, and the scene is the same in every episode. The model therefore
  cannot be identifying bowls by sight; it has learned a mapping from each sentence to a location. Showing visual grounding would
  need distinctly coloured bowls and a swap test.
- **The learning rate (1e-5) was not tuned** and is below SmolVLA's default (1e-4). Gains stopped between 8k and 12k steps; whether
  that is the learning rate or the variability of human demos is untested.
- Evaluation sample sizes so far are small; treat all rates as indicative.

## Links
- Dataset: https://huggingface.co/datasets/Sadrev25/so101_duplo_mujoco_456_v3
- Checkpoints (8k and 12k): https://huggingface.co/Sadrev25/smolvla_so101_duplo_ckpts  *(make public before sharing)*

## Reproduce
```bash
python replay_demos.py                                   # needs raw demos + residual_model.pt
python rebuild_lerobot_v3.py --push                      # build + upload the dataset
export HF_TOKEN=...                                      # never commit; see docs/RUNBOOK.md
bash finetune_smolvla.sh                                 # on the GPU pod
python offline_eval.py --ckpt <ckpts>/checkpoints/012000/pretrained_model
python mujoco_inference.py --ckpt <ckpts>/checkpoints/012000/pretrained_model \
    --episodes 30 --substeps 1 --max-steps 450 --stop-on-dwell --out results.csv
```
Tested with LeRobot 0.7.0, Python 3.12, MuJoCo.

## Acknowledgements
SmolVLA and LeRobot (Hugging Face), MuJoCo and MuJoCo Menagerie (Google DeepMind).
