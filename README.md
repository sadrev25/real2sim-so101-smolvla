# Real-to-Sim SO-101: from teleoperation demos to a fine-tuned vision-language-action policy

[![docker](https://github.com/sadrev25/real2sim-so101-smolvla/actions/workflows/docker.yml/badge.svg)](https://github.com/sadrev25/real2sim-so101-smolvla/actions/workflows/docker.yml)

A data-to-policy pipeline for a robot arm, built and run on a small budget. 456 real teleoperation demos of an SO-101 arm are
replayed in MuJoCo with a learned physics correction, converted into a LeRobot dataset, used to post-train **SmolVLA** (a
450M-parameter vision-language-action model) on one rented A100, and evaluated in closed loop against a not-fine-tuned control.
The policy runs behind a seeded, scripted evaluation loop and ships as a pinned Docker image, so the results can be reproduced
by anyone.

```
real teleop demos (456) ─▶ MuJoCo replay + learned residual physics ─▶ camera frames, states, actions
   ─▶ LeRobot v3 dataset (HF Hub) ─▶ SmolVLA fine-tune (1× A100, ~3.2 h, ~$7) ─▶ offline + closed-loop evaluation
```

**Task:** sort a Duplo brick into one of three bowls (*normal / marked / discard*), selected by a sentence such as
"pick the duplo brick and place it in the marked bowl".

## Highlights

| | |
|---|---|
| Data | 456 real demos → 105,871 frames (128×128 overhead camera, 6-D joint state and action) |
| Sim fidelity | Replayed demos are tracked to **0.92° mean joint error** with a learned residual physics correction |
| Fine-tuning effect | Offline action error **16.74° → 9.80° (−41%)** compared with the base SmolVLA, which is worse than standing still (13.14°) |
| Closed loop | The first bowl the arm held matched the instruction in **4 of 6** episodes (chance: 1 in 3) |
| Cost | One A100 80 GB, **≈3.2 h, ≈$7** for 12,000 steps |
| Reproducibility | Pinned **Docker image** (CPU, headless): one command downloads the checkpoint and runs the closed-loop evaluation in the same MuJoCo scene. CI builds it and runs a smoke test on every push |

## Results

### Before vs after fine-tuning (offline)

Predicted 30-step action chunks compared with the real demo actions: 27 chunks from 9 training episodes, the same chunks for
every row. Error is the mean absolute difference over joints 1–5, in degrees (lower is better).

| Predictor | Action error | Relative to hold-still | Language sensitivity | Chunk end nearest the correct bowl |
|---|---|---|---|---|
| SmolVLA base (not fine-tuned) | 16.74° | 127% | 9.39° | 2/9 |
| **SmolVLA fine-tuned, 12k steps** | **9.80°** | **75%** | 6.47° | **5/9** |
| SmolVLA fine-tuned, 8k steps | 10.06° | 77% | 6.78° | 5/9 |
| Hold-still baseline | 13.14° | 100% | – | – |
| Mean-action baseline | 22.05° | 168% | – | – |

- Fine-tuning moved the model from worse than doing nothing to clearly better, and cut the error by 41%.
- *Language sensitivity* is how much the predicted chunk changes when only the sentence changes. The base model also reacts to
  the sentence (9.39°), but its output does not move toward the right bowl (2/9, no better than chance at 3/9). After
  fine-tuning, the sentence steers the arm to the right place more often (5/9).
- 8k and 12k are indistinguishable at this sample size (0.26° apart); 8k would have saved about 1.1 GPU-hours (≈$2.40).

### Closed loop in MuJoCo

12k checkpoint, 6 episodes, each given one of the three sentences. An episode counts as a success when the **first bowl the arm
holds for ≥15 steps is the target bowl**.

| Target | Success |
|---|---|
| normal | 1/2 |
| marked | 1/2 |
| discard | 2/2 |
| **All** | **4/6** (95% interval ≈ 30–90%; chance = 1/3) |

Six episodes are too few to quote a rate with confidence, so the evaluation scripts are built for larger runs (see
[Reproduce](#reproduce)): 30+ episodes, a not-fine-tuned control with the same seed, and a paired comparison.

### Evaluation notes

Finding a flaw in my own scoring rule changed the results, so it is documented here:
- Scoring "where does the arm end" gave 2/3, then 2/6. Letting episodes run longer (450 steps) gave **0/6**, because the policy has
  no learned "stop" (the demos end at the bowl) and drifts away after arriving. End-of-episode scoring was measuring the cut-off
  time, not the policy.
- The dwell-based metric above does not depend on episode length. `--stop-on-dwell` ends an episode once a bowl is reached.
- The policy samples noise when it plans (flow matching): the same start and sentence gave one success and one failure.
  `mujoco_inference.py` seeds it, so runs are repeatable and a control run sees identical start poses.

## Problems met and how they were debugged

The numbers above exist because of these fixes. Each row is a real failure, how it was found, and what changed.

| Problem | How it showed up | How it was debugged | Fix and effect |
|---|---|---|---|
| **Replayed demos did not match the real arm** | Simulated joints drifted from the recorded joint trajectories | Swept the physics sub-steps per control step and measured joint error on replayed demos: 1 sub-step gave 0.92°, 5 gave 1.14°, 17 gave 1.67° | 1 sub-step plus a learned residual correction: **0.92° mean joint error** on replay |
| **The gripper cannot grasp** | No brick was ever lifted, whatever the policy did | Inspected the MuJoCo model: the gripper joint has no jaw geometry, so contact and friction never act on the brick | Defined success at the trajectory level (which bowl the arm settles in) and stated it in the README, rather than reporting a pick-and-place rate that the sim cannot produce |
| **The scoring rule was measuring the cut-off time** | "Where does the arm end" gave 2/3, then 2/6; letting episodes run to 450 steps gave 0/6 | Plotted end-effector paths against the bowl positions (`plot_trace.py`): the arm reached the right bowl, then drifted away, because the demos end at the bowl and the policy never learned to stop | Dwell-based metric (first bowl held for 15 steps) with `--stop-on-dwell`: independent of episode length, **4/6** |
| **Same start, same sentence, different result** | One success and one failure for identical inputs | Recognised that flow matching samples noise at inference | Seeded the sampler, so runs are repeatable and a control run sees identical start poses |
| **Is the "base model" control really a different model?** | A control that silently loads the same weights would show no difference | Ran the control offline first and checked that its error (16.74°) differs from the fine-tuned model (9.80°) | `--weights` loads other weights under the same config and normalisation; paired comparison with a sign test |
| **Training data and library version disagreed** | The fine-tuning job rejected the dataset | Read the LeRobot 0.7 loader: it needs dataset format v3.0 and Python 3.12 | Rebuilt the dataset as v3.0 and pinned the environment |
| **A rented GPU is easy to lose** | Pod storage and run time are not guaranteed | Planned for it | Checkpoints stream to the Hub every 10 min and the pod stops itself when training ends |
| **Evaluation on a 7 GB laptop** | Process killed by the out-of-memory killer | Checked memory use per process | Freed memory before long runs; large sweeps are scripted to run unattended |
| **Docker image looked fine locally and was not portable** | A scene file contained an absolute path to my home directory; `.gitignore` would have excluded `residual_model.pt` from the image | Grepped the assets for absolute paths and ran `git check-ignore` on every file the image needs, before building | Relative include, an explicit un-ignore rule, pinned versions, and CI that builds the image and runs a smoke test on every push |

## Compute, cost and setup

| Item | Value |
|---|---|
| GPU | 1× A100 SXM 80 GB, rented per second (RunPod), ≈$2.20/h |
| Speed / memory | ≈0.96 s/step, ≈18 GB VRAM at batch 64 (the GPU, not data loading, is the bottleneck) |
| Training run | 12,000 steps ≈ 3.2 h ≈ $7 (earlier pod time and failed attempts not counted) |
| Evaluation hardware | 7 GB RAM laptop, CPU only: ≈3 min per 250-step episode, so large sweeps belong on a rented GPU |

The step-by-step setup, with the problems actually hit and how they were solved, is in **[docs/RUNBOOK.md](docs/RUNBOOK.md)**.
Lessons that generalise:
- Keep the dataset format in step with the library version (LeRobot 0.7 needs v3.0 and Python ≥ 3.12).
- Never rely on the pod's disk: stream checkpoints to the Hub during training and stop the pod automatically.
- Seed the policy's sampling noise, and pick a scoring rule that does not depend on episode length.
- Keep tokens in environment variables only, use read-only tokens where possible, and revoke temporary ones.

## What this demonstrates

- **Post-training a VLA:** fine-tuning SmolVLA on a new robot and a new language-conditioned task, with a base-model control and a
  41% reduction in offline action error.
- **Data engineering:** real demos to a versioned, published LeRobot dataset, with language labels recovered from the data itself
  (forward kinematics of each demo's end pose, clustered into three bowls: 133 normal / 176 marked / 147 discard).
- **Physics fidelity work:** choosing sub-step settings from measurement and adding a learned residual correction (0.92°).
- **Evaluation that holds up:** baselines, seeding, confidence intervals, paired tests, and a scoring rule that was revised after
  it proved misleading.
- **Deployment hygiene:** a scripted GPU setup, automatic checkpoint upload, a pinned container with CI, and a documented runbook
  with cost accounting.

## Scope and known limits

- **Scope:** every rollout runs in the MuJoCo scene; no physical robot is involved in this project.
- **The gripper joint is a phantom in this MuJoCo model** (no jaw geometry), so bricks are never grasped or lifted. Success means
  trajectory-level sorting (which bowl the arm settles at), **not** pick-and-place.
- **The bowls look identical and are always in the same place**, and the scene is the same in every episode. The model therefore
  cannot be identifying bowls by sight: it has learned a mapping from each sentence to a location. Showing visual grounding needs
  distinctly coloured bowls and a swap test.
- **The learning rate (1e-5) was not tuned** and is below SmolVLA's default (1e-4). Whether the gain stopping between 8k and
  12k steps comes from the learning rate or from the variability of human demos is untested.
- The offline comparison uses training episodes, and the closed-loop sample is small (n = 6).

## Next

30+ closed-loop episodes per setting, including the not-fine-tuned control; residual correction on vs off; a learning-rate
ablation at 1e-4; data-efficiency runs (50 / 100 / 200 / 456 demos); coloured bowls for a visual-grounding test.

## Run it yourself (Docker)

Anyone can run the policy in the same MuJoCo scene, with the same seeded start poses, without installing anything else.
The image is CPU-only with software rendering (OSMesa), so it needs no GPU or display.

```bash
docker build -t so101-smolvla-sim .

# 3 closed-loop episodes with the fine-tuned 12k checkpoint (downloaded from the Hub on first run)
docker run --rm -v "$PWD/out:/out" so101-smolvla-sim eval --episodes 3

# the not-fine-tuned control: same config and normalisation, base weights, same seed
docker run --rm -v "$PWD/out:/out" so101-smolvla-sim eval --episodes 3 --weights lerobot/smolvla_base --out /out/base.csv

# compare two result files (95% intervals, per-task table, paired sign test)
docker run --rm -v "$PWD/out:/out" so101-smolvla-sim compare "fine-tuned=/out/results.csv" "base=/out/base.csv"
```

On a CPU, one control step takes about 0.7-1 s, so an episode of 450 steps takes roughly 5 minutes. Results are written to
`out/`. Options, GPU use and how to swap in your own checkpoint (`--ckpt`, `--hub-repo`, `--hub-revision`) are in
[docs/DOCKER.md](docs/DOCKER.md). Versions are pinned in `requirements.txt` (LeRobot 0.7.0, MuJoCo 4.1.0, PyTorch 2.15.0).

This makes the *simulation* result reproducible. It is not evidence of sim-to-real transfer.

## Repository

| Script | What it does |
|---|---|
| `replay_demos.py` | Replays each real demo in MuJoCo with the residual correction; records frames, states, actions. |
| `rebuild_lerobot_v3.py` | Writes (and optionally pushes) the LeRobot v3.0 dataset with per-episode sentences. |
| `finetune_smolvla.sh` | Sets up a Python 3.12 environment on the pod and fine-tunes SmolVLA. |
| `watch_and_save.sh` | Uploads checkpoints to the Hub every 10 min and stops the pod when training ends. |
| `offline_eval.py` | Predicted vs real action chunks; instruction-sensitivity test; `--weights` for a control model. |
| `mujoco_inference.py` | Closed-loop rollouts, dwell-based scoring, `--sanity` mode for the sim loop, `--weights` for a control, `--trace` for paths. |
| `compare_results.py` | Turns per-episode CSVs into tables with 95% intervals, per-task results and a paired comparison. |
| `plot_trace.py` | Top-down plot of end-effector paths against the bowls. |
| `Dockerfile`, `entrypoint.sh`, `requirements.txt` | Pinned CPU image with `eval` and `compare` commands. |
| `assets/` | SO-101 scene (MuJoCo Menagerie, Apache-2.0), residual physics model, 456 seeded start poses. |
| `make_start_states.py`, `prepare_assets.sh` | Rebuild `assets/` from the raw demos. |
| `.github/workflows/docker.yml` | CI: builds the image and runs a short smoke test. |

## Reproduce

```bash
python replay_demos.py                                   # needs raw demos + residual_model.pt
python rebuild_lerobot_v3.py --push                      # build and upload the dataset
export HF_TOKEN=...                                      # never commit; see docs/RUNBOOK.md
bash finetune_smolvla.sh                                 # on the GPU pod

CK=<ckpts>/checkpoints/012000/pretrained_model

# offline: fine-tuned vs base model (same config + normalisation, different weights)
python offline_eval.py --ckpt $CK
python offline_eval.py --ckpt $CK --weights lerobot/smolvla_base

# closed loop: fine-tuned vs base model, same seed (paired episodes)
python mujoco_inference.py --ckpt $CK --episodes 30 --substeps 1 --max-steps 450 --stop-on-dwell --out results_ft.csv
python mujoco_inference.py --ckpt $CK --weights lerobot/smolvla_base \
    --episodes 30 --substeps 1 --max-steps 450 --stop-on-dwell --out results_base.csv
python compare_results.py "fine-tuned 12k=results_ft.csv" "base, not fine-tuned=results_base.csv"
```
Tested with LeRobot 0.7.0, Python 3.12, MuJoCo 4.1.0. The Docker image pins the same versions.

## Links

- Dataset: https://huggingface.co/datasets/Sadrev25/so101_duplo_mujoco_456_v3
- Checkpoints (8k and 12k): https://huggingface.co/Sadrev25/smolvla_so101_duplo_ckpts

## Acknowledgements

[SmolVLA](https://huggingface.co/lerobot/smolvla_base) and [LeRobot](https://github.com/huggingface/lerobot) by Hugging Face;
the SO-101 arm by TheRobotStudio; the SO-101 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

Author: Mukesh Sadhasivam · [GitHub](https://github.com/sadrev25)
