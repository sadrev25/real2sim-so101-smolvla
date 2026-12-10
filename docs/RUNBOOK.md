# Runbook: fine-tuning SmolVLA on a rented GPU (what worked, what broke)

Written from a real run. Costs and speeds are measured where stated; everything else is marked as such.

## 0. Before you rent anything
1. **Build and verify the dataset locally first.** Load it back from the Hub (`LeRobotDataset("<user>/<name>")`) and print
   episode/frame counts and one task string. A broken dataset found after renting a GPU is wasted money.
2. **Rehearse the training command on CPU for 2 steps** (`--steps=2`, `--policy.device=cpu`, small batch). It catches wrong flags,
   missing cameras and shape errors for free. (Here: ≈120 s/step on CPU, enough to prove it runs.)
3. **Check versions.** LeRobot 0.7.x needs **dataset format v3.0** and **Python ≥ 3.12**.

## 1. Dataset format (problem: `BackwardCompatibilityError`)
Symptom: a dataset written in the old v2.0 layout (episodes.jsonl, tasks.jsonl, per-episode parquet) is refused by LeRobot 0.7.
Fix: rebuild it with the library's own writer (`LeRobotDataset.create` → `add_frame` → `save_episode` → `finalize` → `push_to_hub`),
never by hand-writing metadata. See `rebuild_lerobot_v3.py`. Name the camera `observation.images.camera1` so it matches SmolVLA's
base configuration.

## 2. Renting the pod (RunPod, as used here)
- Pick the GPU by VRAM need, not by name. Measured: batch 64 used ≈18 GB, so a 24 GB card is plausible (untested); A100 80 GB was used.
- Use an Ubuntu + CUDA template and ≥ 60 GB disk. The template shipped Python 3.10, so the script creates its own Python 3.12 venv
  with `uv` (`uv venv /workspace/venv --python 3.12`).
- Connect through the **Jupyter terminal** (HTTP service on port 8888); no SSH key is needed. Close the browser tab freely if the
  job runs under `nohup`.
- **Do not "stop" a pod mid-project.** After a stop, the GPU was no longer available and the pod could not be resumed. Terminate and
  redeploy instead, and keep everything that matters on the Hub.

## 3. Authentication
- Use `export HF_TOKEN=...` typed into the terminal. Never put a token in a script, a repo or a chat.
- Read access is enough for downloading a private dataset. Writing checkpoints needs a **write** token; create it only for that
  and revoke it afterwards. Test with `hf auth whoami` and a trivial `create_repo(..., exist_ok=True)` before relying on it.
- A token pasted anywhere public must be treated as leaked: revoke it.

## 4. Training command (the part that matters)
See `finetune_smolvla.sh`. Points that caused errors or surprises:
- `--policy.n_action_steps` must be ≤ `--policy.chunk_size`.
- `--policy.empty_cameras=2` pads the two cameras the dataset does not have (base model expects three).
- The learning-rate flag is `--policy.optimizer_lr`. The default is 1e-4; this run used 1e-5 without tuning (see README).
- `--policy.push_to_hub=false`, otherwise training asks for a repo id.
- The learning-rate schedule is scaled to `--steps` at start, so changing the step count means restarting.
- Run with `nohup ... > train.log 2>&1 &` and read the log with `tail -c 400 train.log`.

Measured: 0.96 s/step, 18 GB VRAM, loss 0.66 → 0.31 within 700 steps.

## 5. Do not lose checkpoints, do not pay for idle time
Checkpoints are written to the pod's disk only. Two risks: credit runs out mid-run, or training finishes while you are away and the pod keeps billing.
`watch_and_save.sh` runs beside training: every 10 minutes it uploads the checkpoints folder to a private Hub repo, and after training ends
it does a final upload and stops the pod (`runpodctl stop pod $RUNPOD_POD_ID`; check in the console that it actually stopped).
Worst-case loss when credit runs out: about 40 minutes of progress (save interval + upload interval).

## 6. Evaluation on a small laptop
- A 450M model on CPU needs ≈4–6 GB at peak. On a 7 GB machine, close the browser first (`free -h` should show ≥ 5 GB available),
  or the process is killed ("Killed" = out of memory).
- Download only the checkpoints you need: `hf download <repo> --include "checkpoints/012000/pretrained_model/*"` (one `--include` per command).
- ≈3 min per 250-step episode on CPU. For 30 episodes × several settings, rent a GPU for an hour instead (≈$1).
- Validate the simulator loop before judging the model: `mujoco_inference.py --sanity` replays demo actions and reports joint tracking error.
  One physics step per control step with the residual correction was best (0.92° vs 1.14° at 5 steps and 1.67° at 17).

## 7. Scoring pitfalls (these changed the conclusions)
- **Do not score by the final position at a fixed time** if the policy has no stop behaviour: the result then depends on when you cut the episode.
  Use "first bowl held for N steps" and end the episode there.
- **Seed the policy's sampling noise** (flow matching draws random noise), or identical runs disagree.
- Report sample sizes and intervals; 6 episodes cannot support a percentage.

## 8. Cost sheet (this project)
| Item | Cost |
|---|---|
| Fine-tune, 12k steps on A100 (≈3.2 h × ≈$2.20) | ≈ $7 |
| Earlier pod time and failed starts | not measured |
| Laptop evaluation | $0 (slow) |
| Planned: 30-episode sweeps on a rented GPU | ≈ $1 per hour (estimate) |
