"""
offline_eval.py - numeric check that a SmolVLA checkpoint learned from YOUR dataset.
No simulator needed. Compares the model's predicted 30-step action chunk with the real demo
actions on frames from the training set, and tests whether the language instruction matters.

Run (lerobot venv, nothing else heavy open - the model needs ~3-4 GB RAM on CPU):
  python offline_eval.py --ckpt ~/robot_learning/so101_mujoco/ckpts/checkpoints/012000/pretrained_model
  python offline_eval.py --ckpt .../008000/pretrained_model --episodes 12
  # CONTROL (not fine-tuned): weights from the base model, config + normalisation from your checkpoint
  python offline_eval.py --ckpt .../012000/pretrained_model --weights lerobot/smolvla_base

What you get (all in degrees, lower = better):
  model      : mean |predicted action - real demo action| over the 30-step chunk
  hold       : baseline "stay where you are" (repeat the current joint state)
  mean-act   : baseline "always output the dataset's average action"
  -> if model << hold and mean-act, it learned the task dynamics from your data.
  language   : how much the predicted chunk changes when only the task sentence changes
               (0 = ignores language; several degrees = uses it).
  target-aware: at ~85% of an episode, does the predicted END of the chunk land closer to
               the correct bowl's real final pose than to the other bowls' (via demo end poses)?
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path.home() / "robot_learning/so101_mujoco"
REPO_ID = "Sadrev25/so101_duplo_mujoco_456_v3"
DATASET_ROOT = ROOT / "lerobot_v3"
CAMERA_KEY = "observation.images.camera1"
TASKS = [
    "pick the duplo brick and place it in the normal bowl",
    "pick the duplo brick and place it in the marked bowl",
    "pick the duplo brick and place it in the discard bowl",
]
RAD2DEG = 180.0 / np.pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", default=None, help="load model weights from here (e.g. lerobot/smolvla_base) instead of --ckpt; config + processors still come from --ckpt")
    ap.add_argument("--episodes", type=int, default=9, help="how many demo episodes to sample")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    ckpt = str(Path(args.ckpt).expanduser())
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # which dataset was this checkpoint trained on?
    tc = Path(ckpt) / "train_config.json"
    if tc.exists():
        cfg = json.load(open(tc))
        print("trained on dataset:", cfg.get("dataset", {}).get("repo_id"), "| steps:", cfg.get("steps"))

    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = device
    policy = SmolVLAPolicy.from_pretrained(args.weights or ckpt, config=cfg).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=policy.config, pretrained_path=ckpt,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    H = policy.config.n_action_steps

    ds = LeRobotDataset(REPO_ID, root=DATASET_ROOT)
    meta = ds.meta.episodes
    n_eps = len(meta)
    rng = np.random.default_rng(args.seed)
    all_act = np.array(ds.hf_dataset["action"], dtype=np.float32)
    mean_act = all_act.mean(0)

    # end pose of every episode, grouped by its task sentence (for the target-aware test)
    ends = {t: [] for t in TASKS}
    for e in range(n_eps):
        row = meta[e]
        a, b = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        task = ds[a]["task"]
        if task in ends:
            ends[task].append(np.array(ds.hf_dataset[b - 1]["action"], dtype=np.float32))
    centers = {t: np.mean(v, 0) for t, v in ends.items() if v}

    def predict(idx, task):
        item = ds[idx]
        obs = {
            CAMERA_KEY: item[CAMERA_KEY].float(),
            "observation.state": item["observation.state"].float(),
            "task": task,
        }
        with torch.no_grad():
            chunk = policy.predict_action_chunk(pre(obs))
            chunk = post(chunk)
        return chunk.reshape(-1, chunk.shape[-1]).cpu().numpy()[:H]      # (H, 6) radians

    err_model, err_hold, err_mean, lang_spread, aware = [], [], [], [], []
    picks = rng.choice(n_eps, size=min(args.episodes, n_eps), replace=False)
    for k, e in enumerate(picks):
        row = meta[int(e)]
        a, b = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        task = ds[a]["task"]
        acts = np.array(ds.hf_dataset[a:b]["action"], dtype=np.float32)
        for frac in (0.1, 0.5, 0.85):
            t = min(int(frac * (b - a)), b - a - 2)
            pred = predict(a + t, task)
            L = min(H, len(acts) - t)
            gt = acts[t:t + L]
            state = np.array(ds.hf_dataset[a + t]["observation.state"], dtype=np.float32)
            err_model.append(np.abs(pred[:L, :5] - gt[:, :5]).mean() * RAD2DEG)     # skip phantom gripper
            err_hold.append(np.abs(state[None, :5] - gt[:, :5]).mean() * RAD2DEG)
            err_mean.append(np.abs(mean_act[None, :5] - gt[:, :5]).mean() * RAD2DEG)
            if frac == 0.85 and len(centers) == 3:
                end = pred[-1, :5]
                d = {tt: np.abs(end - c[:5]).mean() * RAD2DEG for tt, c in centers.items()}
                aware.append(min(d, key=d.get) == task)
            if frac == 0.5:
                others = [predict(a + t, tt)[:L, :5] for tt in TASKS]
                spread = np.mean([np.abs(others[i] - others[j]).mean()
                                  for i in range(3) for j in range(i + 1, 3)]) * RAD2DEG
                lang_spread.append(spread)
        print(f"  episode {k + 1}/{len(picks)} done")

    print("\n============ OFFLINE CHECK ============")
    print(f"checkpoint: {args.ckpt}")
    print(f"weights   : {args.weights or args.ckpt}")
    print(f"samples   : {len(err_model)} chunks from {len(picks)} training episodes")
    print(f"model      mean |action error| : {np.mean(err_model):6.2f} deg")
    print(f"hold-still baseline            : {np.mean(err_hold):6.2f} deg")
    print(f"mean-action baseline           : {np.mean(err_mean):6.2f} deg")
    print(f"language sensitivity (spread)  : {np.mean(lang_spread):6.2f} deg  (0 = ignores the sentence)")
    if aware:
        print(f"chunk end closest to correct bowl's end pose: {sum(aware)}/{len(aware)}")
    ratio = np.mean(err_model) / max(np.mean(err_hold), 1e-6)
    print(f"\nmodel error is {ratio:.0%} of the hold-still baseline "
          f"-> {'learned something real' if ratio < 0.6 else 'weak - barely better than doing nothing'}")


if __name__ == "__main__":
    main()
