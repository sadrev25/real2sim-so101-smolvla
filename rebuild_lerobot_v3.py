"""
Rebuild the SO-101 MuJoCo sorting dataset in LeRobot v3.0 format (lerobot >= 0.7).

Why: the earlier converter wrote the old v2.0 layout, which LeRobot 0.7.0 refuses to read.
This script uses LeRobot's own writer, so the on-disk format is always valid.

Inputs (already on your laptop):
  ~/robot_learning/so101_mujoco/visual_dataset/episode_NNN/{frames/frame_XXXX.png, states.npy, actions.npy}
  ~/robot_learning/so101_mujoco/lerobot_dataset/meta/episodes.jsonl   (per-episode task text from the last convert)

Output:
  ~/robot_learning/so101_mujoco/lerobot_v3/   (and optionally pushed to the Hub)

Usage (inside the lerobot venv):
  python rebuild_lerobot_v3.py --max-episodes 5        # quick rehearsal
  python rebuild_lerobot_v3.py                         # full build, local only
  python rebuild_lerobot_v3.py --push                  # full build + upload to the Hub
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

ROOT = Path.home() / "robot_learning/so101_mujoco"
SRC = ROOT / "visual_dataset"
OLD_META = ROOT / "lerobot_dataset/meta/episodes.jsonl"
DST = ROOT / "lerobot_v3"

REPO_ID = "Sadrev25/so101_duplo_mujoco_456_v3"
FPS = 30
# SmolVLA's base model names its cameras camera1/2/3, so use camera1 for our single overhead camera.
CAMERA_KEY = "observation.images.camera1"
JOINTS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]


def load_tasks():
    """Task sentence per episode (same order as visual_dataset sorted episode folders)."""
    tasks = []
    with open(OLD_META) as f:
        for line in f:
            rec = json.loads(line)
            tasks.append(rec["tasks"][0])
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--repo-id", default=REPO_ID)
    args = ap.parse_args()

    episode_dirs = sorted(d for d in SRC.glob("episode_*") if (d / "states.npy").exists())
    tasks = load_tasks()
    assert len(tasks) == len(episode_dirs), (
        f"task list ({len(tasks)}) and episode folders ({len(episode_dirs)}) differ - "
        "re-run convert_to_lerobot.py first"
    )
    if args.max_episodes:
        episode_dirs = episode_dirs[: args.max_episodes]
    print(f"Episodes to write: {len(episode_dirs)}")

    if DST.exists():
        shutil.rmtree(DST)

    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": JOINTS},
        "action": {"dtype": "float32", "shape": (6,), "names": JOINTS},
        CAMERA_KEY: {"dtype": "video", "shape": (128, 128, 3), "names": ["height", "width", "channels"]},
    }

    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=FPS,
        features=features,
        root=DST,
        robot_type="so101",
        use_videos=True,
        image_writer_threads=4,
    )

    counts = {}
    total = 0
    for i, ep_dir in enumerate(episode_dirs):
        states = np.load(ep_dir / "states.npy").astype(np.float32)
        actions = np.load(ep_dir / "actions.npy").astype(np.float32)
        frame_files = sorted((ep_dir / "frames").glob("frame_*.png"))
        T = min(len(states), len(actions), len(frame_files))
        if T != len(states) or T != len(frame_files):
            print(f"  note: episode {i}: states={len(states)} frames={len(frame_files)} -> using {T}")
        task = tasks[i]
        counts[task] = counts.get(task, 0) + 1

        for t in range(T):
            img = np.asarray(Image.open(frame_files[t]).convert("RGB"), dtype=np.uint8)  # (128,128,3)
            ds.add_frame(
                {
                    "observation.state": states[t],
                    "action": actions[t],
                    CAMERA_KEY: img,
                    "task": task,
                }
            )
        ds.save_episode()
        total += T
        if i % 25 == 0:
            print(f"  episode {i + 1}/{len(episode_dirs)}  frames so far: {total}")

    ds.finalize()

    print(f"\nDone: {len(episode_dirs)} episodes, {total} frames -> {DST}")
    for task, n in counts.items():
        print(f"  {n:4d} episodes: {task}")

    if args.push:
        print("\nPushing to the Hub ...")
        ds.push_to_hub()
        print(f"Pushed: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
