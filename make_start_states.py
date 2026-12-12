"""
make_start_states.py - save the first joint state of every raw demo as ONE small file.

The raw demos are about 5 GB; evaluating a policy only needs where each demo starts. The output keeps the
same (sorted) demo order that mujoco_inference.py uses, so the same --seed picks the same start poses with or
without the raw demos.

Usage:
  python make_start_states.py ~/robot_learning/so101_mujoco/visual_dataset assets/start_states.npy
"""

import glob
import os
import sys

import numpy as np


def main(demo_dir, out_path):
    eps = sorted(glob.glob(os.path.join(os.path.expanduser(demo_dir), "episode_*")))
    eps = [e for e in eps if os.path.exists(os.path.join(e, "states.npy"))]
    if not eps:
        raise SystemExit(f"No episode_*/states.npy found in {demo_dir}")
    starts = np.stack([np.load(os.path.join(e, "states.npy"))[0] for e in eps]).astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.save(out_path, starts)
    print(f"saved {starts.shape} start poses (radians) -> {out_path}")
    print(f"first demo: {os.path.basename(eps[0])}   last demo: {os.path.basename(eps[-1])}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
