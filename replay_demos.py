"""
replay_demos.py
Replays 456 real teleop demos in MuJoCo (with residual correction),
records overhead camera at every step, saves visual dataset for BC training.

Output: visual_dataset/
  episode_000/
    frames/  frame_0000.png, frame_0001.png, ...
    states.npy   shape (T, 6) — joint angles in radians
    actions.npy  shape (T, 6) — actions in radians
  episode_001/
  ...
"""

import glob, os, numpy as np, pandas as pd, torch, torch.nn as nn
import mujoco, mujoco.renderer
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR   = os.path.expanduser("~/robot_learning/so101_mujoco/data/dlsj-canonical/duplo_teleop_cal2_rgb_456/data")
MODEL_PATH = os.path.expanduser("~/robot_learning/mujoco_menagerie/robotstudio_so101/inspection_scene.xml")
RESIDUAL   = os.path.expanduser("~/robot_learning/so101_mujoco/residual_model.pt")
OUT_DIR    = os.path.expanduser("~/robot_learning/so101_mujoco/visual_dataset")
IMG_W, IMG_H = 128, 128   # camera resolution
DEG2RAD      = np.pi / 180.0

# ── Load residual model ────────────────────────────────────────────────────────
class ResidualModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 6)
        )
    def forward(self, x): return self.net(x)

ckpt    = torch.load(RESIDUAL, weights_only=False)
res_net = ResidualModel()
res_net.load_state_dict(ckpt["model_state"])
res_net.eval()

def apply_residual(qpos6, ctrl6):
    x  = np.concatenate([qpos6, ctrl6]).astype(np.float32)
    xn = (x - ckpt["X_mean"]) / ckpt["X_std"]
    with torch.no_grad():
        dn = res_net(torch.FloatTensor(xn)).numpy()
    delta_deg = dn * ckpt["Y_std"] + ckpt["Y_mean"]
    return delta_deg * DEG2RAD   # correction in radians

# ── Load MuJoCo ────────────────────────────────────────────────────────────────
mj_model  = mujoco.MjModel.from_xml_path(MODEL_PATH)
mj_data   = mujoco.MjData(mj_model)
renderer  = mujoco.Renderer(mj_model, height=IMG_H, width=IMG_W)
CTRL_RANGE = mj_model.actuator_ctrlrange

# Find camera index (overhead camera)
cam_name = None
for i in range(mj_model.ncam):
    name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, i)
    print(f"  camera {i}: {name}")
    if cam_name is None:
        cam_name = name   # use first available camera

print(f"Using camera: {cam_name}")

# ── Load parquet data ──────────────────────────────────────────────────────────
files = sorted(glob.glob(os.path.join(DATA_DIR, "**/*.parquet"), recursive=True))
dfs   = [pd.read_parquet(f) for f in files]
df    = pd.concat(dfs, ignore_index=True).sort_values("index").reset_index(drop=True)

states_deg  = np.stack(df["observation.state"].values)   # (N, 6) degrees
actions_deg = np.stack(df["action"].values)               # (N, 6) degrees
ep_idx      = df["episode_index"].values
episodes    = sorted(df["episode_index"].unique())

print(f"Loaded {len(files)} parquet files, {len(episodes)} episodes, {len(df)} timesteps")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Replay each episode ────────────────────────────────────────────────────────
for ep_num, ep_id in enumerate(episodes):
    mask      = ep_idx == ep_id
    ep_states = states_deg[mask]    # (T, 6) degrees
    ep_acts   = actions_deg[mask]   # (T, 6) degrees
    T         = len(ep_states)

    ep_dir     = os.path.join(OUT_DIR, f"episode_{ep_num:03d}")
    frames_dir = os.path.join(ep_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    saved_states  = []
    saved_actions = []

    # Reset sim to first frame of episode
    mujoco.mj_resetData(mj_model, mj_data)
    mj_data.qpos[:6] = ep_states[0] * DEG2RAD
    mj_data.qvel[:6] = 0.0
    mujoco.mj_forward(mj_model, mj_data)

    for t in range(T):
        s_rad = ep_states[t] * DEG2RAD
        a_rad = ep_acts[t]   * DEG2RAD

        # Set state
        mj_data.qpos[:6] = s_rad
        mj_data.qvel[:6] = 0.0
        mujoco.mj_forward(mj_model, mj_data)

        # Apply action
        for j in range(6):
            mj_data.ctrl[j] = np.clip(a_rad[j], CTRL_RANGE[j, 0], CTRL_RANGE[j, 1])
        mujoco.mj_step(mj_model, mj_data)

        # Apply residual correction
        mj_data.qpos[:6] += apply_residual(mj_data.qpos[:6].copy(), mj_data.ctrl[:6].copy())
        mujoco.mj_forward(mj_model, mj_data)

        # Render camera frame
        renderer.update_scene(mj_data, camera=cam_name)
        img = renderer.render()   # (H, W, 3) uint8

        # Save frame
        Image.fromarray(img).save(os.path.join(frames_dir, f"frame_{t:04d}.png"))

        saved_states.append(mj_data.qpos[:6].copy())    # radians
        saved_actions.append(a_rad)                      # radians

    np.save(os.path.join(ep_dir, "states.npy"),  np.array(saved_states))
    np.save(os.path.join(ep_dir, "actions.npy"), np.array(saved_actions))

    if ep_num % 50 == 0:
        print(f"Episode {ep_num:3d}/{len(episodes)} done  ({T} frames)")

print(f"\nDone. Dataset saved to {OUT_DIR}")
print(f"Total episodes: {len(episodes)}")

# Quick sanity check — show dataset size
total_frames = sum(
    len(glob.glob(os.path.join(OUT_DIR, f"episode_{i:03d}", "frames", "*.png")))
    for i in range(min(5, len(episodes)))
) * (len(episodes) // 5)
print(f"Approx total frames: ~{total_frames:,}")
