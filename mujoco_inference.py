"""
mujoco_inference.py  -  run a fine-tuned SmolVLA checkpoint in the SO-101 MuJoCo sim
(LeRobot 0.7.x API, 3-bowl sorting task).

What it does
  1. Loads a SmolVLA checkpoint (a `pretrained_model` folder) + its saved pre/post-processors.
  2. For each test episode: resets the arm to the start pose of a random demo, picks a TARGET bowl
     (normal / marked / discard, cycled evenly), gives the policy the matching language instruction,
     and runs it closed loop: camera frame + joint state -> SmolVLA -> joint targets -> sim.
  3. Optionally applies the learned residual physics correction after every control step.
  4. Scores each episode: did the end effector END at the target bowl?

Success metric (the gripper joint is a phantom in this MuJoCo model, so the brick is never really
carried; we therefore score the ARM, not the brick):
  success = at the last step, the gripperframe site is within --radius metres (XY) of the target
            bowl centre AND that bowl is the nearest of the three.
  Better metric (use this one): DWELL success = the first bowl the arm HOLDS for --dwell steps (default 15)
  is the target. Use --stop-on-dwell to end the episode there (the demos end at the bowl and the policy
  has no learned "stop", so it drifts if left running).
  Also reported: "reached_any" (came within radius of the target bowl at some point) and a
  confusion table (target bowl vs bowl the arm ended nearest to).

Usage (laptop, lerobot venv active):
  # 1) sanity check the sim loop first (no model needed): replays DEMO actions through the same loop
  python mujoco_inference.py --sanity --substeps 1
  python mujoco_inference.py --sanity --substeps 5
  python mujoco_inference.py --sanity            # auto substeps from the XML timestep

  # 2) the real test
  python mujoco_inference.py --ckpt ~/robot_learning/so101_mujoco/ckpts/checkpoints/012000/pretrained_model --episodes 3
  python mujoco_inference.py --ckpt .../008000/pretrained_model --episodes 30 --no-residual
  python mujoco_inference.py --ckpt .../012000/pretrained_model --episodes 30 --video run.gif --video-episodes 1

  # 3) CONTROL: the same pipeline with the NOT-fine-tuned base weights.
  #    --ckpt still supplies the config + pre/post-processors (your dataset's normalisation), --weights
  #    supplies the model weights. Same seed => same start poses, so the two runs are paired.
  python mujoco_inference.py --ckpt .../012000/pretrained_model --weights lerobot/smolvla_base \
      --episodes 30 --substeps 1 --max-steps 450 --stop-on-dwell --out results_base.csv
"""

import argparse
import csv
import glob
import os
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

# ── paths / constants ────────────────────────────────────────────────────────
# Every path can be overridden with an environment variable, so the same script runs on the author's laptop
# and inside the Docker image (where the scene, residual model and start poses live in /app/assets).
ROOT = Path.home() / "robot_learning/so101_mujoco"
XML_PATH = Path(os.environ.get(
    "SO101_XML", Path.home() / "robot_learning/mujoco_menagerie/robotstudio_so101/inspection_scene.xml"))
RESIDUAL_PATH = Path(os.environ.get("SO101_RESIDUAL", ROOT / "residual_model.pt"))
DEMO_DIR = Path(os.environ.get("SO101_DEMO_DIR", ROOT / "visual_dataset"))   # episode_NNN/{states.npy, actions.npy}
# 456 x 6 array: the first joint state of every demo (see make_start_states.py). If present it is used instead of
# the raw demos, which are not needed to evaluate a policy.
START_STATES = Path(os.environ.get("SO101_START_STATES", ROOT / "start_states.npy"))

IMG_SIZE = 128
FPS = 30
DEG2RAD = np.pi / 180.0
CAMERA_KEY = "observation.images.camera1"   # same key the dataset / training used

# Same three sentences used when the dataset was built (order = bowl index).
BOWLS = ["normal", "marked", "discard"]
TASKS = [
    "pick the duplo brick and place it in the normal bowl",
    "pick the duplo brick and place it in the marked bowl",
    "pick the duplo brick and place it in the discard bowl",
]
# Bowl centres (x, y) in the scene XML; used if the bodies cannot be found by name.
BOWL_XY_FALLBACK = {
    "normal": (0.222, -0.209),
    "marked": (0.235, -0.108),
    "discard": (0.220, -0.042),
}
BOWL_BODY_NAMES = {"normal": "bowl_normal", "marked": "bowl_marked", "discard": "bowl_discard"}
EE_SITE = "gripperframe"


# ── residual physics correction (identical to replay_demos.py) ───────────────
class ResidualModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 6),
        )

    def forward(self, x):
        return self.net(x)


def load_residual(path):
    ck = torch.load(path, weights_only=False)
    net = ResidualModel()
    net.load_state_dict(ck["model_state"])
    net.eval()

    def apply(qpos6, ctrl6):
        x = np.concatenate([qpos6, ctrl6]).astype(np.float32)
        xn = (x - ck["X_mean"]) / ck["X_std"]
        with torch.no_grad():
            dn = net(torch.FloatTensor(xn)).numpy()
        return (dn * ck["Y_std"] + ck["Y_mean"]) * DEG2RAD   # radians

    return apply


# ── simulation wrapper ───────────────────────────────────────────────────────
class Sim:
    def __init__(self, use_residual=True, substeps=None, camera=None):
        self.model = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.data = mujoco.MjData(self.model)
        self.ctrl_range = self.model.actuator_ctrlrange.copy()

        # camera: replay_demos.py used the FIRST camera in the model, so do the same by default
        if camera is None:
            camera = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_CAMERA, 0)
        self.camera = camera
        self.renderer = mujoco.Renderer(self.model, height=IMG_SIZE, width=IMG_SIZE)
        self.big_renderer = None   # created lazily for videos

        dt = self.model.opt.timestep
        self.substeps = substeps if substeps else max(1, round(1.0 / FPS / dt))
        print(f"[sim] camera='{self.camera}'  timestep={dt}  substeps/control-step={self.substeps}")

        self.residual = load_residual(RESIDUAL_PATH) if use_residual else None
        print(f"[sim] residual correction: {'ON' if self.residual else 'OFF'}")

        self.ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE)
        if self.ee_id < 0:
            raise RuntimeError(f"site '{EE_SITE}' not found in the XML")

        # bowl centres
        self.bowl_xy = {}
        mujoco.mj_forward(self.model, self.data)
        for name in BOWLS:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, BOWL_BODY_NAMES[name])
            if bid >= 0:
                self.bowl_xy[name] = self.data.xpos[bid][:2].copy()
            else:
                self.bowl_xy[name] = np.array(BOWL_XY_FALLBACK[name])
        print("[sim] bowl XY:", {k: np.round(v, 3).tolist() for k, v in self.bowl_xy.items()})

        # free joints (bricks), for optional position jitter
        self.brick_qadr = []
        for j in range(self.model.njnt):
            if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                self.brick_qadr.append(self.model.jnt_qposadr[j])
        self.brick_home = {a: self.data.qpos[a:a + 2].copy() for a in self.brick_qadr}

    # -- state / observation
    def reset(self, start_qpos6, brick_jitter=0.0, rng=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:6] = start_qpos6
        self.data.qvel[:6] = 0.0
        self.data.ctrl[:6] = start_qpos6          # hold the start pose
        if brick_jitter > 0 and rng is not None:
            for a in self.brick_qadr:
                self.data.qpos[a:a + 2] = self.brick_home[a] + rng.uniform(-brick_jitter, brick_jitter, 2)
        mujoco.mj_forward(self.model, self.data)

    def state(self):
        return self.data.qpos[:6].astype(np.float32).copy()

    def image(self):
        self.renderer.update_scene(self.data, camera=self.camera)
        return self.renderer.render().copy()      # (128,128,3) uint8

    def big_image(self, size=320):
        if self.big_renderer is None:
            self.big_renderer = mujoco.Renderer(self.model, height=size, width=size)
        self.big_renderer.update_scene(self.data, camera=self.camera)
        return self.big_renderer.render().copy()

    def ee_xy(self):
        return self.data.site_xpos[self.ee_id][:2].copy()

    def step(self, action_rad):
        """One control step (1/FPS s): set targets, run substeps, apply residual once."""
        a = np.clip(action_rad[:6], self.ctrl_range[:6, 0], self.ctrl_range[:6, 1])
        self.data.ctrl[:6] = a
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        if self.residual is not None:
            self.data.qpos[:6] += self.residual(self.data.qpos[:6].copy(), self.data.ctrl[:6].copy())
            mujoco.mj_forward(self.model, self.data)

    # -- scoring
    def bowl_distances(self):
        p = self.ee_xy()
        return {n: float(np.linalg.norm(p - xy)) for n, xy in self.bowl_xy.items()}


# ── demo helpers ─────────────────────────────────────────────────────────────
def list_demos():
    eps = sorted(glob.glob(str(DEMO_DIR / "episode_*")))
    eps = [e for e in eps if os.path.exists(os.path.join(e, "states.npy"))]
    if not eps:
        raise SystemExit(f"No demos found in {DEMO_DIR}")
    return eps


def demo_first_state(ep_dir):
    return np.load(os.path.join(ep_dir, "states.npy"))[0].astype(np.float32)


def load_start_states():
    """Start poses for the test episodes: from start_states.npy if it exists, else from the raw demos.
    Both are in the same (sorted) demo order, so the same --seed gives the same episodes either way."""
    if START_STATES.exists():
        arr = np.load(START_STATES).astype(np.float32)
        print(f"[data] {len(arr)} start poses from {START_STATES}")
        return arr
    arr = np.array([demo_first_state(e) for e in list_demos()], dtype=np.float32)
    print(f"[data] {len(arr)} start poses from the raw demos in {DEMO_DIR}")
    return arr


def resolve_ckpt(args):
    """Local checkpoint folder, or download one from the Hugging Face Hub."""
    if args.ckpt:
        return os.path.expanduser(args.ckpt)
    from huggingface_hub import snapshot_download
    root = snapshot_download(repo_id=args.hub_repo, revision=args.hub_revision,
                             allow_patterns=[f"{args.hub_subdir}/*"])
    path = str(Path(root) / args.hub_subdir)
    print(f"[policy] checkpoint downloaded from {args.hub_repo} ({args.hub_revision or 'latest'}): {path}")
    return path


# ── sanity mode: replay DEMO actions through this exact loop (no model) ──────
def run_sanity(args):
    sim = Sim(use_residual=not args.no_residual, substeps=args.substeps, camera=args.camera)
    rng = np.random.default_rng(args.seed)
    demos = list_demos()
    picks = rng.choice(len(demos), size=min(args.episodes, len(demos)), replace=False)
    errs, ends = [], []
    for k in picks:
        st = np.load(os.path.join(demos[k], "states.npy")).astype(np.float32)
        ac = np.load(os.path.join(demos[k], "actions.npy")).astype(np.float32)
        T = min(len(st), len(ac))
        sim.reset(st[0])
        sim_states = []
        for t in range(T):
            sim.step(ac[t])
            sim_states.append(sim.state())
        sim_states = np.array(sim_states)
        # recorded states[t+1] is the state after applying action[t]
        e = np.abs(sim_states[:-1, :5] - st[1:T, :5]) / DEG2RAD       # deg, ignore phantom gripper
        errs.append(e.mean())
        ends.append(np.linalg.norm(sim_states[-1, :5] - st[-1, :5]) / DEG2RAD)
        print(f"  demo {os.path.basename(demos[k])}: mean |joint error| = {e.mean():5.2f} deg   "
              f"final-pose error = {ends[-1]:5.1f} deg")
    print(f"\nSANITY  substeps={sim.substeps} residual={'on' if sim.residual else 'off'}: "
          f"mean joint error {np.mean(errs):.2f} deg over {len(picks)} demos")
    print("Lower is better. Compare a few --substeps values and keep the lowest for the real test.")


# ── policy loading ───────────────────────────────────────────────────────────
def load_policy(ckpt, device, weights=None):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = device                      # the checkpoint was saved with device=cuda
    # weights: optional other source for the model weights (e.g. 'lerobot/smolvla_base' = NOT fine-tuned).
    # The config and the pre/post-processors (normalisation statistics) always come from ckpt, so the only
    # thing that differs between a fine-tuned run and a control run is the weights.
    policy = SmolVLAPolicy.from_pretrained(weights or ckpt, config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=ckpt,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    print(f"[policy] config/processors from {ckpt}")
    print(f"[policy] weights from {weights or ckpt}")
    print(f"[policy] chunk_size={policy.config.chunk_size}  n_action_steps={policy.config.n_action_steps}  device={device}")
    return policy, pre, post


def policy_action(policy, pre, post, img, state, task):
    obs = {
        CAMERA_KEY: torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,   # (3,H,W) in [0,1]
        "observation.state": torch.from_numpy(state),                        # (6,) radians
        "task": task,
    }
    with torch.no_grad():
        batch = pre(obs)
        action = policy.select_action(batch)      # one action; replans every n_action_steps
        action = post(action)
    return action.squeeze(0).cpu().numpy() if hasattr(action, "cpu") else np.asarray(action).squeeze()


# ── real evaluation ──────────────────────────────────────────────────────────
def run_eval(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.ckpt = resolve_ckpt(args)
    policy, pre, post = load_policy(args.ckpt, device, weights=args.weights)
    sim = Sim(use_residual=not args.no_residual, substeps=args.substeps, camera=args.camera)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)      # the policy samples noise (flow matching): seed it for repeatable runs
    starts = load_start_states()

    rows, frames_saved = [], 0
    traces = {}
    for ep in range(args.episodes):
        target = BOWLS[ep % 3]
        task = TASKS[ep % 3]
        start = starts[rng.integers(len(starts))]
        sim.reset(start, brick_jitter=args.brick_jitter, rng=rng)
        policy.reset()
        for p in (pre, post):
            if hasattr(p, "reset"):
                p.reset()

        record = ep < args.video_episodes and args.video
        gif = []
        min_d_target = 1e9
        ee_path = []
        dwell_cnt = {b: 0 for b in BOWLS}
        first_dwell, dwell_step = None, None
        t0 = time.time()
        for t in range(args.max_steps):
            a = policy_action(policy, pre, post, sim.image(), sim.state(), task)
            sim.step(a)
            ee_path.append(sim.ee_xy())
            d = sim.bowl_distances()
            min_d_target = min(min_d_target, d[target])
            for b in BOWLS:
                dwell_cnt[b] = dwell_cnt[b] + 1 if d[b] <= args.radius else 0
                if first_dwell is None and dwell_cnt[b] >= args.dwell:
                    first_dwell, dwell_step = b, t
            if record and t % 2 == 0:
                gif.append(Image.fromarray(sim.big_image()))
            if args.stop_on_dwell and first_dwell is not None:
                break

        traces[f"ep{ep}_{target}"] = np.array(ee_path)
        d = sim.bowl_distances()
        nearest = min(d, key=d.get)
        success = (nearest == target) and (d[target] <= args.radius)
        reached = min_d_target <= args.radius
        rows.append(dict(episode=ep, target=target, ended_nearest=nearest, final_dist_target=round(d[target], 4),
                         min_dist_target=round(min_d_target, 4), success=int(success), reached_any=int(reached),
                         first_dwell=first_dwell or "none", dwell_success=int(first_dwell == target)))
        print(f"ep {ep + 1:3d}/{args.episodes}  target={target:8s} ended near={nearest:8s} "
              f"dist={d[target] * 100:5.1f} cm  {'SUCCESS' if success else 'fail   '}  "
              f"| first dwell={first_dwell or 'none':8s} {'DWELL-OK' if first_dwell == target else 'dwell-miss'}  ({time.time() - t0:.0f}s)")

        if record and gif:
            path = Path(args.video).with_name(f"{Path(args.video).stem}_ep{ep}{Path(args.video).suffix or '.gif'}")
            gif[0].save(path, save_all=True, append_images=gif[1:], duration=int(2000 / FPS), loop=0)
            print(f"   saved {path}")

    # summary
    n = len(rows)
    succ = sum(r["success"] for r in rows)
    reach = sum(r["reached_any"] for r in rows)
    print("\n================ SUMMARY ================")
    print(f"checkpoint : {args.ckpt}")
    print(f"weights    : {args.weights or args.ckpt}")
    print(f"residual   : {'OFF' if args.no_residual else 'ON'}   substeps={sim.substeps}   radius={args.radius} m")
    print(f"success (ended at correct bowl): {succ}/{n} = {succ / n:.0%}")
    print(f"reached target bowl at any time: {reach}/{n} = {reach / n:.0%}")
    dw = sum(r["dwell_success"] for r in rows)
    print(f"DWELL success (first bowl held >= {args.dwell} steps is the target): {dw}/{n} = {dw / n:.0%}")
    print("confusion by first dwell (rows = target, cols = first bowl the arm held):")
    print("            " + "".join(f"{b:>9s}" for b in BOWLS) + f"{'none':>9s}")
    for tb in BOWLS:
        sub = [r for r in rows if r["target"] == tb]
        print(f"{tb:>10s}  " + "".join(f"{sum(r['first_dwell'] == b for r in sub):9d}" for b in BOWLS + ['none']))
    print("confusion (rows = target, cols = bowl the arm ended nearest):")
    print("            " + "".join(f"{b:>9s}" for b in BOWLS))
    for tb in BOWLS:
        sub = [r for r in rows if r["target"] == tb]
        print(f"{tb:>10s}  " + "".join(f"{sum(r['ended_nearest'] == b for r in sub):9d}" for b in BOWLS))

    if args.trace:
        np.savez(args.trace, bowls=np.array([sim.bowl_xy[b] for b in BOWLS]), **traces)
        print(f"end-effector XY paths -> {args.trace}  (use plot_trace.py to view)")

    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"per-episode results -> {args.out}")


# ── main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="path to a .../checkpoints/NNNNNN/pretrained_model folder")
    ap.add_argument("--hub-repo", default=None, help="download the checkpoint from this Hugging Face repo instead of --ckpt, e.g. Sadrev25/smolvla_so101_duplo_ckpts")
    ap.add_argument("--hub-subdir", default="checkpoints/012000/pretrained_model", help="folder inside the Hub repo")
    ap.add_argument("--hub-revision", default=None, help="Hub commit hash or tag to pin (recommended for reproducibility)")
    ap.add_argument("--weights", default=None, help="load the model WEIGHTS from here instead of --ckpt (e.g. lerobot/smolvla_base for the not-fine-tuned control); config + processors still come from --ckpt")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=250, help="control steps per episode (demos average ~230)")
    ap.add_argument("--radius", type=float, default=0.04, help="success radius around bowl centre, metres (XY)")
    ap.add_argument("--dwell", type=int, default=15, help="steps the end effector must stay inside a bowl radius to count as 'arrived' (~0.5 s)")
    ap.add_argument("--stop-on-dwell", action="store_true", help="end the episode as soon as the arm has arrived at a bowl (the demos end at the bowl; the policy has no 'stop' behaviour)")
    ap.add_argument("--no-residual", action="store_true", help="disable the learned residual correction")
    ap.add_argument("--substeps", type=int, default=None, help="physics steps per control step (default: from XML timestep)")
    ap.add_argument("--camera", default=None, help="camera name (default: first camera, as in replay_demos.py)")
    ap.add_argument("--brick-jitter", type=float, default=0.0, help="random brick XY offset +-m (training bricks were fixed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sanity", action="store_true", help="no model: replay demo actions through the sim loop and report tracking error")
    ap.add_argument("--video", default=None, help="save a gif, e.g. run.gif (one file per recorded episode)")
    ap.add_argument("--video-episodes", type=int, default=1)
    ap.add_argument("--out", default=None, help="CSV file for per-episode results")
    ap.add_argument("--trace", default=None, help="save end-effector XY paths (npz) to see where the arm goes, e.g. trace12k.npz")
    args = ap.parse_args()

    if args.sanity:
        run_sanity(args)
    else:
        if not (args.ckpt or args.hub_repo):
            raise SystemExit("--ckpt or --hub-repo is required (or use --sanity)")
        run_eval(args)
