"""Record demo episodes of MyCloseDrawer with the latest TQC checkpoint.

Names each video file with success/failure + final drawer norm (so user can
spot the successes at a glance).
"""
import os, sys
from pathlib import Path
PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT))

import argparse
import numpy as np
import imageio.v2 as imageio
import robosuite, robocasa  # noqa
from robosuite.controllers import load_composite_controller_config
from robosuite.wrappers.gym_wrapper import GymWrapper
from sb3_contrib import TQC

from env import MyCloseDrawer, register_close_drawer_env
register_close_drawer_env()

VIZ_CAMERAS = [
    "robot0_agentview_center",
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
]


def render_tile(env, cams, w=256, h=256):
    cols = 2
    rows = (len(cams) + cols - 1) // cols
    rows_out = []
    for r in range(rows):
        row = []
        for c in range(cols):
            idx = r * cols + c
            if idx < len(cams):
                f = env.sim.render(camera_name=cams[idx], width=w, height=h, depth=False)
                f = np.flipud(f)
            else:
                f = np.zeros((h, w, 3), dtype=np.uint8)
            row.append(f)
        rows_out.append(np.concatenate(row, axis=1))
    return np.concatenate(rows_out, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--video_dir", default=None)
    ap.add_argument("--deterministic", action="store_true", default=True)
    args = ap.parse_args()

    model_path = Path(args.model_path)
    run_name = model_path.parent.name
    ckpt_label = model_path.stem
    video_dir = Path(args.video_dir) if args.video_dir else PROJ_ROOT / "videos" / f"{run_name}_{ckpt_label}"
    video_dir.mkdir(parents=True, exist_ok=True)
    print(f"video_dir: {video_dir}")

    ctrl = load_composite_controller_config(controller=None, robot="PandaOmron")
    raw = MyCloseDrawer(
        robots="PandaOmron", controller_configs=ctrl,
        has_renderer=False, has_offscreen_renderer=True,
        use_camera_obs=False, control_freq=20, ignore_done=False,
        horizon=args.horizon, seed=args.seed,
        camera_names=VIZ_CAMERAS, camera_heights=256, camera_widths=256,
        render_camera=VIZ_CAMERAS[0],
    )
    raw.reset()
    env = GymWrapper(raw, keys=None)

    print(f"Loading {model_path}")
    model = TQC.load(str(model_path), device="cpu")

    successes = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = trunc = False
        ret = 0.0
        max_norm = raw._drawer_norm()
        frames = []
        while not (done or trunc):
            a, _ = model.predict(obs, deterministic=args.deterministic)
            obs, r, done, trunc, info = env.step(a)
            ret += float(r)
            max_norm = max(max_norm, raw._drawer_norm())
            frames.append(render_tile(raw, VIZ_CAMERAS))
        succ = bool(raw._check_success())
        successes.append(int(succ))
        out = video_dir / f"ep{ep+1:02d}_{'SUCC' if succ else 'fail'}_norm{max_norm:.2f}.mp4"
        imageio.mimsave(str(out), frames, fps=20)
        print(f"  ep {ep+1}: ret={ret:.1f} succ={succ} max_norm={max_norm:.3f} -> {out.name}")

    print(f"\n{sum(successes)}/{args.episodes} success ({100*sum(successes)/args.episodes:.0f}%)")
    raw.close()


if __name__ == "__main__":
    main()
