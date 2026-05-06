"""Compare several TQC checkpoints with deterministic eval.

For each checkpoint, run N episodes with deterministic actions and report
success rate + max_norm_seen. Cheap diagnostic before recording videos.
"""
import os, sys, time
from pathlib import Path
PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT))

import argparse
import numpy as np
import robosuite, robocasa  # noqa
from robosuite.controllers import load_composite_controller_config
from robosuite.wrappers.gym_wrapper import GymWrapper
from sb3_contrib import TQC

from env import MyCloseDrawer, register_close_drawer_env
register_close_drawer_env()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--horizon", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deterministic", action="store_true", default=True)
    args = ap.parse_args()

    ctrl = load_composite_controller_config(controller=None, robot="PandaOmron")

    # Build a single env, reuse it for all checkpoints (saves load time).
    raw = MyCloseDrawer(
        robots="PandaOmron", controller_configs=ctrl,
        has_renderer=False, has_offscreen_renderer=False,
        use_camera_obs=False, control_freq=20, ignore_done=False,
        horizon=args.horizon, seed=args.seed,
    )
    raw.reset()
    env = GymWrapper(raw, keys=None)

    print(f"\n{'checkpoint':<40s}  succ/N    max_norm  ret_mean")
    print("-" * 72)
    results = []
    for ckpt in args.checkpoints:
        ckpt_path = Path(ckpt)
        if not ckpt_path.exists():
            print(f"  MISSING: {ckpt_path}")
            continue
        model = TQC.load(str(ckpt_path), device="cpu")
        succs, maxs, rets = [], [], []
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            done = trunc = False
            ret = 0.0
            mx = raw._drawer_norm()
            while not (done or trunc):
                a, _ = model.predict(obs, deterministic=args.deterministic)
                obs, r, done, trunc, info = env.step(a)
                ret += float(r)
                mx = max(mx, raw._drawer_norm())
            succs.append(int(bool(raw._check_success())))
            maxs.append(mx)
            rets.append(ret)
        sr = sum(succs)
        results.append((ckpt_path.stem, sr, args.episodes, np.mean(maxs), np.mean(rets)))
        print(f"  {ckpt_path.stem:<38s}  {sr}/{args.episodes:<3d}    {np.mean(maxs):.3f}     {np.mean(rets):.0f}")

    print("\n=== ranking by success then max_norm ===")
    ranked = sorted(results, key=lambda r: (-r[1], -r[3]))
    for name, sr, n, mx, ret in ranked:
        print(f"  {name:<38s}  {sr}/{n}  max_norm={mx:.3f}  ret={ret:.0f}")

    raw.close()


if __name__ == "__main__":
    main()
