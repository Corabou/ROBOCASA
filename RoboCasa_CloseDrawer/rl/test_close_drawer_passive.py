"""MyCloseDrawer passive sanity check: zero/random action MUST NOT succeed."""
import os, sys
from pathlib import Path
PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT))

import numpy as np, robosuite, robocasa  # noqa
from robosuite.controllers import load_composite_controller_config
from robosuite.wrappers.gym_wrapper import GymWrapper

from env import MyCloseDrawer, register_close_drawer_env
register_close_drawer_env()

ctrl = load_composite_controller_config(controller=None, robot="PandaOmron")

print("=== MyCloseDrawer passive sanity check ===")
for label, action_fn in [
    ("zero-action ", lambda dim: np.zeros(dim)),
    ("random-action", lambda dim: np.random.uniform(-1, 1, dim)),
]:
    succs, max_norms, returns, init_norms = [], [], [], []
    for seed in range(3):
        raw = MyCloseDrawer(
            robots="PandaOmron", controller_configs=ctrl,
            has_renderer=False, has_offscreen_renderer=False,
            use_camera_obs=False, control_freq=20, ignore_done=False,
            horizon=500, seed=seed,
        )
        raw.reset()
        env = GymWrapper(raw, keys=None)
        obs, _ = env.reset(seed=seed)
        init_norms.append(raw._drawer_norm())
        ret = 0.0
        max_n = raw._drawer_norm()
        done = trunc = False
        while not (done or trunc):
            a = action_fn(env.action_space.shape[0])
            obs, r, done, trunc, info = env.step(a)
            ret += float(r)
            max_n = max(max_n, raw._drawer_norm())
        succs.append(int(bool(raw._check_success())))
        max_norms.append(max_n)
        returns.append(ret)
        raw.close()
    print(f"  {label}: succ={sum(succs)}/3  init_norm={np.mean(init_norms):.3f}  max_norm_seen={np.mean(max_norms):.3f}  ret={np.mean(returns):.0f}")

print("\nIf any zero-action succ > 0, env is broken (drawer cannot close on its own).")
