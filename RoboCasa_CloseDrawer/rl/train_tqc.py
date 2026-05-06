"""TQC training for the atomic drawer/oven tasks.

TQC (Truncated Quantile Critics) — off-policy actor-critic where the critic
outputs a distribution of return quantiles and the most optimistic ones are
truncated for stability. Much more sample-efficient than PPO on continuous
control. From sb3-contrib.

Run:
    PYTHONSAFEPATH=1 MUJOCO_GL=egl python rl/train_tqc.py \
        --task close_drawer --total_steps 2000000 --run_name tqc_close_drawer
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT))

import robosuite  # noqa: E402
import robocasa  # noqa: F401, E402
from robosuite.controllers import load_composite_controller_config  # noqa: E402
from robosuite.wrappers.gym_wrapper import GymWrapper  # noqa: E402

from sb3_contrib import TQC  # noqa: E402
from stable_baselines3.common.callbacks import (  # noqa: E402
    BaseCallback,
    CallbackList,
    CheckpointCallback,
)
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv  # noqa: E402

from env import (  # noqa: E402
    MyCloseDrawer, register_close_drawer_env,
    MyCloseOven, register_close_oven_env,
    MyOpenOven, register_custom_env,
)
register_custom_env()
register_close_oven_env()
register_close_drawer_env()


# ---------------------------------------------------------------------------
def make_env(rank: int, seed: int, horizon: int, log_dir: str, task: str):
    def _init():
        ctrl = load_composite_controller_config(controller=None, robot="PandaOmron")
        kw = dict(
            robots="PandaOmron",
            controller_configs=ctrl,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            control_freq=20,
            ignore_done=False,
            seed=seed + rank,
            horizon=horizon,
        )
        if task == "close_drawer":
            env = MyCloseDrawer(**kw)
        elif task == "close_oven":
            env = MyCloseOven(**kw)
        elif task == "open_oven":
            env = MyOpenOven(**kw)
        else:
            raise ValueError(f"Unknown task: {task}")
        env.reset()
        env = GymWrapper(env, keys=None)
        env = Monitor(env, filename=os.path.join(log_dir, f"monitor_{rank}.csv"))
        env.reset(seed=seed + rank)
        return env
    return _init


# ---------------------------------------------------------------------------
class SuccessRateCallback(BaseCallback):
    """Log a moving success rate (last `window` episode ends) to TensorBoard."""

    def __init__(self, window: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.window = window
        self._recent: list[int] = []
        self._ep_succ = None

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        if self._ep_succ is None:
            self._ep_succ = [False] * len(infos)
        for i, info in enumerate(infos):
            if info.get("is_success"):
                self._ep_succ[i] = True
            if dones[i]:
                self._recent.append(int(self._ep_succ[i]))
                self._recent = self._recent[-self.window:]
                self._ep_succ[i] = False
        if self._recent:
            self.logger.record("rollout/success_rate", float(np.mean(self._recent)))
        return True


class DrawerProgressCallback(BaseCallback):
    """Log the closed-fraction reached per episode (for the drawer task)."""

    def __init__(self, window: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.window = window
        self._recent_max: list[float] = []
        self._ep_max = None

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        if self._ep_max is None:
            self._ep_max = [0.0] * len(infos)
        for i, info in enumerate(infos):
            v = info.get("drawer_norm_now")
            if v is not None:
                self._ep_max[i] = max(self._ep_max[i], float(v))
            if dones[i]:
                self._recent_max.append(self._ep_max[i])
                self._recent_max = self._recent_max[-self.window:]
                self._ep_max[i] = 0.0
        if self._recent_max:
            self.logger.record(
                "rollout/drawer_closed_fraction_mean",
                float(np.mean(self._recent_max)),
            )
        return True


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["close_drawer", "close_oven", "open_oven"],
                   default="close_drawer")
    p.add_argument("--n_envs", type=int, default=4)
    p.add_argument("--total_steps", type=int, default=2_000_000)
    p.add_argument("--horizon", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")

    # TQC hyperparameters
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--buffer_size", type=int, default=1_000_000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--learning_starts", type=int, default=10_000,
                   help="Random rollout warmup before learning kicks in.")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--train_freq", type=int, default=1)
    p.add_argument("--gradient_steps", type=int, default=1)
    p.add_argument("--top_quantiles_to_drop", type=int, default=2,
                   help="TQC truncation per critic (default 2).")
    p.add_argument("--ent_coef", type=str, default="auto",
                   help="\"auto\" lets SAC tune entropy; or a fixed float.")
    p.add_argument("--checkpoint_freq", type=int, default=100_000)
    p.add_argument("--resume", type=str, default=None)
    args = p.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to cpu.")
        args.device = "cpu"
    if args.device == "cuda":
        print(f"CUDA OK on {torch.cuda.get_device_name(0)}")

    run_name = args.run_name or datetime.now().strftime("tqc_%Y%m%d_%H%M%S")
    runs_dir = PROJ_ROOT / "runs" / run_name
    models_dir = PROJ_ROOT / "models" / run_name
    runs_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    import json
    with open(runs_dir / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"Run name: {run_name}\nLogs:   {runs_dir}\nModels: {models_dir}")

    env_fns = [make_env(i, args.seed, args.horizon, str(runs_dir), args.task)
               for i in range(args.n_envs)]
    vec_env = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)

    if args.resume and Path(args.resume).exists():
        print(f"Resuming from {args.resume}")
        model = TQC.load(args.resume, env=vec_env, device=args.device)
    else:
        model = TQC(
            "MlpPolicy",
            vec_env,
            learning_rate=args.lr,
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            tau=args.tau,
            gamma=args.gamma,
            train_freq=args.train_freq,
            gradient_steps=args.gradient_steps,
            top_quantiles_to_drop_per_net=args.top_quantiles_to_drop,
            ent_coef=args.ent_coef,
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log=str(runs_dir),
            verbose=1,
            device=args.device,
            seed=args.seed,
        )

    cb = CallbackList([
        CheckpointCallback(
            save_freq=max(1, args.checkpoint_freq // max(1, args.n_envs)),
            save_path=str(models_dir),
            name_prefix="tqc",
        ),
        SuccessRateCallback(),
        DrawerProgressCallback(),
    ])

    t0 = time.time()
    model.learn(total_timesteps=args.total_steps, callback=cb,
                tb_log_name="tb", progress_bar=False)
    dt = time.time() - t0

    final = models_dir / "final.zip"
    model.save(str(final))
    print(f"\nSaved {final}")
    print(f"Total wallclock: {dt/60:.1f} min")
    vec_env.close()


if __name__ == "__main__":
    main()
