"""PPO training for the MyOpenOven atomic task.

Logs to TensorBoard under <project>/runs/<run_name>/ and saves checkpoints +
final model under <project>/models/<run_name>/.

Run:
    PYTHONSAFEPATH=1 MUJOCO_GL=egl python rl/train_ppo.py \
        --n_envs 4 --total_steps 200000 --run_name shaped_v1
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

# Project root on path so `from env import ...` works regardless of cwd.
PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT))

import robosuite  # noqa: E402
import robocasa  # noqa: F401, E402  (registers base envs)
from robosuite.controllers import load_composite_controller_config  # noqa: E402
from robosuite.wrappers.gym_wrapper import GymWrapper  # noqa: E402

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import (  # noqa: E402
    CallbackList,
    CheckpointCallback,
    BaseCallback,
)
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv  # noqa: E402

from env import (  # noqa: E402
    MyOpenOven,
    MyOpenOvenCurriculum,
    MyCloseOven,
    register_custom_env,
    register_custom_env_curriculum,
    register_close_oven_env,
)

register_custom_env()
register_custom_env_curriculum()
register_close_oven_env()


# ---------------------------------------------------------------------------
# Env factory
# ---------------------------------------------------------------------------
def make_env(rank: int, seed: int, horizon: int, log_dir: str,
             task: str = "open",
             curriculum: bool = False, start_open_fraction: float = 0.6):
    """Return a callable that builds one env (open / open-curriculum / close)."""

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
        if task == "close":
            env = MyCloseOven(**kw)
        elif curriculum:
            env = MyOpenOvenCurriculum(start_open_fraction=start_open_fraction, **kw)
        else:
            env = MyOpenOven(**kw)
        env.reset()  # build robot models before wrapping
        env = GymWrapper(env, keys=None)
        env = Monitor(env, filename=os.path.join(log_dir, f"monitor_{rank}.csv"))
        env.reset(seed=seed + rank)
        return env

    return _init


# ---------------------------------------------------------------------------
# Custom callback: track per-episode success rate
# ---------------------------------------------------------------------------
class SuccessRateCallback(BaseCallback):
    """Log a moving success rate (last 100 episodes) to TensorBoard."""

    def __init__(self, window: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.window = window
        self._recent_success: list[int] = []
        self._episode_succeeded = None  # per-env flag

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        if self._episode_succeeded is None:
            self._episode_succeeded = [False] * len(infos)

        for i, info in enumerate(infos):
            # Robosuite GymWrapper passes through env's _check_success via env.unwrapped
            # but here we read it directly from the underlying env each step.
            # Easier: check info['is_success'] if present, else read from env via locals
            if info.get("is_success"):
                self._episode_succeeded[i] = True
            if dones[i]:
                self._recent_success.append(int(self._episode_succeeded[i]))
                self._recent_success = self._recent_success[-self.window :]
                self._episode_succeeded[i] = False

        if self._recent_success:
            rate = float(np.mean(self._recent_success))
            self.logger.record("rollout/success_rate", rate)
        return True


class CurriculumCallback(BaseCallback):
    """Adapt `start_open_fraction` based on the moving success rate.

    Only useful when training with `--curriculum`. Each time we evaluate the
    success rate over the last `window` episodes, we step the door's initial
    open fraction down by `decrement` if success_rate > `up_threshold`, and
    step it up if success_rate < `down_threshold` (to back off if collapsing).
    """

    def __init__(self, window: int = 50, up_threshold: float = 0.8,
                 down_threshold: float = 0.05, decrement: float = 0.1,
                 min_fraction: float = 0.0, max_fraction: float = 0.9,
                 cooldown_steps: int = 8192, verbose: int = 0):
        super().__init__(verbose)
        self.window = window
        self.up_threshold = up_threshold
        self.down_threshold = down_threshold
        self.decrement = decrement
        self.min_fraction = min_fraction
        self.max_fraction = max_fraction
        self.cooldown_steps = cooldown_steps
        self._recent: list[int] = []
        self._episode_succeeded = None
        self._last_step_adjusted = -10**9

    def _current_fraction(self) -> float:
        # `env_method` reaches the *unwrapped* env (Monitor & GymWrapper
        # forward unknown attrs/methods via __getattr__). `set_attr` /
        # `get_attr` only touch the OUTERMOST wrapper, which is why an
        # earlier version of this callback silently failed to propagate
        # the curriculum fraction.
        try:
            vals = self.training_env.env_method("get_curriculum_fraction")
            return float(np.mean(vals))
        except Exception:
            return float("nan")

    def _set_fraction(self, frac: float) -> None:
        frac = float(np.clip(frac, self.min_fraction, self.max_fraction))
        try:
            self.training_env.env_method("set_curriculum_fraction", frac)
        except Exception:
            pass

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        if self._episode_succeeded is None:
            self._episode_succeeded = [False] * len(infos)

        for i, info in enumerate(infos):
            if info.get("is_success"):
                self._episode_succeeded[i] = True
            if dones[i]:
                self._recent.append(int(self._episode_succeeded[i]))
                self._recent = self._recent[-self.window:]
                self._episode_succeeded[i] = False

        cur = self._current_fraction()
        self.logger.record("curriculum/start_open_fraction", cur)

        if (
            len(self._recent) >= self.window
            and self.num_timesteps - self._last_step_adjusted >= self.cooldown_steps
        ):
            rate = float(np.mean(self._recent))
            if rate >= self.up_threshold and cur > self.min_fraction:
                self._set_fraction(cur - self.decrement)
                self._last_step_adjusted = self.num_timesteps
                self._recent = []  # reset window after a change
                if self.verbose:
                    print(f"[curriculum] success={rate:.2f} -> fraction {cur:.2f} -> {cur - self.decrement:.2f}")
            elif rate <= self.down_threshold and cur < self.max_fraction:
                self._set_fraction(cur + self.decrement)
                self._last_step_adjusted = self.num_timesteps
                self._recent = []
                if self.verbose:
                    print(f"[curriculum] success={rate:.2f} -> fraction {cur:.2f} -> {cur + self.decrement:.2f}")
        return True


class EpisodeMaxDoorCallback(BaseCallback):
    """Log per-episode door progress (max for open task, min for close task)."""

    def __init__(self, window: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.window = window
        self._recent_max: list[float] = []
        self._recent_min: list[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for i, done in enumerate(dones):
            if done:
                v_max = infos[i].get("max_door_open")
                v_min = infos[i].get("min_door_open")
                if v_max is not None:
                    self._recent_max.append(float(v_max))
                    self._recent_max = self._recent_max[-self.window:]
                if v_min is not None:
                    self._recent_min.append(float(v_min))
                    self._recent_min = self._recent_min[-self.window:]
        if self._recent_max:
            self.logger.record("rollout/max_door_open_mean", float(np.mean(self._recent_max)))
        if self._recent_min:
            self.logger.record("rollout/min_door_open_mean", float(np.mean(self._recent_min)))
        return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_envs", type=int, default=4)
    parser.add_argument("--total_steps", type=int, default=200_000)
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n_steps", type=int, default=2048,
                        help="rollout steps per env before each update")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--n_epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--ent_coef", type=float, default=0.0)
    parser.add_argument("--checkpoint_freq", type=int, default=50_000)
    parser.add_argument("--resume", type=str, default=None,
                        help="path to a model.zip to continue training from")
    parser.add_argument("--task", choices=["open", "close"], default="open",
                        help="Atomic task: 'open' (MyOpenOven) or 'close' (MyCloseOven).")
    parser.add_argument("--curriculum", action="store_true",
                        help="Use MyOpenOvenCurriculum and adapt start_open_fraction. "
                             "Only meaningful with --task open.")
    parser.add_argument("--start_open_fraction", type=float, default=0.6)
    parser.add_argument("--cur_decrement", type=float, default=0.10,
                        help="How much to lower start_open_fraction per fire.")
    parser.add_argument("--cur_window", type=int, default=50,
                        help="Episodes in the moving window before the callback fires.")
    parser.add_argument("--cur_up_threshold", type=float, default=0.80,
                        help="Success-rate threshold to make the task harder.")
    args = parser.parse_args()

    # GPU sanity
    if args.device == "cuda":
        if not torch.cuda.is_available():
            print("CUDA requested but not available — falling back to CPU.")
            args.device = "cpu"
        else:
            print(f"CUDA OK on {torch.cuda.get_device_name(0)}")

    run_name = args.run_name or datetime.now().strftime("ppo_%Y%m%d_%H%M%S")
    runs_dir = PROJ_ROOT / "runs" / run_name
    models_dir = PROJ_ROOT / "models" / run_name
    runs_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Persist args for the report
    with open(runs_dir / "args.json", "w") as f:
        import json
        json.dump(vars(args), f, indent=2)

    print(f"Run name: {run_name}")
    print(f"Logging to: {runs_dir}")
    print(f"Models to:  {models_dir}")

    # Build vec env
    env_fns = [
        make_env(
            i, args.seed, args.horizon, str(runs_dir),
            task=args.task,
            curriculum=args.curriculum,
            start_open_fraction=args.start_open_fraction,
        )
        for i in range(args.n_envs)
    ]
    if args.n_envs > 1:
        vec_env = SubprocVecEnv(env_fns)
    else:
        vec_env = DummyVecEnv(env_fns)

    # Build / resume model
    if args.resume and Path(args.resume).exists():
        print(f"Resuming from {args.resume}")
        model = PPO.load(args.resume, env=vec_env, device=args.device)
    else:
        model = PPO(
            "MlpPolicy",
            vec_env,
            verbose=1,
            tensorboard_log=str(runs_dir),
            device=args.device,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            ent_coef=args.ent_coef,
            policy_kwargs=dict(net_arch=[256, 256]),
            seed=args.seed,
        )

    cb_list = [
        CheckpointCallback(
            save_freq=max(1, args.checkpoint_freq // args.n_envs),
            save_path=str(models_dir),
            name_prefix="ppo_open_oven",
        ),
        SuccessRateCallback(),
        EpisodeMaxDoorCallback(),
    ]
    if args.curriculum:
        cb_list.append(CurriculumCallback(
            window=args.cur_window,
            up_threshold=args.cur_up_threshold,
            decrement=args.cur_decrement,
            verbose=1,
        ))
    callbacks = CallbackList(cb_list)

    t0 = time.time()
    model.learn(
        total_timesteps=args.total_steps,
        callback=callbacks,
        progress_bar=False,
        tb_log_name="tb",
    )
    dt = time.time() - t0

    final_path = models_dir / "final.zip"
    model.save(str(final_path))
    print(f"\nSaved final model: {final_path}")
    print(f"Total wallclock: {dt/60:.1f} min")

    vec_env.close()


if __name__ == "__main__":
    main()
