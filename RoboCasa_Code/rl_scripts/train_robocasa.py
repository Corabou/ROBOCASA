"""
PPO Training Script for Robocasa PnPCounterToCab
"""

import argparse
import os
import sys
import time
from datetime import datetime

# Add parent directory to path to import env module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env import MyPnPCounterToCab, MyTurnOnSinkFaucet, MyCloseCabinet
import gymnasium as gym
from gymnasium import spaces


class FixObsSpace(gym.Wrapper):
    """Recompute the observation_space from a real reset observation.

    Robocasa's GymWrapper sometimes builds observation_space from a
    pre-init observation whose flat size differs from post-reset obs.
    This wrapper fixes the mismatch.
    """
    def __init__(self, env):
        super().__init__(env)
        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        flat = obs.flatten() if hasattr(obs, "flatten") else obs
        self.observation_space = spaces.Box(
            low=-float("inf"), high=float("inf"),
            shape=flat.shape, dtype=flat.dtype,
        )
import numpy as np
import robosuite
from robosuite.controllers import load_composite_controller_config
from robosuite.wrappers.gym_wrapper import GymWrapper
from stable_baselines3 import PPO
from sb3_contrib import TQC
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.env_util import make_vec_env

import wandb
from wandb.integration.sb3 import WandbCallback


def make_env(args, rank):
    """
    Utility function for multiprocessed env.
    
    :param task_name: the task class name
    :param rank: index of the subprocess
    :param seed: the inital seed for RNG
    """
    def _init():
        # Define Environment
        if args.task == "PnPCounterToCab":
            env_cls = MyPnPCounterToCab
        elif args.task == "TurnOnSinkFaucet":
            env_cls = MyTurnOnSinkFaucet
        elif args.task == "CloseCabinet":
            env_cls = MyCloseCabinet
        else:
             raise ValueError(f"Task {args.task} not supported yet in this script")

        robots = "PandaOmron" # Default robot
        controller_config = load_composite_controller_config(
            controller=None,
            robot=robots,
        )
        has_renderer = not args.headless
        horizon = 350 if args.task == "CloseCabinet" else 500
        env_kwargs = dict(
            robots=robots,
            controller_configs=controller_config,
            use_camera_obs=False,
            has_renderer=has_renderer,
            has_offscreen_renderer=False,
            reward_shaping=True,
            control_freq=20,
            ignore_done=False,
            seed=args.seed + rank,
            horizon=horizon,
        )
        if has_renderer:
            env_kwargs["renderer"] = "mjviewer"
        if args.curriculum_stage is not None and args.task == "PnPCounterToCab":
            env_kwargs["curriculum_stage"] = args.curriculum_stage
        env = env_cls(**env_kwargs)
        # Robots are lazily initialised at the first reset; GymWrapper reads
        # `env.robots[i].robot_model` in __init__, so we reset before wrapping.
        env.reset()

        # Wrap with GymWrapper
        # NOTE: Using keys=None due to a bug in RoboCasa's GymWrapper where explicit keys
        # cause observation space to not match actual observations. With keys=None, the
        # wrapper correctly handles the observation space.
        env = GymWrapper(env, keys=None)
        env = FixObsSpace(env)
        
        # Wrap with Monitor for SB3 logging
        log_dir = f"/tmp/gym/{rank}"
        os.makedirs(log_dir, exist_ok=True)
        env = Monitor(env, log_dir)
        
        env.reset(seed=args.seed)
        return env
    return _init

def main():
    parser = argparse.ArgumentParser(description="Training for Robocasa")
    parser.add_argument("--task", type=str, default="PnPCounterToCab")
    parser.add_argument("--n_envs", type=int, default=1, help="Number of parallel environments")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--headless", action="store_true", help="Disable on-screen rendering")
    parser.add_argument("--total_timesteps", type=int, default=1_000_000)
    parser.add_argument("--n_steps", type=int, default=2048, help="PPO rollout length per env")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--ent_coef", type=float, default=0.0)
    parser.add_argument("--n_epochs", type=int, default=10)
    parser.add_argument("--exp_name", type=str, default=None, help="Run name (defaults to task+timestamp)")
    parser.add_argument("--log_dir", type=str, default="runs")
    parser.add_argument("--checkpoint_freq", type=int, default=50_000, help="Steps between checkpoints (per env)")
    parser.add_argument("--wandb_project", type=str, default="robocasa-ppo")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--no_wandb", action="store_true", help="Disable W&B logging")
    parser.add_argument("--curriculum_stage", type=int, default=None,
                        help="Curriculum stage: 0=apple in gripper, 1=apple in front of gripper, "
                             "2=normal task. None (default) = normal task.")
    parser.add_argument("--algo", type=str, default="ppo", choices=["ppo", "tqc"],
                        help="Algorithm: ppo (on-policy) or tqc (off-policy SOTA)")

    args = parser.parse_args()

    # Run name and output dirs
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.exp_name or f"{args.task}_{timestamp}"
    run_dir = os.path.join(args.log_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    # W&B init
    wandb_run = None
    if not args.no_wandb:
        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=run_name,
            config=vars(args),
            sync_tensorboard=True,
            monitor_gym=False,
            save_code=True,
        )

    # Create Vectorized Environment
    env_fns = [make_env(args, i) for i in range(args.n_envs)]
    if args.n_envs > 1:
        env = SubprocVecEnv(env_fns)
    else:
        env = DummyVecEnv(env_fns)

    # Define Model
    tb_dir = os.path.join(run_dir, "tb")
    if args.algo == "tqc":
        model = TQC(
            policy="MlpPolicy",
            env=env,
            learning_rate=args.learning_rate,
            buffer_size=500_000,
            batch_size=256,
            tau=0.005,
            gamma=args.gamma,
            train_freq=1,
            gradient_steps=1,
            learning_starts=5_000,
            ent_coef="auto",
            top_quantiles_to_drop_per_net=2,
            policy_kwargs=dict(n_quantiles=25, n_critics=2),
            verbose=1,
            seed=args.seed,
            tensorboard_log=tb_dir,
        )
    else:
        model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            ent_coef=args.ent_coef,
            verbose=1,
            seed=args.seed,
            tensorboard_log=tb_dir,
        )

    # Callbacks
    callbacks = [
        CheckpointCallback(
            save_freq=max(args.checkpoint_freq // args.n_envs, 1),
            save_path=os.path.join(run_dir, "checkpoints"),
            name_prefix="ppo",
            save_replay_buffer=False,
            save_vecnormalize=False,
        ),
    ]
    if wandb_run is not None:
        callbacks.append(
            WandbCallback(
                model_save_path=os.path.join(run_dir, "wandb_models"),
                model_save_freq=args.checkpoint_freq,
                verbose=2,
            )
        )

    # Train
    t0 = time.time()
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=CallbackList(callbacks),
        progress_bar=True,
    )
    print(f"Training done in {(time.time() - t0) / 60:.1f} min")

    # Save final model
    final_path = os.path.join(run_dir, "final_model.zip")
    model.save(final_path)
    print(f"Final model saved to {final_path}")

    env.close()
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
