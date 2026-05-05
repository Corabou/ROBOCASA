"""Replay episode 4 of run14 eval and print door state at every step."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env import MyCloseCabinet
from robosuite.controllers import load_composite_controller_config
from robosuite.wrappers.gym_wrapper import GymWrapper
from sb3_contrib import TQC

robots = "PandaOmron"
controller_config = load_composite_controller_config(controller=None, robot=robots)

env_raw = MyCloseCabinet(
    robots=robots,
    controller_configs=controller_config,
    use_camera_obs=False,
    has_renderer=False,
    has_offscreen_renderer=False,
    control_freq=20,
    horizon=500,
)
env_raw.reset()
env = GymWrapper(env_raw, keys=None)

# Use seed 45 = seed 42 + episode 3 (episode 4 of eval is index 3)
ep_idx = 3
seed = 42 + ep_idx
print(f"\n=== Episode {ep_idx + 1} (seed={seed}) ===")

obs, _ = env.reset(seed=seed)

# Initial state of the cab_1 door
initial_state = env_raw.fxtr.get_joint_state(env=env_raw, joint_names=env_raw.fxtr.door_joint_names)
print(f"Initial cab_1 door state: {initial_state}")
print(f"Initial is_closed: {env_raw.fxtr.is_closed(env=env_raw)}")

# Load model
model = TQC.load("runs/run14_close_tqc/final_model.zip", env=env)

# Run 500 steps and log door state every 50 steps
print("\nstep | cab_1 door qpos | is_closed")
print("-" * 50)
for step in range(500):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)
    if step % 50 == 0 or step == 499:
        state = env_raw.fxtr.get_joint_state(env=env_raw, joint_names=env_raw.fxtr.door_joint_names)
        is_closed = env_raw.fxtr.is_closed(env=env_raw)
        joint_val = list(state.values())[0]
        print(f"{step:4d} | {joint_val:.6f} | {is_closed}")
    if done or truncated:
        break

# Final
final_state = env_raw.fxtr.get_joint_state(env=env_raw, joint_names=env_raw.fxtr.door_joint_names)
print(f"\nFinal cab_1 door state: {final_state}")
print(f"Final is_closed: {env_raw.fxtr.is_closed(env=env_raw)}")
print(f"\nMin qpos seen: required to be < 0.005 for success")
