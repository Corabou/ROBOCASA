"""Replay episode 4 of run15 100k checkpoint and log everything."""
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
    horizon=350,
)
env_raw.reset()
env = GymWrapper(env_raw, keys=None)

ep_idx = 3  # Episode 4 in eval (0-indexed = 3)
seed = 42 + ep_idx
print(f"=== Episode 4 (seed={seed}) ===\n")

obs, _ = env.reset(seed=seed)

print("Initial state:")
state = env_raw.fxtr.get_joint_state(env=env_raw, joint_names=env_raw.fxtr.door_joint_names)
print(f"  cab_1 door qpos: {list(state.values())[0]:.4f}")
print(f"  is_closed: {env_raw.fxtr.is_closed(env=env_raw)}")
print(f"  is_open: {env_raw.fxtr.is_open(env=env_raw)}")

handle_id = env_raw.sim.model.body_name2id("cab_1_main_group_door_handle_main")
gripper_pos = env_raw.sim.data.site_xpos[env_raw.robots[0].eef_site_id["right"]]
handle_pos = env_raw.sim.data.body_xpos[handle_id]
print(f"  Gripper pos: {gripper_pos}")
print(f"  Handle pos:  {handle_pos}")
print(f"  Distance gripper->handle: {np.linalg.norm(gripper_pos - handle_pos):.3f} m\n")

model = TQC.load("runs/run15_close_tqc_1M/checkpoints/ppo_100000_steps.zip", env=env)

cum_reward = 0.0
min_qpos_seen = float("inf")

print("step | gripper_pos                        | handle_pos                      | dist  | qpos    | reward_step")
print("-" * 130)
for step in range(350):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)
    cum_reward += reward
    state = env_raw.fxtr.get_joint_state(env=env_raw, joint_names=env_raw.fxtr.door_joint_names)
    qpos = list(state.values())[0]
    min_qpos_seen = min(min_qpos_seen, qpos)
    if step % 35 == 0 or qpos < 0.05:
        gp = env_raw.sim.data.site_xpos[env_raw.robots[0].eef_site_id["right"]]
        hp = env_raw.sim.data.body_xpos[handle_id]
        d = np.linalg.norm(gp - hp)
        print(f"{step:4d} | [{gp[0]:5.2f}, {gp[1]:5.2f}, {gp[2]:5.2f}] | [{hp[0]:5.2f}, {hp[1]:5.2f}, {hp[2]:5.2f}] | {d:.3f} | {qpos:.4f}  | {reward:6.2f}")
    if done or truncated:
        break

print(f"\nCumulative reward: {cum_reward:.2f}")
print(f"Min qpos seen during episode: {min_qpos_seen:.4f}")
print(f"Final qpos: {list(state.values())[0]:.4f}")
print(f"Final is_closed: {env_raw.fxtr.is_closed(env=env_raw)}")
print(f"\n(Success requires qpos < 0.005)")
