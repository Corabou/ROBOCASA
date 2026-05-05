"""Inspect door joints of cab_1 — diagnose why _check_success returns False."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env import MyCloseCabinet
from robosuite.controllers import load_composite_controller_config

robots = "PandaOmron"
controller_config = load_composite_controller_config(controller=None, robot=robots)

env = MyCloseCabinet(
    robots=robots,
    controller_configs=controller_config,
    use_camera_obs=False,
    has_renderer=False,
    has_offscreen_renderer=False,
    control_freq=20,
    horizon=500,
)
env.reset()

print(f"Naming prefix: {env.fxtr.naming_prefix}")
print(f"Door joint names: {env.fxtr.door_joint_names}")
print(f"Number of door joints: {len(env.fxtr.door_joint_names)}")

# Get joint state
state = env.fxtr.get_joint_state(env=env, joint_names=env.fxtr.door_joint_names)
print(f"\nInitial joint states (after open_door reset): {state}")

# Print success threshold
print(f"\nis_closed() returns True if ALL joints have norm_qpos < 0.005")
print(f"Currently is_closed: {env.fxtr.is_closed(env=env)}")
print(f"Currently is_open: {env.fxtr.is_open(env=env)}")
