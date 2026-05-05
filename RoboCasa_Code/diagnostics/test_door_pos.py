"""Find the door body position for CloseCabinet task."""
import os
import sys
import numpy as np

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

gripper_pos = env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]]
fxtr_pos = np.array(env.fxtr.pos)

print(f"Gripper pos: {gripper_pos}")
print(f"Fixture pos (current 'reach' target): {fxtr_pos}")
print(f"Distance gripper -> fxtr center: {np.linalg.norm(gripper_pos - fxtr_pos):.3f} m")

print(f"\nFixture naming_prefix: '{env.fxtr.naming_prefix}'")
print(f"Door joint names: {env.fxtr.door_joint_names}")

# Look for "door" in body names
print("\nAll body names containing 'door':")
for i in range(env.sim.model.nbody):
    name = env.sim.model.body_id2name(i)
    if name and "door" in name.lower():
        body_id = env.sim.model.body_name2id(name)
        body_pos = env.sim.data.body_xpos[body_id]
        d = np.linalg.norm(gripper_pos - body_pos)
        print(f"  - '{name}': pos={body_pos}, distance to gripper={d:.3f} m")

print("\nAll body names containing 'handle':")
for i in range(env.sim.model.nbody):
    name = env.sim.model.body_id2name(i)
    if name and "handle" in name.lower():
        body_id = env.sim.model.body_name2id(name)
        body_pos = env.sim.data.body_xpos[body_id]
        d = np.linalg.norm(gripper_pos - body_pos)
        print(f"  - '{name}': pos={body_pos}, distance to gripper={d:.3f} m")

print("\nFirst 30 body names (for reference):")
for i in range(min(30, env.sim.model.nbody)):
    name = env.sim.model.body_id2name(i)
    if name:
        print(f"  [{i}] {name}")
