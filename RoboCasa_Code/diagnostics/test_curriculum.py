"""Diagnose why the curriculum teleport fails."""
import os
import sys
import traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env import MyPnPCounterToCab
from robosuite.controllers import load_composite_controller_config

robots = "PandaOmron"
controller_config = load_composite_controller_config(controller=None, robot=robots)

print("Creating env WITH curriculum_stage=0...")
env = MyPnPCounterToCab(
    robots=robots,
    controller_configs=controller_config,
    use_camera_obs=False,
    has_renderer=False,
    has_offscreen_renderer=False,
    control_freq=20,
    horizon=500,
    curriculum_stage=0,
)
env.reset()

print(f"\ncurriculum_stage = {env.curriculum_stage}")

# Inspect self.objects
print(f"\nself.objects type: {type(env.objects)}")
if isinstance(env.objects, dict):
    print(f"self.objects keys: {list(env.objects.keys())}")
    for k, o in env.objects.items():
        joints = getattr(o, "joints", None)
        print(f"  key='{k}', name='{getattr(o, 'name', '?')}', joints={joints}")
elif hasattr(env.objects, '__iter__'):
    print(f"self.objects (iterable, len={len(env.objects)}):")
    for i, o in enumerate(env.objects):
        name = getattr(o, "name", "?")
        joints = getattr(o, "joints", None)
        print(f"  [{i}] name='{name}', joints={joints}")
else:
    print(f"self.objects: {env.objects}")

# Try the teleport manually with full traceback
print("\n--- Manual teleport attempt with traceback ---")
try:
    gripper_pos = env.sim.data.site_xpos[
        env.robots[0].eef_site_id["right"]
    ].copy()
    print(f"Gripper pos: {gripper_pos}")

    apple_obj = None
    if isinstance(env.objects, dict):
        apple_obj = env.objects.get("obj")
    else:
        for o in env.objects:
            if getattr(o, "name", None) == "obj":
                apple_obj = o
                break

    print(f"Apple obj found: {apple_obj}")
    if apple_obj is None:
        print("ERROR: Could not find apple object 'obj' in self.objects")
        sys.exit(1)

    print(f"Apple obj joints: {apple_obj.joints}")
    joint_name = apple_obj.joints[0]
    print(f"Joint name: {joint_name}")

    target_pos = gripper_pos + np.array([0.0, 0.0, -0.03])
    print(f"Target apple pos: {target_pos}")

    current_qpos = env.sim.data.get_joint_qpos(joint_name).copy()
    print(f"Current apple qpos: {current_qpos}")

    new_qpos = np.concatenate([target_pos, current_qpos[3:]])
    print(f"New apple qpos: {new_qpos}")

    env.sim.data.set_joint_qpos(joint_name, new_qpos)
    env.sim.data.set_joint_qvel(joint_name, np.zeros(6))
    env.sim.forward()

    final_apple_pos = env.sim.data.body_xpos[env.obj_body_id["obj"]]
    print(f"Apple pos after teleport: {final_apple_pos}")
    print(f"Distance to gripper: {np.linalg.norm(gripper_pos - final_apple_pos):.4f} m")
    print("SUCCESS")
except Exception as e:
    print(f"FAILED with: {type(e).__name__}: {e}")
    traceback.print_exc()
