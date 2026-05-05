"""Verify handle position is correctly resolved."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env import MyTurnOnSinkFaucet
from robosuite.controllers import load_composite_controller_config

robots = "PandaOmron"
controller_config = load_composite_controller_config(controller=None, robot=robots)

env = MyTurnOnSinkFaucet(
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
sink_pos = np.array(env.sink.pos)

print(f"Sink naming_prefix: '{env.sink.naming_prefix}'")
handle_body_name = "{}handle".format(env.sink.naming_prefix)
print(f"Looking for body: '{handle_body_name}'")

try:
    handle_body_id = env.sim.model.body_name2id(handle_body_name)
    handle_pos = env.sim.data.body_xpos[handle_body_id]
    print(f"\nGripper pos: {gripper_pos}")
    print(f"Sink center: {sink_pos}, distance to gripper: {np.linalg.norm(gripper_pos - sink_pos):.3f} m")
    print(f"Handle pos:  {handle_pos}, distance to gripper: {np.linalg.norm(gripper_pos - handle_pos):.3f} m")
    print(f"\nHandle vs sink center offset: {handle_pos - sink_pos}")
    print("\nSUCCESS: handle body found")
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {e}")
    print("\nAvailable body names containing 'handle':")
    for i in range(env.sim.model.nbody):
        name = env.sim.model.body_id2name(i)
        if "handle" in name.lower():
            print(f"  - {name}")
