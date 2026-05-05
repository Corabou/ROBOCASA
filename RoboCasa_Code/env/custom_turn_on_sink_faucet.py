"""
Custom TurnOnSinkFaucet environment with shaped reward.

Single-stage atomic task: the robot must turn on the kitchen sink faucet
by rotating its handle. Success criterion (water_on) is True when the
handle joint position is in the open range (~0.40 < q < pi).

Compared to PnPCounterToCab this task is much simpler for PPO:
  - Single-phase: just reach + manipulate the handle (no grasp+transport+place)
  - Continuous success criterion (handle joint angle) gives a clean
    learning signal.
  - No distractor object that can be exploited via reward hacking.
"""

import os
import sys
import numpy as np

import robocasa
robocasa_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'robocasa')
if robocasa_path not in sys.path:
    sys.path.insert(0, robocasa_path)

from robocasa.environments.kitchen.atomic.kitchen_sink import TurnOnSinkFaucet


class MyTurnOnSinkFaucet(TurnOnSinkFaucet):
    """
    Custom TurnOnSinkFaucet with a dense reward shaping suitable for PPO.

    Reward components:
      1. Reach: gripper distance to the sink (proxy for handle position).
      2. Handle progress: continuous reward based on the handle joint
         angle, bounded by the configured success threshold (~0.40 rad).
      3. Success bonus: large terminal reward when water_on becomes True.
    """

    def __init__(self, *args, **kwargs):
        if 'layout_ids' not in kwargs:
            kwargs['layout_ids'] = [1]
        if 'style_ids' not in kwargs:
            kwargs['style_ids'] = [1]

        self.custom_seed = kwargs.get('seed', 0)
        super().__init__(*args, **kwargs)

    def _get_obj_cfgs(self):
        """
        Override to make the scene fully deterministic across resets.
        The parent class samples num_distr randomly in [1, 4) and uses
        obj_groups="all" which picks a different object each reset --
        both make the observation_space size vary, breaking SB3's
        vectorized env (which assumes a fixed observation shape).
        We pin a single distractor (apple_1) on the sink so that the
        observation has a fixed shape across resets.
        """
        base_path = os.path.join(robocasa.models.assets_root, "objects", "objaverse")
        apple_1_path = os.path.join(base_path, "apple", "apple_1", "model.xml")

        return [
            dict(
                name="distr_sink",
                obj_groups=apple_1_path,
                placement=dict(
                    fixture=self.sink,
                    size=(0.30, 0.40),
                    pos=(None, -1.0),
                ),
            ),
        ]

    def reward(self, action=None):
        """
        Shaped reward v4 for turning on the sink faucet.

        Critical fix vs v3:
          - The reach term used self.sink.pos which is the center of
            the sink basin, NOT the faucet handle. The robot learned
            to dive into the basin to minimize that distance, never
            actually approaching the handle. v4 uses the body named
            "<naming_prefix>handle" which is the actual handle on top
            of the faucet.
          - Progress shaping kept the same as v3 (no hacking by
            staying at q=0.39): small approach reward when water off,
            big reward when water actually flows.
        """
        try:
            gripper_pos = self.sim.data.site_xpos[
                self.robots[0].eef_site_id["right"]
            ]
        except (AttributeError, KeyError, IndexError):
            return 0.0

        handle_pos = None
        try:
            handle_body_name = "{}handle".format(self.sink.naming_prefix)
            handle_body_id = self.sim.model.body_name2id(handle_body_name)
            handle_pos = self.sim.data.body_xpos[handle_body_id]
        except (AttributeError, KeyError, ValueError):
            try:
                handle_pos = np.array(self.sink.pos)
            except (AttributeError, KeyError):
                return 0.0

        reward = 0.0

        d_gripper_handle = np.linalg.norm(gripper_pos - handle_pos)
        reward += 1.0 * (1.0 - np.tanh(3.0 * d_gripper_handle))

        try:
            handle_state = self.sink.get_handle_state(env=self)
            handle_q = float(handle_state.get("handle_joint", 0.0))
            water_on = bool(handle_state.get("water_on", False))
        except (AttributeError, KeyError, IndexError):
            handle_q = 0.0
            water_on = False

        if not water_on:
            approach = min(0.5, max(0.0, handle_q / 0.40) * 0.5)
            reward += approach
        else:
            reward += 5.0
            opening = min(1.0, (handle_q - 0.40) / 0.60)
            reward += 5.0 * opening

        if self._check_success():
            reward += 50.0

        if action is not None:
            reward -= 1e-4 * float(np.square(action).sum())

        return float(reward)
