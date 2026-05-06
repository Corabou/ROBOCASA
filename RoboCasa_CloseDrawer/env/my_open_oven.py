"""Custom OpenOven environment with a shaped reward for PPO.

Inherits from RoboCasa's OpenOven (drop-down oven door, atomic task).
The base env returns r=0 except a sparse +1 on success — too sparse for PPO from
scratch. We override reward() with a dense signal that guides:
    1. Move the end-effector toward the oven door front edge
    2. Open the door (joint angle increases)
    3. Big bonus on success
Plus a tiny action-regularization penalty.

Layout/style are pinned to (2, 1) so the kitchen is identical every reset; only
the robot start side (left/right of the oven) and distractor placement vary.
"""
from __future__ import annotations

import numpy as np
from robocasa.environments.kitchen.atomic.kitchen_doors import OpenOven


class MyOpenOven(OpenOven):
    """OpenOven with shaped reward."""

    # Tunable reward weights (kept as class attributes for easy sweeping)
    W_REACH = 1.0          # reach-distance shaping
    W_REACH_TOL = 1.0      # exp-tolerance reach bonus near the door
    # Open-state bonus (per step) — only active when EEF is near the door.
    # Without the proximity gate, the agent would farm this term by simply
    # standing back and letting gravity drop the door.
    W_OPEN = 4.0
    # Per-step progress reward: positive Δqpos × proximity gate.
    W_OPEN_PROG = 200.0
    W_NEAR_KAPPA = 5.0     # exp(-kappa * dist) is the proximity gate
    NEAR_DIST = 0.15       # within 15 cm counts as "at the door"
    W_SUCCESS = 100.0      # one-shot bonus on success
    W_ACTION = 1e-3        # L2 penalty on action

    # Approximate offset from the oven door body center to its front-bottom edge
    # (where the gripper should grab to pull the drop-down door open).
    # Y is the depth axis (lower = forward in the kitchen frame), Z is height.
    DOOR_GRAB_OFFSET = np.array([0.0, -0.18, -0.40])

    # Door joint name in the MuJoCo model (verified via explore script).
    DOOR_JOINT_NAME = "oven_main_group_door_joint"
    # Approximate fully-open angle (rad). The drop-down door rotates ~90° = π/2.
    DOOR_OPEN_REF = float(np.pi / 2)

    def __init__(self, *args, **kwargs):
        # Pin layout/style for reproducibility.
        kwargs.setdefault("layout_ids", [2])
        kwargs.setdefault("style_ids", [1])
        super().__init__(*args, **kwargs)

        self._door_body_id = None  # cached after the first reset
        self._door_qpos_addr = None
        self._initial_door_qpos = 0.0
        self._max_door_qpos_seen = 0.0  # for monotonic progress shaping

    # --- helpers ---------------------------------------------------------------

    def _door_body(self) -> int:
        if self._door_body_id is None:
            self._door_body_id = self.sim.model.body_name2id("oven_main_group_door")
        return self._door_body_id

    def _door_grab_target(self) -> np.ndarray:
        body_pos = self.sim.data.body_xpos[self._door_body()]
        return np.asarray(body_pos) + self.DOOR_GRAB_OFFSET

    def _eef_pos(self) -> np.ndarray:
        """World-frame end-effector position.

        We use the gripper's grip site directly via `eef_site_id` because
        `robot._hand_pos` returns coordinates in some internal frame that
        is *not* world frame (observed values like [-10.98, 8.57, 1.38]
        for a robot whose actual eef sits near [0.24, -0.95, 1.27]).
        """
        sid_dict = self.robots[0].eef_site_id  # {arm_name: site_id}
        sid = next(iter(sid_dict.values()))     # single-arm
        return np.asarray(self.sim.data.site_xpos[sid])

    def _door_qpos(self) -> float:
        """Raw door hinge angle (rad). 0 = closed, grows as the door opens."""
        if self._door_qpos_addr is None:
            jid = self.sim.model.joint_name2id(self.DOOR_JOINT_NAME)
            self._door_qpos_addr = int(self.sim.model.jnt_qposadr[jid])
        return float(self.sim.data.qpos[self._door_qpos_addr])

    def _door_open_amount(self) -> float:
        """Normalized door-open in [0, 1+]: 0 = closed, 1 = ~fully open."""
        return abs(self._door_qpos()) / self.DOOR_OPEN_REF

    # --- robosuite hooks -------------------------------------------------------

    def _reset_internal(self):
        super()._reset_internal()
        # invalidate caches: sim model can change between resets
        self._door_body_id = None
        self._door_qpos_addr = None
        self._initial_door_qpos = self._door_open_amount()
        self._prev_door_qpos = self._door_qpos()       # for Δ-progress reward
        self._max_door_qpos_seen = self._initial_door_qpos  # diagnostic only
        self._success_bonus_given = False              # one-shot success flag

    def reward(self, action=None):
        eef = self._eef_pos()
        target = self._door_grab_target()
        dist = float(np.linalg.norm(eef - target))
        gate = float(np.exp(-self.W_NEAR_KAPPA * dist))  # ~1 if close, ~0 far

        # 1. Reach shaping (always active — drives the gripper to the door)
        r_reach = -self.W_REACH * dist + self.W_REACH_TOL * np.exp(-3.0 * dist)

        # 2. Open-state bonus: gated by proximity so passively standing back
        # while gravity drops the door does NOT farm reward.
        d_now = self._door_open_amount()
        r_open_state = self.W_OPEN * d_now * gate

        # 3. Per-step progress reward: positive Δqpos × proximity gate.
        # Strong gradient signal *only when the robot is actively pushing*.
        cur_qpos = self._door_qpos()
        delta = max(0.0, cur_qpos - self._prev_door_qpos)
        r_progress = self.W_OPEN_PROG * delta * gate
        self._prev_door_qpos = cur_qpos

        # 4. Diagnostic only: track max so SB3 callback can plot it
        self._max_door_qpos_seen = max(self._max_door_qpos_seen, d_now)

        # 5. ONE-SHOT terminal success bonus (NOT per-step, otherwise the
        # agent earns +W_SUCCESS for every remaining step once is_open).
        if self._check_success() and not self._success_bonus_given:
            r_success = self.W_SUCCESS
            self._success_bonus_given = True
        else:
            r_success = 0.0

        # 6. Action regularization
        if action is not None:
            r_action = -self.W_ACTION * float(np.square(np.asarray(action)).sum())
        else:
            r_action = 0.0

        return r_reach + r_open_state + r_progress + r_success + r_action

    # --- override parent: pin the number of distractors so obs shape is fixed --
    # (Parent picks a random count in [1, 4); that breaks SubprocVecEnv stacking.)
    NUM_DISTRACTORS = 2  # constant: 2 counter distractors every episode

    def _get_obj_cfgs(self):
        """Pin every object to a fixed model so the obs shape is constant.

        - door_obj: apple_1 (no container -> no extra obs keys)
        - distr_counter_*: bowl_1 (also a simple model)
        Pin layout(2)/style(1) is set in __init__; combined with constant model
        choices this gives a fully fixed observation space across resets/envs.
        """
        import os
        import robocasa
        from robocasa.environments.kitchen.kitchen import fixture_is_type, FixtureType

        base = os.path.join(robocasa.models.assets_root, "objects", "objaverse")
        apple = os.path.join(base, "apple", "apple_1", "model.xml")
        bowl = os.path.join(base, "bowl", "bowl_1", "model.xml")

        cfgs = []
        if not fixture_is_type(self.fxtr, FixtureType.DISHWASHER):
            cfg = dict(
                name="door_obj",
                obj_groups=apple,
                graspable=True,
                placement=dict(
                    fixture=self.fxtr,
                    size=(0.30, 0.30),
                    pos=(None, -1.0),
                ),
            )
            if fixture_is_type(self.fxtr, FixtureType.OVEN):
                cfg["placement"]["try_to_place_in"] = "oven_tray"
                cfg["placement"]["size"] = (1.0, 0.45)
            cfgs.append(cfg)

        for i in range(self.NUM_DISTRACTORS):
            cfgs.append(
                dict(
                    name=f"distr_counter_{i+1}",
                    obj_groups=bowl,
                    placement=dict(
                        fixture=self.get_fixture(FixtureType.COUNTER, ref=self.fxtr),
                        sample_region_kwargs=dict(ref=self.fxtr),
                        size=(1.0, 0.50),
                        pos=(None, -1.0),
                        offset=(0.0, 0.10),
                    ),
                )
            )
        return cfgs

    # robosuite's `_post_action` returns `info = {}`. Override to inject
    # per-step diagnostics that SB3 callbacks can pick up.
    def _post_action(self, action):
        reward, done, info = super()._post_action(action)
        if not isinstance(info, dict):
            info = {}
        info["is_success"] = bool(self._check_success())
        info["max_door_open"] = float(self._max_door_qpos_seen)
        info["door_open_now"] = float(self._door_open_amount())
        return reward, done, info


def register_custom_env() -> None:
    """Register MyOpenOven so robosuite.make("MyOpenOven", ...) works."""
    from robosuite.environments.base import register_env
    register_env(MyOpenOven)
