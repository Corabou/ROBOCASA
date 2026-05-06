"""Custom CloseOven env (drop-down door, atomic).

The drop-down door starts fully open (parent's `_setup_scene` calls
`open_door`); the agent must lift it shut against gravity. Since gravity
opposes the action, there is no "do-nothing" exploit — closing requires real
work from the gripper.

Reward design (mirrors MyOpenOven, with all signs flipped for closing):

    r = -W_REACH * dist(eef, door_grab_target)
        + W_REACH_TOL * exp(-3 * dist)
        + W_CLOSE      * (1 - door_open_amount) * gate(dist)         # open=0, closed=1
        + W_CLOSE_PROG * max(0, prev_qpos - cur_qpos) * gate(dist)   # Δqpos<0 = closing
        + W_SUCCESS    * one-shot when is_closed
        - W_ACTION     * ||a||²

`gate(dist) = exp(-W_NEAR_KAPPA * dist)` ensures the open/progress terms only
fire when the gripper is in contact range — no farming via gravity-stalled
positions. The Δ term gives an instantaneous gradient signal whenever the
agent is actively pushing the door upward.
"""
from __future__ import annotations

import os
import numpy as np
from robocasa.environments.kitchen.atomic.kitchen_doors import CloseOven


class MyCloseOven(CloseOven):
    # Reward weights.
    # NOTE: We removed the proximity-gated `close_state` term. With it, the
    # agent learned to "rest its head on the door" (gate≈1, door 50% closed)
    # and farm a +1.5/step reward indefinitely without ever fully closing it.
    # Now the agent gets reward ONLY when the door is actually moving toward
    # closed, plus a one-shot terminal bonus for full success.
    W_REACH = 1.0
    W_REACH_TOL = 1.0
    W_CLOSE_PROG = 500.0   # bumped up (was 200) to compensate for removed term
    W_NEAR_KAPPA = 5.0
    NEAR_DIST = 0.15
    W_SUCCESS = 200.0      # bigger terminal bonus
    W_ACTION = 1e-3

    # The drop-down door's body is the same as in OpenOven.
    DOOR_GRAB_OFFSET = np.array([0.0, -0.18, -0.40])
    DOOR_JOINT_NAME = "oven_main_group_door_joint"
    DOOR_OPEN_REF = float(np.pi / 2)  # only used for normalization in info dict

    NUM_DISTRACTORS = 2

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("layout_ids", [2])
        kwargs.setdefault("style_ids", [1])
        super().__init__(*args, **kwargs)
        self._door_body_id = None
        self._door_qpos_addr = None
        self._initial_door_qpos = 0.0
        self._prev_door_qpos = 0.0
        self._min_door_qpos_seen = 0.0  # diagnostic: how close to closed have we been?
        self._success_bonus_given = False

    # --- helpers ---
    def _door_body(self) -> int:
        if self._door_body_id is None:
            self._door_body_id = self.sim.model.body_name2id("oven_main_group_door")
        return self._door_body_id

    def _door_grab_target(self) -> np.ndarray:
        return np.asarray(self.sim.data.body_xpos[self._door_body()]) + self.DOOR_GRAB_OFFSET

    def _eef_pos(self) -> np.ndarray:
        sid = next(iter(self.robots[0].eef_site_id.values()))
        return np.asarray(self.sim.data.site_xpos[sid])

    def _door_qpos(self) -> float:
        if self._door_qpos_addr is None:
            jid = self.sim.model.joint_name2id(self.DOOR_JOINT_NAME)
            self._door_qpos_addr = int(self.sim.model.jnt_qposadr[jid])
        return float(self.sim.data.qpos[self._door_qpos_addr])

    def _door_open_amount(self) -> float:
        return abs(self._door_qpos()) / self.DOOR_OPEN_REF

    # --- robosuite hooks ---
    def _reset_internal(self):
        super()._reset_internal()
        self._door_body_id = None
        self._door_qpos_addr = None
        self._initial_door_qpos = self._door_qpos()
        self._prev_door_qpos = self._initial_door_qpos
        self._min_door_qpos_seen = self._initial_door_qpos
        self._success_bonus_given = False

    def reward(self, action=None):
        eef = self._eef_pos()
        target = self._door_grab_target()
        dist = float(np.linalg.norm(eef - target))
        gate = float(np.exp(-self.W_NEAR_KAPPA * dist))

        # 1. Reach (drives EEF to door — without this PPO has no spatial signal)
        r_reach = -self.W_REACH * dist + self.W_REACH_TOL * np.exp(-3.0 * dist)

        # 2. CLOSING progress ONLY: positive Δ where Δ = prev - cur (qpos
        # decreasing => door moving toward closed). Gated by proximity so
        # accidental door movement (e.g. distractor knocking it) does not pay.
        cur_qpos = self._door_qpos()
        d_now = self._door_open_amount()
        delta_close = max(0.0, self._prev_door_qpos - cur_qpos)
        r_progress = self.W_CLOSE_PROG * delta_close * gate
        self._prev_door_qpos = cur_qpos

        # 3. diagnostic
        self._min_door_qpos_seen = min(self._min_door_qpos_seen, cur_qpos)

        # 4. Success: ONE-SHOT terminal bonus (oven.is_closed())
        if self._check_success() and not self._success_bonus_given:
            r_success = self.W_SUCCESS
            self._success_bonus_given = True
        else:
            r_success = 0.0

        # 5. Action regularization
        if action is not None:
            r_action = -self.W_ACTION * float(np.square(np.asarray(action)).sum())
        else:
            r_action = 0.0

        return r_reach + r_progress + r_success + r_action

    def _post_action(self, action):
        reward, done, info = super()._post_action(action)
        if not isinstance(info, dict):
            info = {}
        info["is_success"] = bool(self._check_success())
        info["min_door_open"] = float(abs(self._min_door_qpos_seen) / self.DOOR_OPEN_REF)
        info["door_open_now"] = float(self._door_open_amount())
        return reward, done, info

    # Same fix as MyOpenOven: pin objects so observation shape is constant.
    def _get_obj_cfgs(self):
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


def register_close_oven_env() -> None:
    from robosuite.environments.base import register_env
    register_env(MyCloseOven)
