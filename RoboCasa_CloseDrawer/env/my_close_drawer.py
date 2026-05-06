"""Custom CloseDrawer env (prismatic drawer, atomic).

Drawer starts open (parent's `_setup_scene` calls `open_door()`); the agent
must push it back into the cabinet. Sliding a prismatic drawer requires
real translational push from the gripper — there is no gravity exploit.

Reward (mirrors the lessons from MyCloseOven v2):

    r = -W_REACH * dist(eef, handle) + W_REACH_TOL * exp(-3 * dist)
        + W_PROG * max(0, Δqpos) * gate(dist)         # only when actively pushing closed
        + W_SUCCESS * one-shot when is_closed
        - W_ACTION * ||a||²

The closed-state bonus (which let MyCloseOven v1 farm "head on door") is NOT
in this reward — the agent only earns when the drawer is actually moving in.
"""
from __future__ import annotations

import os
import numpy as np
from robocasa.environments.kitchen.atomic.kitchen_drawer import CloseDrawer


class MyCloseDrawer(CloseDrawer):
    # Reward weights
    W_REACH = 1.0
    W_REACH_TOL = 1.0
    W_PROG = 500.0
    W_NEAR_KAPPA = 5.0
    W_SUCCESS = 200.0
    W_ACTION = 1e-3

    NUM_DISTRACTORS = 2

    def __init__(self, *args, **kwargs):
        # NOTE: we do NOT pin layout/style for the drawer task — many layouts
        # do not have a usable TOP_DRAWER and ManipulateDrawer's robot
        # placement loop loops forever in those cases. Let robocasa pick a
        # valid one each reset (the seed makes that deterministic per env).
        super().__init__(*args, **kwargs)
        self._joint_name = None
        self._handle_body_id = None
        self._joint_qpos_addr = None
        self._joint_range = None
        self._initial_qpos = 0.0
        self._prev_qpos = 0.0
        self._max_qpos_seen = 0.0
        self._success_bonus_given = False

    # --- helpers ---
    def _ensure_caches(self) -> None:
        if self._joint_name is None:
            self._joint_name = self.drawer.door_joint_names[0]
            jid = self.sim.model.joint_name2id(self._joint_name)
            self._joint_qpos_addr = int(self.sim.model.jnt_qposadr[jid])
            self._joint_range = tuple(self.sim.model.jnt_range[jid])
            handle_name = self._joint_name.replace("_slidejoint", "_door_handle_main")
            self._handle_body_id = self.sim.model.body_name2id(handle_name)

    def _drawer_qpos(self) -> float:
        self._ensure_caches()
        return float(self.sim.data.qpos[self._joint_qpos_addr])

    def _drawer_norm(self) -> float:
        """0 = fully open, 1 = fully closed (regardless of joint sign)."""
        self._ensure_caches()
        lo, hi = self._joint_range
        if hi == lo:
            return 0.0
        # qpos travels from hi (closed) to lo (open); normalize so closed = 1.
        return float((self._drawer_qpos() - lo) / (hi - lo))

    def _handle_pos(self) -> np.ndarray:
        self._ensure_caches()
        return np.asarray(self.sim.data.body_xpos[self._handle_body_id])

    def _eef_pos(self) -> np.ndarray:
        sid = next(iter(self.robots[0].eef_site_id.values()))
        return np.asarray(self.sim.data.site_xpos[sid])

    # --- robosuite hooks ---
    def _reset_internal(self):
        super()._reset_internal()
        self._joint_name = None
        self._handle_body_id = None
        self._joint_qpos_addr = None
        self._joint_range = None
        self._initial_qpos = self._drawer_qpos()
        self._prev_qpos = self._initial_qpos
        self._max_qpos_seen = self._initial_qpos
        self._success_bonus_given = False

    def reward(self, action=None):
        eef = self._eef_pos()
        target = self._handle_pos()
        dist = float(np.linalg.norm(eef - target))
        gate = float(np.exp(-self.W_NEAR_KAPPA * dist))

        # 1. Reach
        r_reach = -self.W_REACH * dist + self.W_REACH_TOL * np.exp(-3.0 * dist)

        # 2. Active CLOSING progress: positive Δqpos (qpos moves from negative
        # toward 0 as the drawer slides shut).
        cur = self._drawer_qpos()
        delta = max(0.0, cur - self._prev_qpos)
        r_progress = self.W_PROG * delta * gate
        self._prev_qpos = cur
        self._max_qpos_seen = max(self._max_qpos_seen, cur)

        # 3. Success (one-shot terminal bonus)
        if self._check_success() and not self._success_bonus_given:
            r_success = self.W_SUCCESS
            self._success_bonus_given = True
        else:
            r_success = 0.0

        # 4. Action regularization
        r_action = 0.0
        if action is not None:
            r_action = -self.W_ACTION * float(np.square(np.asarray(action)).sum())

        return r_reach + r_progress + r_success + r_action

    def _post_action(self, action):
        reward, done, info = super()._post_action(action)
        if not isinstance(info, dict):
            info = {}
        info["is_success"] = bool(self._check_success())
        info["drawer_norm_now"] = float(self._drawer_norm())  # 0=open .. 1=closed
        info["drawer_qpos_now"] = float(self._drawer_qpos())
        return reward, done, info

    # Pin distractor count (still random object models for now — the parent
    # uses obj_groups="all" which is fine; what breaks SubprocVecEnv is the
    # *count* varying, not the model). If the obs shape ends up varying after
    # all, swap to fixed model paths here.
    def _get_obj_cfgs(self):
        from robocasa.environments.kitchen.kitchen import FixtureType

        cfgs = []
        cfgs.append(
            dict(
                name="drawer_obj",
                obj_groups=("tool", "utensil"),
                graspable=True,
                max_size=(None, None, 0.10),
                placement=dict(
                    fixture=self.drawer,
                    size=(0.30, 0.30),
                    pos=(None, -0.75),
                ),
            )
        )
        for i in range(self.NUM_DISTRACTORS):
            cfgs.append(
                dict(
                    name=f"distr_counter_{i+1}",
                    obj_groups="all",
                    placement=dict(
                        fixture=self.get_fixture(FixtureType.COUNTER, ref=self.drawer),
                        sample_region_kwargs=dict(ref=self.drawer),
                        size=(1.0, 0.50),
                        pos=(None, -1.0),
                        offset=(0.0, 0.10),
                    ),
                )
            )
        return cfgs


def register_close_drawer_env() -> None:
    from robosuite.environments.base import register_env
    register_env(MyCloseDrawer)
