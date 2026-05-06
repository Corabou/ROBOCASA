"""Curriculum variant of MyOpenOven.

Each episode starts with the oven door already partially open by
`start_open_fraction` (in [0, 1]). The training callback shrinks this value as
the agent's success rate improves, so the policy ultimately solves the original
task (door fully closed at episode start) but bootstraps from easier instances.

`start_open_fraction` is an *instance* attribute so SB3's
`vec_env.set_attr("start_open_fraction", x)` propagates to all subprocesses.
"""
from __future__ import annotations

import numpy as np

from .my_open_oven import MyOpenOven


class MyOpenOvenCurriculum(MyOpenOven):
    """OpenOven where the door starts partially open."""

    DEFAULT_START_OPEN_FRACTION = 0.6

    def __init__(self, *args, start_open_fraction: float | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.start_open_fraction = (
            self.DEFAULT_START_OPEN_FRACTION
            if start_open_fraction is None
            else float(start_open_fraction)
        )

    # robosuite hook: scene reset. Parent's _setup_scene closes the door, then we
    # nudge the joint to start_open_fraction * π/2 rad.
    def _setup_scene(self):
        super()._setup_scene()
        if self.start_open_fraction > 1e-3:
            target_qpos = float(self.start_open_fraction) * self.DOOR_OPEN_REF
            jid = self.sim.model.joint_name2id(self.DOOR_JOINT_NAME)
            qpos_addr = int(self.sim.model.jnt_qposadr[jid])
            self.sim.data.qpos[qpos_addr] = target_qpos
            self.sim.forward()  # propagate the change to body / site positions

    def get_curriculum_fraction(self) -> float:
        """Getter callable via SubprocVecEnv.env_method (bypasses wrappers)."""
        return float(self.start_open_fraction)

    def set_curriculum_fraction(self, value: float) -> float:
        """Setter callable via SubprocVecEnv.env_method().

        SB3's `vec_env.set_attr` only sets the attribute on the OUTERMOST
        wrapper (Monitor in our case), so the underlying env never sees the
        update. Calling this via `env.env_method("set_curriculum_fraction", v)`
        bypasses every wrapper (Monitor / GymWrapper forward unknown calls via
        __getattr__) and reaches MyOpenOvenCurriculum directly.
        """
        self.start_open_fraction = float(value)
        return self.start_open_fraction

    # Robosuite envs don't have _get_info, so wrap _post_action instead.
    def _post_action(self, action):
        reward, done, info = super()._post_action(action)
        info["start_open_fraction"] = float(self.start_open_fraction)
        return reward, done, info


def register_custom_env_curriculum() -> None:
    from robosuite.environments.base import register_env
    register_env(MyOpenOvenCurriculum)
