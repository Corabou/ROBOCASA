"""Custom envs for the OpenOven / CloseOven project."""
from .my_open_oven import MyOpenOven, register_custom_env
from .my_open_oven_curriculum import (
    MyOpenOvenCurriculum,
    register_custom_env_curriculum,
)
from .my_close_oven import MyCloseOven, register_close_oven_env
from .my_close_drawer import MyCloseDrawer, register_close_drawer_env

__all__ = [
    "MyOpenOven",
    "MyOpenOvenCurriculum",
    "MyCloseOven",
    "MyCloseDrawer",
    "register_custom_env",
    "register_custom_env_curriculum",
    "register_close_oven_env",
    "register_close_drawer_env",
]
