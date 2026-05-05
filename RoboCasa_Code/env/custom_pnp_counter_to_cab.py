"""
Custom PnPCounterToCab environment with modified reward function.

This class inherits from the original RoboCasa PnPCounterToCab environment
and allows you to customize the reward function without modifying the
original robocasa or skrl packages.

Usage:
    from env import MyPnPCounterToCab
    
    env = MyPnPCounterToCab(
        robots="PandaOmron",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["robot0_agentview_center"],
        camera_heights=128,
        camera_widths=128,
        control_freq=20,
        reward_shaping=True,
    )
"""

import sys
import os
import robocasa
# Add robocasa to path if not already there
robocasa_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'robocasa')
if robocasa_path not in sys.path:
    sys.path.insert(0, robocasa_path)

from robocasa.environments.kitchen.atomic.kitchen_pick_place import PickPlaceCounterToCabinet
import robocasa.utils.object_utils as OU
import numpy as np


class MyPnPCounterToCab(PickPlaceCounterToCabinet):
    """
    PnPCounterToCab environment with modified reward function.
    
    This class inherits from the original PickPlaceCounterToCabinet and overrides
    the reward() method to implement a custom reward function.
    
    """
    
    def __init__(self, *args, **kwargs):
        """
        Initialize the custom environment.
        All arguments are passed to the parent PickPlaceCounterToCabinet class.

        This environment fixes the kitchen layout to a single configuration
        while allowing object positions to vary.

        Curriculum mode (curriculum_stage):
          - None (default): normal mode, apple sampled randomly on the counter
          - 0: apple teleported just below the gripper at every reset
               (transport+place is the only thing left to learn)
          - 1: apple teleported a few cm in front of the gripper
               (short reach + grasp + transport+place)
          - 2: equivalent to None (normal mode, full task)
        """
        if 'layout_ids' not in kwargs:
            kwargs['layout_ids'] = [1]
        if 'style_ids' not in kwargs:
            kwargs['style_ids'] = [1]

        self.custom_seed = kwargs.get('seed', 0)
        self.curriculum_stage = kwargs.pop('curriculum_stage', None)

        super().__init__(*args, **kwargs)
        
    
    def _reset_internal(self):
        """
        After the standard RoboCasa reset (which samples the apple position
        randomly on the counter), if curriculum_stage is set, we forcibly
        teleport the apple to a chosen position relative to the gripper.

        Stage 0: apple just below the gripper (almost in the grip).
        Stage 1: apple ~10 cm in front of the gripper.
        Stage 2 / None: no override (normal task).
        """
        super()._reset_internal()

        if self.curriculum_stage is None or self.curriculum_stage >= 2:
            return

        try:
            gripper_pos = self.sim.data.site_xpos[
                self.robots[0].eef_site_id["right"]
            ].copy()

            if isinstance(self.objects, dict):
                apple_obj = self.objects.get("obj")
            else:
                apple_obj = None
                for o in self.objects:
                    if getattr(o, "name", None) == "obj":
                        apple_obj = o
                        break
            if apple_obj is None:
                print(f"[Curriculum stage {self.curriculum_stage}] apple object not found")
                return

            joint_name = apple_obj.joints[0]

            if self.curriculum_stage == 0:
                offset = np.array([0.0, 0.0, -0.03])
            else:
                offset = np.array([0.10, 0.0, -0.05])

            target_pos = gripper_pos + offset

            current_qpos = self.sim.data.get_joint_qpos(joint_name).copy()
            new_qpos = np.concatenate([target_pos, current_qpos[3:]])
            self.sim.data.set_joint_qpos(joint_name, new_qpos)
            self.sim.data.set_joint_qvel(joint_name, np.zeros(6))

            self.sim.forward()
        except (AttributeError, KeyError, IndexError, ValueError) as e:
            print(f"[Curriculum stage {self.curriculum_stage}] reposition failed: {e}")

    def _get_obj_cfgs(self):
        """
        Override to set specific objects:
        - Sample object (obj): always apple_1
        - Distractor objects: always bowl_1
        """
        
        cfgs = []
        
        # Get the base path for robocasa objects
        base_path = os.path.join(robocasa.models.assets_root, "objects", "objaverse")
        # print("base_path", base_path)
        # Sample object: always apple_1 (using full path to model.xml)
        apple_1_path = os.path.join(base_path, "apple", "apple_1", "model.xml")
        # print("apple_1_path", apple_1_path)
        cfgs.append(
            dict(
                name="obj",
                obj_groups=apple_1_path,  # Force apple_1 as the sample object
                graspable=True,
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(
                        ref=self.cab,
                    ),
                    size=(0.60, 0.30),
                    pos=(0.0, -1.0),
                    offset=(0.0, 0.10),
                ),
            )
        )

        # Distractor on counter: always bowl_1 (using full path to model.xml)
        bowl_1_path = os.path.join(base_path, "bowl", "bowl_1", "model.xml")
        cfgs.append(
            dict(
                name="distr_counter",
                obj_groups=bowl_1_path,  # Force bowl_1 as distractor
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(
                        ref=self.cab,
                    ),
                    size=(1.0, 0.30),
                    pos=(0.0, 1.0),
                    offset=(0.0, -0.05),
                ),
            )
        )

        return cfgs
        
    def _get_placement_initializer(self, cfg_list, z_offset=0.01):
        """
        Override to enforce deterministic placement for fixtures (appliances),
        while allowing random placement for objects.
        """
        sampler = super()._get_placement_initializer(cfg_list, z_offset)
        
        # Check if this sampler is for fixtures (appliances)
        # Fixture configs usually have type="fixture"
        is_fixture_placement = False
        if cfg_list and len(cfg_list) > 0:
            if cfg_list[0].get("type") == "fixture":
                is_fixture_placement = True
        
        if is_fixture_placement:
            # Use the environment seed for fixture placement to ensure deterministic behavior
            # appliances will stay in place throughout the run (assuming constant seed for env)
            # but will change if you change the training run seed.
            
            # Retrieve the seed captured in __init__
            seed_val = getattr(self, "custom_seed", 0)
            if seed_val is None:
                seed_val = 0
                
            fixed_rng = np.random.default_rng(seed=seed_val)
            
            # Set the RNG for the main sampler
            sampler.rng = fixed_rng
            
            # Set the RNG for all sub-samplers
            if hasattr(sampler, "samplers"):
                for sub_sampler in sampler.samplers.values():
                    sub_sampler.rng = fixed_rng
                    
        return sampler
        
    def reward(self, action=None):
        """
        Reward shaping v4 — anti-reward-hacking.

        Key changes vs v3:
          - Lift bonus is conditioned on grasped=True (was always-on).
            This blocks the bowl-hacking path, where the agent moved
            the bowl which incidentally bumped the apple, triggering
            the lift bonus without an actual grasp.
          - Grasp bonus is amplified (8 -> 15) so that holding the
            apple is clearly more rewarding than just touching it.
          - Reach bonus only paid when very close, to prevent the
            "hover near apple forever" local optimum.
        """
        try:
            obj_pos = self.sim.data.body_xpos[self.obj_body_id["obj"]]
            gripper_pos = self.sim.data.site_xpos[
                self.robots[0].eef_site_id["right"]
            ]
            cab_pos = np.array(self.cab.pos)
        except (AttributeError, KeyError, IndexError):
            return 0.0

        reward = 0.0
        grasped = OU.check_obj_grasped(self, "obj")
        inside = OU.obj_inside_of(self, "obj", self.cab)
        d_gripper_obj = np.linalg.norm(gripper_pos - obj_pos)

        if not grasped and not inside:
            if d_gripper_obj < 0.10:
                reward += 0.3 * (1.0 - np.tanh(8.0 * d_gripper_obj))

        if action is not None and not grasped and not inside:
            if d_gripper_obj < 0.08:
                gripper_cmd = float(action[-1])
                close_amount = max(0.0, -gripper_cmd)
                reward += 3.0 * close_amount

        if grasped:
            reward += 15.0
            obj_height = obj_pos[2]
            lift_height = max(0.0, obj_height - 0.90)
            reward += min(3.0, 15.0 * lift_height)
            d_obj_cab = np.linalg.norm(obj_pos - cab_pos)
            reward += 3.0 * (1.0 - np.tanh(1.5 * d_obj_cab))

        if inside:
            reward += 20.0
            if action is not None:
                gripper_cmd = float(action[-1])
                open_amount = max(0.0, gripper_cmd)
                reward += 5.0 * open_amount

        if self._check_success():
            reward += 50.0

        if action is not None:
            reward -= 1e-4 * float(np.square(action).sum())

        return float(reward)
 

# Example of how to register this environment with robosuite if needed
def register_custom_env():
    """
    Register the custom environment with robosuite.
    This allows you to use robosuite.make("MyPnPCounterToCab", ...)
    """
    import robosuite
    from robosuite.environments.base import register_env
    
    register_env(MyPnPCounterToCab)
