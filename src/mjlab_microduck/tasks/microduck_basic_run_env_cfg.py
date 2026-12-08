"""Straight-line running curriculum for the current Microduck model."""

import math
from copy import deepcopy

from mjlab.managers import CurriculumTermCfg, RewardTermCfg

from . import mdp
from .microduck_velocity_env_cfg import (
    NUM_STEPS_PER_ENV,
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)


def make_basic_run_env_cfg(play: bool = False):
    cfg = make_microduck_velocity_env_cfg(play=play)
    command = cfg.commands["twist"]
    command.ranges.lin_vel_x = (0.8, 0.8) if play else (0.3, 0.55)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (0.0, 0.0)
    command.rel_standing_envs = 0.0
    command.rel_turn_in_place_envs = 0.0
    command.resampling_time_range = (12.0, 12.0)
    cfg.episode_length_s = 10.0
    cfg.events.pop("push_robot", None)

    cfg.rewards["forward_speed"] = RewardTermCfg(
        func=mdp.forward_speed_reward, weight=5.0, params={"vel_ref": 1.2}
    )
    cfg.rewards["heading_hold"] = RewardTermCfg(func=mdp.heading_hold_reward, weight=1.0)
    cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.15)
    cfg.rewards["pose"].weight = 0.15
    cfg.rewards["upright"].weight = 0.75
    cfg.rewards["upright"].params["std"] = math.sqrt(0.15)
    cfg.rewards["action_rate_l2"].weight = -0.05
    cfg.rewards["air_time"].weight = 0.0
    cfg.rewards["head_pose_tracking"].weight = 0.0

    cfg.curriculum.clear()
    if not play:
        cfg.curriculum["running_commands"] = CurriculumTermCfg(
            func=mdp.velocity_command_ranges_curriculum,
            params={
                "command_name": "twist",
                "forward_only": True,
                "update_lin_vel_y": False,
                "update_ang_vel_z": False,
                "velocity_stages": [
                    {
                        "step": iteration * NUM_STEPS_PER_ENV,
                        "lin_vel_range": speed,
                        "ang_vel_range": 0.0,
                    }
                    for iteration, speed in ((0, 0.55), (400, 0.8), (800, 1.0), (1200, 1.2))
                ],
            },
        )
    return cfg


BasicRunRlCfg = deepcopy(MicroduckRlCfg)
BasicRunRlCfg.experiment_name = "basic_run"
