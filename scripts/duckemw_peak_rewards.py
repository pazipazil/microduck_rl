"""Reward terms for the DuckEMW peak-speed continuation experiments."""

import math

import torch
from mjlab.managers.manager_base import ManagerTermBase


class UprightSpeedWindow(ManagerTermBase):
    """Reward sustained body-forward speed above the threshold."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._steps = max(1, round(cfg.params["window_s"] / env.step_dt))
        self._speed = torch.zeros((self._steps, env.num_envs), device=env.device)
        self._valid = torch.zeros_like(self._speed, dtype=torch.bool)
        self._slot = 0

    def reset(self, env_ids=None):
        env_ids = slice(None) if env_ids is None else env_ids
        self._speed[:, env_ids] = 0.0
        self._valid[:, env_ids] = False

    def __call__(self, env, window_s, threshold_mps, full_reward_mps, max_tilt_deg):
        del window_s
        robot = env.scene["robot"]
        vx = robot.data.root_link_lin_vel_b[:, 0]
        upright = -robot.data.projected_gravity_b[:, 2] > math.cos(math.radians(max_tilt_deg))
        self._valid[self._slot] = vx.isfinite() & upright & ~env.reset_buf
        self._speed[self._slot] = torch.nan_to_num(vx, nan=0.0, posinf=0.0, neginf=0.0)
        self._slot = (self._slot + 1) % self._steps
        mean_speed = self._speed.mean(dim=0)
        score = ((mean_speed - threshold_mps) / (full_reward_mps - threshold_mps)).clamp(0.0, 1.0)
        return torch.where(self._valid.all(dim=0), score, 0.0)


class PushOffActionRate(ManagerTermBase):
    """Reduce the knee and ankle action-rate cost during loaded propulsion."""

    def __init__(self, cfg, env):
        super().__init__(env)
        names = env.action_manager.get_term("joint_pos").target_names
        self._indices = torch.tensor(
            [[names.index(f"{side}_{joint}") for joint in ("knee", "ankle")] for side in ("left", "right")],
            device=env.device,
        )

    def __call__(self, env, discount, min_speed_mps, min_forward_force_n, min_normal_force_n):
        robot = env.scene["robot"]
        feet = env.scene["feet_ground_contact"].data
        force = feet.force
        # Orient the ground contact force upward on the robot for both feet.
        force = force * force[..., 2:].sign()
        yaw = robot.data.heading_w
        direction = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
        forward_force = (force[..., :2] * direction[:, None, :]).sum(dim=-1)
        push_off = (
            (feet.found > 0)
            & (force[..., 2] > min_normal_force_n)
            & (forward_force > min_forward_force_n)
            & (robot.data.root_link_lin_vel_b[:, :1] > min_speed_mps)
            & (-robot.data.projected_gravity_b[:, 2:3] > math.sqrt(0.5))
            & ~env.reset_buf[:, None]
        )
        change = (env.action_manager.action - env.action_manager.prev_action).square()
        selected = change[:, self._indices].sum(dim=-1)
        discountable = torch.where(push_off, selected, 0.0).sum(dim=-1)
        return change.sum(dim=-1) - discount * discountable
