#!/usr/bin/env python3
"""Measure straight-line speed from BasicRun checkpoints in MuJoCo Warp."""

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import mjlab_microduck.tasks  # noqa: F401

TASK = "Mjlab-BasicRun-Flat-MicroDuck"
WARMUP_S = 1.0
MEASURE_S = 10.0
WINDOW_S = 0.2
PEAK_TILT_COS = math.cos(math.radians(45))
FALL_TILT_COS = math.cos(math.radians(60))


def build_env(num_envs, seed, device, task=TASK, heading_error_clip=None):
    cfg = load_env_cfg(task, play=True)
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = WARMUP_S + MEASURE_S + 1.0
    cfg.curriculum.clear()
    cfg.events.pop("push_robot", None)
    # Align the spawn heading with the measured world-x direction.
    cfg.events["reset_base"].params["pose_range"]["yaw"] = (0.0, 0.0)
    command = cfg.commands["twist"]
    if heading_error_clip is not None:
        if not hasattr(command, "heading_error_clip"):
            raise ValueError("This benchmark task does not expose heading feedback")
        command.heading_error_clip = heading_error_clip
    command.resampling_time_range = (20.0, 20.0)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (0.0, 0.0)
    command.rel_turn_in_place_envs = 0.0
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    command.rel_forward_envs = 0.0
    command.rel_world_envs = 0.0
    command.init_velocity_prob = 0.0
    return ManagerBasedRlEnv(cfg=cfg, device=device)


@torch.inference_mode()
def measure(env, wrapper, policy, target, seed):
    env.command_manager.get_term("twist").cfg.ranges.lin_vel_x = (target, target)
    wrapper.seed(seed)
    obs, _ = wrapper.reset()
    robot = env.scene["robot"]
    dt = env.step_dt
    warmup_steps = round(WARMUP_S / dt)
    measure_steps = round(MEASURE_S / dt)
    window_steps = round(WINDOW_S / dt)
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    speed_samples, body_speed_samples, upright_samples = [], [], []
    heading_error_sum = torch.zeros((), device=env.device)
    upright_count = torch.zeros((), device=env.device, dtype=torch.long)
    for step in range(warmup_steps + measure_steps):
        obs, _, done, _ = wrapper.step(policy(obs))
        vx = robot.data.root_link_lin_vel_w[:, 0]
        vertical = -robot.data.projected_gravity_b[:, 2]
        # Exclude auto-reset states and stop counting an episode at its first fall.
        alive &= ~done.bool() & vx.isfinite() & (vertical > FALL_TILT_COS)
        if step >= warmup_steps:
            upright = alive & (vertical > PEAK_TILT_COS)
            speed_samples.append(torch.where(alive, vx, 0.0))
            upright_samples.append(upright)
            body_speed_samples.append(torch.where(alive, robot.data.root_link_lin_vel_b[:, 0], 0.0))
            w, x, y, z = robot.data.root_link_quat_w.unbind(dim=-1)
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
            heading_error_sum += torch.where(upright, yaw.abs(), 0.0).sum()
            upright_count += upright.sum()

    speed = torch.stack(speed_samples, dim=1)
    body_speed = torch.stack(body_speed_samples, dim=1)
    upright = torch.stack(upright_samples, dim=1)
    peak, p99, sustained_peak = peaks(speed, upright, window_steps)
    body_peak, body_p99, body_window = peaks(body_speed, upright, window_steps)
    return (
        peak, p99, sustained_peak, speed.mean().item(), body_speed.mean().item(),
        torch.rad2deg(heading_error_sum / upright_count).item(), alive.sum().item(),
        body_peak, body_p99, body_window,
    )


def peaks(speed, upright, window_steps):
    episode_peaks = speed.masked_fill(~upright, float("-inf")).amax(dim=1)
    episode_peaks = episode_peaks[episode_peaks.isfinite()]
    windows = speed.unfold(1, window_steps, 1).mean(dim=-1)
    valid_windows = upright.unfold(1, window_steps, 1).all(dim=-1)
    sustained_peak = windows.masked_fill(~valid_windows, float("-inf")).amax()
    return (
        episode_peaks.max().item() if episode_peaks.numel() else float("nan"),
        torch.quantile(episode_peaks, 0.99).item() if episode_peaks.numel() else float("nan"),
        sustained_peak.item() if sustained_peak.isfinite() else float("nan"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--speeds", nargs="+", type=float, default=[0.8, 1.0, 1.2, 1.4])
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--heading-error-clip", type=float)
    args = parser.parse_args()
    if args.num_envs < 1 or any(not math.isfinite(v) or v <= 0 for v in args.speeds):
        parser.error("num-envs and speeds must be positive, and speeds must be finite")
    for path in args.checkpoints:
        if not path.is_file():
            parser.error(f"checkpoint not found: {path}")

    agent = load_rl_cfg(args.task)
    if args.heading_error_clip is not None and (
        not math.isfinite(args.heading_error_clip) or args.heading_error_clip <= 0
    ):
        parser.error("heading-error-clip must be positive and finite")
    env = build_env(args.num_envs, args.seed, args.device, args.task, args.heading_error_clip)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    try:
        runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
        runner = runner_cls(wrapper, asdict(agent), device=args.device)
        for checkpoint in args.checkpoints:
            runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
            policy = runner.get_inference_policy(device=args.device)
            for target in args.speeds:
                (peak, p99, window, mean, body_mean, heading_error, survivors,
                 body_peak, body_p99, body_window) = measure(env, wrapper, policy, target, args.seed)
                print(
                    f"RESULT {checkpoint} target={target:.2f} peak={peak:.3f} "
                    f"peak_p99={p99:.3f} peak_0.2s={window:.3f} mean_10s={mean:.3f} "
                    f"mean_body_10s={body_mean:.3f} heading_mae_deg={heading_error:.1f} "
                    f"survived={survivors}/{args.num_envs} "
                    f"body_peak={body_peak:.3f} body_peak_p99={body_p99:.3f} body_peak_0.2s={body_window:.3f}",
                    flush=True,
                )
    finally:
        wrapper.close()


if __name__ == "__main__":
    main()
