# Swizzle roller环境设计

**日期:** 2026-07-23
**分支:** `new_pre_alpha_rollers`

## 目标

一个独立的轮子任务，产生一个干净的经典葫芦步：两个刀片都保持在地面上，腿张开并拉回，对称地（沙漏模式）排列，推动鸭子向前。这是与交替步态（`Mjlab-Velocity-Flat-MicroDuck-Rollers`）相比更简单、更稳定的替代方案，动机是步态在真实机器人上难以转移。步态环境保持不变。

仿真到真机迁移（sim2real）是一个目标：使用相同的机器人、观察、命令语义、域随机化和ONNX导出，就像步态环境一样，因此它**部署相同**（`microduck_runtime ... --roller`，相同的标志）。

## 方法（选择：A — 移除反葫芦步态 + 奖励葫芦步态的定义特征）

基础轮子速度配方 *自然* 地收敛到葫芦步态（这是我们为步态所对抗的吸引子）。因此，实现干净葫芦步态的最简单方式是**移除反葫芦步态的机制**并**奖励葫芦步态的定义特征**（对称性、脚部接地）。无需相位脚步态编程。

拒绝：B（显式葫芦步态脚模式塑造）和C（相位驱动脚步态编程轨迹）——更复杂，只有在A的葫芦步态看起来杂乱无章（节奏/振幅）时才需要。

## 结构

- 新文件 `src/mjlab_microduck/tasks/microduck_velocity_swizzle_env_cfg.py`，包含 `make_microduck_velocity_swizzle_env_cfg(play=False)` 和 `MicroduckSwizzleRlCfg`。
  从 `make_velocity_env_cfg()` 开始构建，模仿 `microduck_velocity_rollers_env_cfg.py` 的结构（观察器、域随机化、命令、课程调度）。
- 将 `Mjlab-Velocity-Swizzle-MicroDuck` 注册到 `tasks/__init__.py`。
- 从步幅环境复用所有 sim2real 代码：机器人配置、61D 观察布局、命令（cmd_x 推/减速/刹车，直线：`ang_vel_z=(0,0)`，`heading_hold`）、所有 DR 事件及课程调度（com，轮子摩擦力）、`action_over_limit`，以及 ONNX 导出路径。

## 奖励配方

**保留**（任务 + 稳定性 + 仿真到真实机迁移）：
`wheel_speed`（向前推进，任务），`braking`，`upright`，`com_height_target`，`pose`，`forward_lean`，`heading_hold`，`action_over_limit`，`feet_flat`，`self_collisions`，正则化项（`action_rate_l2` + 课程调度，`neck_action_rate_l2`，`neck_joint_pos_l2`，`joint_torques_l2`）。

**移除**（步幅 / 反葫芦步机制）：
`single_support`，`glide`，`skating_air_time`，`gait_symmetry`，`hip_roll_neutral`（最后一个会与葫芦步的横向运动作斗争）。

新增 (pro-swizzle):
- `leg_symmetry` — 奖励左腿和右腿的镜像。机器人使用镜像的左/右符号约定，因此每对配置的对称性满足`q_left + q_right ≈ 0`。返回`-mean_pairs |q_left + q_right|`（L1，常数梯度——与现有的`bilateral_symmetry_penalty`形式相同）关于腿关节对（髋Yaw，髋Roll，髋Pitch，膝，踝关节）；与正权重一起使用，以惩罚不对称性并偏好对称的换位。这是换位的定义特征。（实现：现有的`bilateral_symmetry_penalty`显式地包含左/右）
  索引列表；添加一个薄包装，使其在运行时通过名称解析 L/R 腿关节对，以便可以在不使用硬编码索引的情况下进行配置。
- `grounded` — 在蹬地时奖励双侧轮滑鞋同时接触地面（n_contact == 2），使双脚保持贴地，符合经典葫芦步。权重较小。新增 MDP 函数，参照 `single_support_reward` 实现双脚支撑奖励。与其他奖励一样，以 `cmd_x >= 0` 为启用条件。

让`hip_roll`处于松散姿态（就像步态环境那样），这样腿就可以分开。

## 新的MDP函数（在`tasks/mdp.py`）

1. `leg_symmetry_reward(env, asset_cfg)` — 解决L/R腿关节对名称，返回`-mean_pairs |q_left + q_right|`（用于正权重）。
2. `grounded_reward(env, sensor_name, command_name)` — 奖励恰好两片刀片接触，按`clamp(cmd_x, 0)`缩放。

## 命令/仿真到真机（与轮滑相同）

`cmd_x` 推/滑/刹车，`lin_vel_y=0`，`ang_vel_z=(0,0)`（直线），全域随机化（接触点、头部接触点、质量/惯性、关节摩擦、机械臂、轮子摩擦、速度推力、IMU失真、编码器偏移、观测延迟），61D观测，`vel_scale=0.3`。
使用与轮滑轮滑策略相同的运行时标志部署。

## PPO配置

重用 `MicroduckRollersRlCfg` 的超参数（相同的 actor 和 critic 的 512-256-128 ELU 结构）
PPO settings, `entropy_coef=0.03`), new `experiment_name`/`run_name` = `velocity_swizzle`.

## 测试 / 验证

- 冒烟测试：`uv run train Mjlab-Velocity-Swizzle-MicroDuck --env.scene.num-envs 16
  --agent.max-iterations 2` runs without error; `leg_symmetry` and `grounded` 出现在奖励日志中。
- 观看真实运行：`leg_symmetry` 高（对称），`grounded` 高（双脚落地），`wheel_speed` 上升（向前移动）。 视频：对称葫芦步，两个叶片在地面上。

## 调参旋钮（第一次运行后）

- 如果不够对称 → 提高 `leg_symmetry` 权重。
- 如果抬起双脚 → 提高 `grounded` 权重。
- 如果几乎不动 → 对称/落地权重相对于 `wheel_speed` 过高；降低它们。
- 如果葫芦步看起来杂乱（节奏/振幅）→ 升级到方法 B。
