# 设计 — 轮滑蹲滑（“蹲滑”按钮）

**日期 :** 2026-07-17
**状态 :** 设计验证，准备实施计划

## 背景

微鸭机器人会滑冰（policy roller，任务 `Mjlab-Velocity-Flat-MicroDuck-Rollers`)。
我们想要一个新的动作：在按下按钮时，它 **蹲下并继续滑行**（就像一个低姿态的滑冰者），保持约1秒，然后 **自己站起来** 并重新开始滑行。

用户的主要约束：**不修改 Rust 日期** (`apirrone/microduck_runtime`，安装为二进制文件）。因此，这个动作必须使用已经在 Rust 日期中存在的机制。

**关键发现：** Rust 日期已经有一个“按钮触发的一次性行为”槽位：`--ground-pick`。它由 **按钮 A**（上部）触发，执行一个由 **阶段** 控制的 ONNX 指令，持续固定时间，然后自动返回到主行为。特别的是，它使用 **完全相同的 61D 观察布局**，与滑冰行为完全兼容。这正是理想的载体，无需 Rust 代码。

接受的妥协：这个动作是 **一次性** 的（固定持续时间，没有“保持”）。蹲下的持续时间由槽位的周期决定。

## 保留的方案（方案 B）

创建一个在轮滑机器人上训练的新 MJLab 任务，该任务执行下滑 → 蹲滑 → 上升，由槽位地面拾取阶段的阶段控制。导出为 ONNX，并通过 `--ground-pick` 加载。无需任何 Rust 修改。

### 关联文件

| 文件 | 改动 |
|---|---|
| `src/mjlab_microduck/tasks/microduck_roller_crouch_env_cfg.py` | **新开发。** 采用混合轮滑 + 地面拾取的环境。 |
| `src/mjlab_microduck/tasks/mdp.py` | **添加**了奖励 `crouch_glide_height_by_phase`。 |
| `src/mjlab_microduck/tasks/__init__.py` | **添加**：保存 `Mjlab-RollerCrouch-Flat-MicroDuck`。 |

### 重用（不要重新发明轮子）

- **物理/轮滑机器人** ← `microduck_velocity_rollers_env_cfg.py` :
  `MICRODUCK_WALK_ROLLERS_ROBOT_CFG` (14个主动关节 + 4个被动轮),
  在`roller_blade`上安装接触传感器，轮轴摩擦随机化（`randomize_wheel_friction` + 课程调度），观测空间为14维（排除了轮子，通过`SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))`），`action.scale=1.0`，`kp_fw=200`。
- **机械阶段/一次性** ← `microduck_ground_pick_env_cfg.py` :
  使用 **命令** `microduck_mdp.GroundPickPhaseCommand` **原样重用**（生成 `[cos(2πφ), sin(2πφ), 0]`，该值将由运行时发送到twist槽位），头部/身体填充为零（`zero_command_padding`），终止`robot_state_is_nan`，`reset_action_history`。
- **DR sim2real** ← 从轮滑环境重用，不做任何更改（IMU对齐观测值，编码器偏差，BAM摩擦，臂架，轻推±0.2）。

## 心脏：以“梯形”高度为目标的控制

这是真正的创新。而不是下降嘴巴（地面拾取），我们将 **控制** 腰部高度（`trunk_base`中的`com_height`)**根据阶段**，并设置一个低门槛。

```
hauteur
 haute ┐                    ┌──   debout (rend la main à la policy roller)
       │ \                 /
  basse│  \_______________/       accroupi + glisse (palier 1 s)
       └───────────────────────► phase
       0   0.375      0.625   1
```

- φ ∈ [0, 0.375] : 下蹲下降
- φ ∈ [0.375, 0.625] : **保持下蹲**（= 1秒在4秒周期内）→ 滑行
- φ ∈ [0.625, 1.0] : 上升至站立轮滑姿势

**新奖励 `crouch_glide_height_by_phase(env, command_name, height_low,
height_high, hold_lo=0.375, hold_hi=0.625, std=...)`** 位于 `mdp.py`。
从命令中读取阶段，计算目标高度（线性插值从高到低再到高，保持在踏板上），根据`exp(-((h_mesurée - h_cible)/std)²)`进行奖励。
借鉴函数`com_height_target`(mdp.py:694)和`interpolated/multistage height target`已有的函数。

初始值：`height_high ≈ 0.11` m（站立轮滑高度，参见`com_height_target`轮滑0.0935–0.1235的带子），`height_low ≈ 0.075` m（下蹲；需要在玩乐中微调）。阶段从`atan2(sin, cos)`的命令中重建。

## 奖励

| 奖励 | 角色 | 来源 |
|---|---|---|
| `crouch_glide_height_by_phase` | 主要目标（高→低→高） | **新** |
| `wheel_speed` (减轻重量 ~2–3) | 保持动力，保持下蹲期间不减速 | roller env (`wheel_speed_reward`) |
| `upright` (约2)，`body_ang_vel` (−0.05)，`angular_momentum` (−0.02) | 平衡/稳定性 | roller env |
| `return_pose` (阶段结束) | 使站立轮滑姿势准备就绪以完成任务 | 参考`ground_pick_return_pose` |
| `feet_flat` (−2) | 平板状刃 → 稳定滑行 | roller env |
| `action_rate_l2`，`neck_action_rate_l2`，`joint_torques_l2`，`self_collisions` | 平滑/仿真到真实迁移 | 两个env |

**Explicitement PAS inclus :** `braking` (不希望停止)，`mouth_ground_proximity` / `mouth_perpendicular_to_ground` (不接触地面)，`skating_air_time` / `single_support` / `glide` (在动作期间没有步幅——我们被动滑行)。

## 训练

- `MicroduckRollerCrouchRlCfg` = 拷贝 `MicroduckRollersRlCfg`
  (MLP 512/256/128，ELU，obs_normalization，PPO，`experiment_name="roller_crouch"`).
- 保存到 `tasks/__init__.py`：
  `register_mjlab_task(task_id="Mjlab-RollerCrouch-Flat-MicroDuck", ...)`.
- 运行：
  ```bash
  uv run train Mjlab-RollerCrouch-Flat-MicroDuck \
    --env.scene.num-envs 4096 --agent.max_iterations 8000
  ```
- 以 **真实入口速度** 开始的仿真（机器人以轮滑开始前进），
  否则它在蹲下时将没有保持的动能。通过一个重置事件（非零初始速度）或在仿真开始时的推力来实现。

## 出口 + 部署（精确的运行时标志）

导出 ONNX（归一化器已被 `export.py` 热启动），然后：

```bash
microduck_runtime --variant pre-alpha --new-cmd-obs --roller \
  --model output.onnx \
  --new-dxl-imu --kp 200 --action-scale 0.8 \
  --max-linear-vel 0.6 --max-linear-vel-backward 0.5 --max-angular-vel 0.0 \
  --ground-pick roller_crouch.onnx \
  --ground-pick-period 5.0 \
  --ground-pick-kp-ratio 1.0 \
  --ground-pick-action-scale 0.8
```

按钮 **A** → 低姿滑行，然后回到轮滑策略。

**陷阱：训练与部署的不平等（对仿真到真机迁移至关重要）：**
- `--ground-pick-kp-ratio 1.0`：缺陷为 **0.6**（在动作期间降低 kp 到 120）。
  我们训练时 kp 为 200，因此需要强制设置为 **1.0** 以匹配。
- `--ground-pick-action-scale` 必须匹配 `action_scale` 的训练值（0.8 以上）。
- `--ground-pick-period 5.0` 必须匹配训练时的周期/运动长度（默认值为 4.0，我们保持不变）。

## 风险与验证

- **一次性固定时长：** 蹲下持续 `ground-pick-period` 秒后自动恢复站立姿势。
  没有自由滑行——这是方法 B 的一个接受限制。
- **动作期间的推进力：** 这一阶段替代了速度命令，因此 **没有主动推进力** 在蹲下期间。如果进入时的推进力不足，它会减速。因此，训练时使用了真实的进入速度。
- **验证：**
  1. 在仿真中（`play`）：它会下降，保持转动的车轮直到过渡阶段，然后自动站起而不摔倒，并且最终姿势正确地与站立姿势滚轮姿势重合。
  2. 在真机上：以低速启动，按 A 键，观察。
  3. 确认滚轮策略在返回后能够正确接管控制。

## 未解决的问题 / 需要确认的问题

- `height_low`（蹲下）的确切值——需要在实践中调整。
- 更好的方式来注入进入时的初始速度（事件重置 vs 初始推力）。
- `wheel_speed` 和 `crouch_glide_height_by_phase` 之间的相对权重（保持推进力的同时不阻止蹲下）。
