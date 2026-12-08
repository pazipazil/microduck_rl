# Spec — RL任务“射击一球”通过姿态跟踪完成

**Date** : 2026-07-24
**Branche** : `new_pre_alpha_ground_pick`
**Task id** : `Mjlab-Shoot-Flat-MicroDuck`

## 目标

通过 **跟踪 4 个关键帧的关节姿态轨迹** 进行的 **单次射击（shoot one-shot）** 操作学习。

```
STAND → PIED_ARRIÈRE (armement) → PIED_AVANT (frappe) → STAND (repos)
```

- **右腿**射门，**左腿**支撑。
- 无仿真球：通过跟踪姿势来学习动作（如`ground_pick` / crouch）。如果在部署时真的有球在机器人前面，它会受到撞击。
- Obs **61D** 统一与其它 microduck policies 相同 → 生成的 ONNX 模型可以直接部署到 runtime 的 **按钮槽**（one-shot：执行手势后将控制权交还给主策略）。

同样的任务`ground_pick`策略（编码在扭动槽中，然后按阶段放置，观测`[cos, sin, 0]`D，从速度继承的模拟到现实的DR）61。

## 非目标（YAGNI）

- 没有物理球，没有球接触或球速的奖励。
- 没有可配置的侧向（仅左侧配置；右侧可稍后对称化）。
- 没有行走/跌倒恢复：所有运动学相关术语都被移除。

## 架构

### 文件与记录
- `src/mjlab_microduck/tasks/microduck_shoot_env_cfg.py`
  - `make_microduck_shoot_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg`
  - `MicroduckShootRlCfg` (RslRlOnPolicyRunnerCfg, `experiment_name="shoot"`)
- 记录在 `src/mjlab_microduck/tasks/__init__.py`：
  `Mjlab-Shoot-Flat-MicroDuck` (可选变体 `-Rough-`)。
- 基础：继承自 velocity 环境（通过 `make_velocity_env_cfg` 作为 ground_pick），然后剥离所有与运动学相关的部分。
- 机器人：`MICRODUCK_WALK_ROBOT_CFG`（标准行走，14 个关节，没有轮滑）。
- `action.scale = 1.0`。

### Poses (占位符 → 从真机器人读取 via `read_pose.py`)
字典 `{nom_joint: rad}`，**14个关节**（不包括嘴巴）。文件环境的顶部。
- `STAND_POSE`：中立站位（~模拟中的HOME）。
- `KICK_BACK_POSE`：右髋部向后伸展，右膝部弯曲（瞄准）；左腿和脖子接近中立状态。
- `KICK_FWD_POSE`：右髋部向内弯曲，右膝部伸直（打击）；左腿和脖子接近中立状态。

开始时占位符可能是合理的（可调整），应替换为实际读取的数据。

### 命令与阶段
- 重用 `GroundPickPhaseCommand`：在 `command = [cos(2π·φ), sin(2π·φ), 0]` 槽中使用。
- **周期**：`SHOOT_PERIOD ≈ 2.5 s`（通过 `cfg.period` 配置）。
- **新标志 `randomize_phase`** 在 `GroundPickPhaseCommandCfg` / `GroundPickPhaseCommand`：
  - 默认值 `True`（非破坏性：`ground_pick` 保持当前行为不变）。
  - 射击将设置为 `False` → `reset()` 会将 φ 设置为 0 而不是 `rand()`。
  - 原因：每个会话从 STAND（机器人状态 = `default_joint_pos`）开始，φ = 0（STAND 目标）→ 重置时状态/目标的一致性（否则策略会从静止的初始位置瞬间进入“打击”姿态）。
  - **一致性不变量**：`STAND_POSE` 必须等于模拟中重置时关节姿态（`HOME_FRAME` / `default_joint_pos`，非零值：髋屈曲 ±0.4579，踝关节 ±0.4530，髋旋转 ±0.0873，头部/颈部屈曲 0.3491）。通过 `test_stand_pose_matches_home_standing_pose` 验证。初始为零的占位符破坏了这个不变量（在最终审查后修复）。

### 重置 (站立高度，无起始滑行)
- `reset_base.pose_range.z = (0.12, 0.13)` — **站立时的绝对高度**（`InitialStateCfg` 默认的根节点 `pos` 为 (0,0,0)，所以重置时的 z 为 0.12–0.13 m，
  该值为绝对高度。与起始站姿一致，避免重置后下落。
- **没有初始速度注入**（站立起跳，而不是蹲跳滑翔）。

### 表中未列出的继承奖励

环境从 velocity 继承了少量权重较低的通用正则项，保留 `angular_momentum` (−0.02) 和 `dof_pos_limits`，用于维持稳定。⚠️ 移除行走奖励 `soft_landing`。它读取已被左脚传感器取代的2 足传感器 `feet_ground_contact`，保留它会在第 1 步触发 KeyError，且它对站立射门无效。

### ⚠️ 传感器改名的影响

将脚部传感器从 `feet_ground_contact` 改为 `left_foot_ground_contact` 时，需要同步处理从 velocity 或 ground_pick 继承的所有旧名称引用。涉及以下各项。
- obs critic `foot_air_time`/`foot_contact`/`foot_contact_forces` → 更改为左脚脚踝传感器（critic 保留支撑信息；否则在环境构建时会引发 KeyError）。
- reward `soft_landing` → 移除 (参见上面的内容；否则在第 1 步出现 KeyError)。验证时实际构建环境，并至少执行一次 `step()`，因为奖励管理器在步进时才运行。

### ⚠️ 由策略学习重心转移（首次训练后的修订）

采集 BACK/FWD 姿态时，机器人由手扶持且双脚着地，所以各阶段的质心都**位于双脚之间**，距左脚向内约 4-5 cm。启用 `upright` 时，右脚一抬起机器人就会倾倒，任何策略都无法维持该姿态，因为支撑几何关系不允许。已在仿真中通过对比质心与双脚 site 位置验证。

采用由强化学习掌握平衡的方案。
- `mdp.com_over_support_foot` : 均勻高斯獎勵 (標準差 4 cm) 引導重心 (`root_com_pos_w`) 指向支撑脚，**受控** 于 `mdp.kick_engagement` (0 站立 STAND，1 擊打時保持)。重量 3.0。
- **拆分姿态跟踪**（`kick_pose_track` 和 `_l1` 上的 `joint_names` 参数）。射门动作为右腿及颈部和头部（std 0.35，约束较紧），支撑动作为左腿（std 0.9，权重 1.0，约束较松）。这样策略能通过髋部内收或骨盆侧移完成重心转移。上面的“平衡与支撑”表随之增加 `support_leg_pose`（1.0）和 `com_over_support`（3.0），`kick_pose_track` 与 `kick_pose_l1` 只跟踪射门动作涉及的 9 个关节（右腿与颈部）。

### 目标：通过阶段实现插值姿态跟踪
`mdp.py` 新增纯函数：
```python
kick_pose_target(phase, stand, back, forward, windup_end, kick_end, return_end) -> Tensor
```
在 4 段（归一化周期 [0,1)）之间插值矢量位置：
```
[0, windup_end)        STAND   → BACK      (armement,     défaut 0.35)
[windup_end, kick_end) BACK    → FORWARD   (frappe sèche, défaut 0.10 = "snap")
[kick_end, return_end) FORWARD → STAND     (retour,       défaut 0.30)
[return_end, 1.0)      STAND              (repos)
```
短促的击球段让关节目标快速变化，从而加快摆脚。3 个时间边界都可以配置。

分辨率关节 **按名称** (`asset.find_joints([name])`) — 不受顺序影响。

跟踪奖励 (始终激活，对齐如蹲姿)：
| 奖励 | 权重 | 角色 |
|---|---|---|
| `kick_pose_tracking` | 6.0 | 高斯对齐 `exp(-((q-cible)/std)²).mean`，标准差=0.4 |
| `kick_pose_l1` | 2.0 | 梯度常量早期的L1拉普拉斯估计 |

### 平衡/支撑（单腿 = 倾斜风险）
| 奖励 | 权重 | 角色 |
|---|---|---|
| `upright` | 2.0 | 垂直躯干 |
| `support_foot_grounded` (左脚) | 6.0 | 保持支撑脚平放（单脚传感器 → `found∈{0,1}` → 奖励∈{0,0.5} 在 `/2` 后，因此权重6.0 ≈ 最大贡献3.0） |
| `feet_flat` (左) | -1.0 | 左腿平放 |
| `self_collisions` | -1.0 | |
| `body_ang_vel` | -0.05 | |

`support_foot_grounded` : 重用 `feet_grounded_reward` 的机制
（ground_pick），但仅限于 **左脚**（接触传感器位于 `left_foot_collision`)。

### 正则化（轻量级 vs ground_pick — 忽略 snap）
| 奖励 | 权重 | 角色 |
|---|---|---|
| `action_rate_l2` | -0.5 | 轻量级：重物会杀死快速击打 |
| `neck_action_rate_l2` | -0.5 | 头部稳定 |
| `joint_torques_l2` | -1e-3 | |

**已弃用**（行走术语）：`track_linear_velocity`，`track_angular_velocity`，`air_time`，`foot_clearance`，`foot_swing_height`，`foot_slip`，`pose`。

### 观察 / 部署 (平等性)
- Obs **61D 相同** 于 ground_pick/roller：`[gyro(3), projected_gravity(3),
  joint_pos(14), joint_vel(14), last_action(14), command(13)]`，其中头部（4 维）和躯干（6 维）**填零**（`zero_command_padding`）。
- 同样的 DR 从速度（CoM、质量/惯性、舵机模型 BAM、骨骼、观测级别 IMU 偏移、编码器偏差、±0.3 的推力）模拟到真实机迁移，以 NaN 守卫结束。
- 通过现有的导出脚本导出 ONNX（已烘焙的归一化器）。
- 在运行时阶段的槽位中部署，例如：
  ```
  --ground-pick shoot.onnx --ground-pick-period 2.5 \
  --ground-pick-kp-ratio 1.0 --ground-pick-action-scale <match>
  ```
按钮 → 射出 → 自动返回主策略。

## 测试

- `tests/test_shoot.py` — 函数纯度：
  - `kick_pose_target` 至关键点：STAND 时 φ=0，BACK 至 `windup_end`，FORWARD 至 `kick_end`，STAND 在静止段；中间段插值；边界（每个姿态的最小值/最大值）。
  - 奖励值 `kick_pose_tracking` / `kick_pose_l1` 在简单情况下。
- `tests/test_shoot_cfg.py` — 环境使用正确的命令（`GroundPickPhaseCommand`，`randomize_phase=False`，周期）且预期的奖励存在/无移动项。
- 运行：`uv run --with pytest pytest tests/ -q`。

## 训练

```bash
uv run train Mjlab-Shoot-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max_iterations <N>
```
`Episode_Reward/kick_pose_tracking` (需要轮滑)。播放：脚本播放_latest。

## 未解决的问题 / 需要调整的点
- **时序** (风化/启动/返回) 和 **周期**：合理的snap缺陷，根据获得的步速和稳定性进行调整。
- **`action_rate` 的权重**：snap张力与sim2real迁移的平滑度之间的权衡；从轻启动(-0.5)。
- **可选增强（未在v1中采用）**：在击打段落中添加一个“右脚向前步速”的小奖励，以推动模拟球的力量。仅在单独的姿态跟踪不足时添加此奖励。
- **部署过渡**：如果策略主政策的`STAND_POSE`状态不为中立，则在触发/返回时进行轻微调整（如在蹲下时所述）。
