# Spec — 环境 « Spin » (快速原地轮滑)

Date : 2026-08-04. 部门 : `new_pre_alpha_rollers`.

> 修正（在第一次训练运行之后）：第一次校准的第一次训练运行（500 it。）
> 展示了机器人在大多数情况下会系统性地朝1,16 s方向跌倒，远早于
> braking. 回应的是，目标被减半了——`SPIN_RATE_MAX`
> 6.0 → **3.0 rad/s**, soit **1转/周期而不是2** — 和
> `spin_stay_in_place` 加强到 **−3.0**，**不包含速度课程**。
> 查看“初始验证结果”以获取证据和详细信息。
> 现行的配置。

## 但

一个新RL任务学习微鸭子在轮滑上如何做一项任务：完成~2圈反时针原地旋转，速度为~6 rad/s (360°/s) (初始目标；降至~3 rad/s，见修正)，然后停在直立状态。一个周期性任务，由一个**单次按钮槽**中的执行器控制，类似于现有的任务`roller_crouch`。

## 已确定的设计

| 问题 | 设计决定 |
|---|---|
| 支持 | 在轮滑鞋（`MICRODUCK_WALK_ROLLERS_ROBOT_CFG`，4 无动力轮）上 |
| 飞行员 | 单次按钮槽位，命令 = 阶段 `[cos(2πφ), sin(2πφ), 0]` |
| 目标 | 约 6 rad/s，2 转，然后减速至停止（初始目标；减至 3 rad/s，见修订内容） |
| 输入状态 | 在停止0（m/s）或慢滚模式0.3（m/s）时 |
| 感知 | 仅左脚（正 Lace，逆时针） |
| 方法 | 跟踪目标偏航角速度 ω_z，配合逐步减弱的反对称起转引导 |

运行时约束：该槽只发送`[cos, sin, 0]` —没有旋转方向的空闲通道。因此，策略总是朝左旋转。稍后，可以通过另一个槽（按钮B，`--fold-policy`）使用镜像策略。

## 目标物理力学

在4个被动轮上，「纯粹」的原地旋转是通过**差动滚动**实现的：左轮朝后滚动，右轮朝前滚动（轮子在滚动，而不是滑行）。这是个**反称斯威兹勒**：双腿的动作是相反的，而不是经典的斯威兹勒的镜像。

检查旋转反时针的迹象（参照：x向前，y向左，z向上；ω_z > 0)：位于左侧（+y）的点具有向后速度 `ω ẑ × y ŷ = −ω y x̂`，因此 **向后**。四个4轮向前旋转（通过 `test_wheel_direction.py` 确认），因此对于反时针旋转：`ω_roues_gauche < 0`，`ω_roues_droite > 0`，即 **`ω_D − ω_G > 0`**。

## 采用的方案（C）及原因

有三种方法被考虑了：

- A — 纯粹的“结果”目标：奖励滑行速度，让PPO找到动作。该仓库中已记录的风险：懒惰的最优解/滑步而不是流畅的轮滑。
- B — 目标“直接”通过姿势：两个插值于阶段的剪刀姿势，如`roller_crouch`。动作要快 *如果* 姿势正确；然而对于蹲姿，它们是基于真实机器人的读取，而这里的手势是未知的。需要手动编排：费时且风险高（没有有用耦合的姿势不会产生任何效果）。
- C — A + an asymmetric decaying lead-in. 结构与 A 相同，但有两个弱的 *shaping* 项，它们注入了唯一确定的物理知识（轮滑的差异滚动），并且这些项的权重会随着课程调度逐渐减小，以便让策略能够完善自己的动作。泵送频率保持自由。

## 架构

**配置文件** `src/mjlab_microduck/tasks/microduck_spin_env_cfg.py`
- factory `make_microduck_spin_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg`
- config PPO `MicroduckSpinRlCfg`
- 任务 id `Mjlab-Spin-Flat-MicroDuck`，已记录在 `tasks/__init__.py`。

克隆 `microduck_roller_crouch_env_cfg.py` 的结构：机器人轮滑，观测 61D
统一，完全的域随机化，`action.scale = 1.0`，平坦地形。

**`ENABLE_SYMMETRY = False`** — 必须：对称左/右的增加会将左转变为右转并破坏学习。

**命令**：`GroundPickPhaseCommandCfg(period=4.0, randomize_phase=False)`。
`period=4.0` 是 `--ground-pick-period` 的缺陷 → 无需在运行时传递。
`randomize_phase=False` → 每个回合从 φ=0（站立）开始，如同部署时一样。

## 阶段

阶段 **目标转速** ω\*(φ) 在 4 段的梯形图上进行控制（周期 4 秒，`SPIN_RATE_MAX = 6.0` rad/s — 初始目标；降至 3 rad/s，见修订；段落和周期未变）。

```
ACCEL_END = 0.125   [0,     0.125)  0.5 s  ω* : 0 → 6 rad/s   (lancement, rampe linéaire)
HOLD_END  = 0.525   [0.125, 0.525)  1.6 s  ω* = 6 rad/s        (régime)
BRAKE_END = 0.650   [0.525, 0.650)  0.5 s  ω* : 6 → 0          (freinage, rampe linéaire)
            1.0     [0.650, 1.0)    1.4 s  ω* = 0              (repos debout)
```

*上面的 ω\* = 6 rad/s 对应初始目标 `SPIN_RATE_MAX` = 6.0。当前目标见修订。*

积分在一个周期内：`0.5·3 + 1.6·6 + 0.5·3 = 12.6 rad ≈ 2.0 tours`. ✅
*(至 `SPIN_RATE_MAX = 6.0`，初始目标值。)*
形式一般化：积分值为 `2.1 × SPIN_RATE_MAX`，无论 `rate_max` 为何值（0.25 + 1.6 + 0.25 = 2.1）。使用当前目标值（3.0 rad/s）：`2.1 × 3.0 = 6.3 rad ≈ 1 tour` 每周期——详见修订。

一个回合长 20 s，包含 **5 个周期**。机器人反复完成启动、匀速、制动和静止，每个回合能提供更多数据，静止段也使动作有完整的收尾。**训练后补记。** 按时长计算仍为 20 s / 4 s，但标定训练中最长只站稳约 1.16 秒，只覆盖第一个周期的一部分。详见初步验证结果。

纯函数 `spin_rate_by_phase(phase, rate_max, accel_end, hold_end, brake_end)` 在 `mdp.py`，靠近 `crouch_pose_blend`。可以在不使用模拟器的情况下进行测试。

**塑形奖励的门控。** `gate(φ) = spin_rate_by_phase(φ) / rate_max ∈ [0, 1]`。静止段取 0，启动奖励此时不再驱动剪刀步，使机器人回到中立站姿，便于切回轮滑策略。

## 奖励

### mjlab中已检查的陷阱（需显式处理）

- `body_ang_vel` (`body_angular_velocity_penalty`) 只惩罚 **x/y**
  （`ang_vel_xy`，注释为「不惩罚 z 轴角速度」）。**保留**（权重 −0.05），用于抑制滚转和俯仰摆动。
- `angular_momentum`（`angular_momentum_penalty`）惩罚角动量的 **3D 范数**，会直接抑制旋转，因此**移除**。

### 新奖励 (要在 `mdp.py` 写入)

| 奖励 | 权重 | 定义 |
|---|---|---|
| `spin_rate_track` | 6.0 | `exp(−((ω_z − ω*(φ))/std)²)`, `std = 1.5` rad/s. ω_z = 椎体在身体坐标系中的摆动（IMU 观察到）。主要目标。 |
| `spin_rate_l1` | 0.5 | `−|ω_z − ω*(φ)|`：当高斯分布远离目标时，使用常数梯度进行梯度提升，当高斯分布饱和时（与 `crouch_glide_pose_l1` 中的技巧相同）。 |
| `spin_stay_in_place` | −3.0（最初为 −1.0，见修订） | `‖v_xy‖²` 椎体 → “原地”，并终止初始动力。没有参考状态，因此对每集 5 个循环的鲁棒性增强 |
| `spin_wheel_differential` | 1.0 | `gate(φ) · tanh(clamp(ω_D − ω_G, min=0) / omega_scale)`、`ω_G = (LF+LR)/2`、`ω_D = (RF+RR)/2`：奖励与相反方向一致的轮子滚动 → 旋转 **滚动**，而不是滑行。解决了轮子命名问题 (`passive_LF_?wheel`，…)。当前有效值为 `omega_scale = 17.0` rad/s（见下面的校准段落） |
| `leg_antisymmetry` | 1.0 → 0.25 | `gate(φ) · (−mean|q_G − q_D|)` 在 `hip_pitch` 和 `knee` 上。 ⚠️ 反映惯例：对称姿态给出 `q_G + q_D ≈ 0`，因此“剪刀”是 `q_G ≈ q_D`。按课程下降 |
| `spin_grounded` | 0.5 | `gate(φ) · 1[n_contact ≥ 2]`：两个刀片接触地面，防止“我跳起来并在空中旋转”。 `grounded_reward` 的葫芦步无法直接重用（它通过 `cmd_x` 来加权，这里为 `cos(2πφ)`) |

**标定 `omega_scale`（tanh 的饱和尺度）。** 达到目标转速时，每只轮滑鞋的线速度为 `v = ω_z · demi_voie`，其中 demi_voie 为半轮距。每个轮子的转速为 `v / r`，`r = 0.0175` m，因此差速为 `2 · ω_z · demi_voie / r`。在轮滑模型中，腿根位于 `y = ±0.0175` m，但由于踝部偏移，轮滑鞋间距更大。首次运行时，**应在仿真中测量 `left_foot` 和 `right_foot` site 的实际半轮距**。若半轮距估为约 0.03 m，`ω_z = 6` rad/s，则预计差速约 20 rad/s，由此得到
初始缺陷 `omega_scale = 20.0`. **测量任务 (Task 3)：真实半径 = 0.0499 米，预期差动速度 = 34.2 弧度/秒，即比预期高出 71%，超过设定的 30% 限值——超出设定限值。** 因此，**`SPIN_WHEEL_OMEGA_SCALE`** 已经被修正为 **34.0**（在目标速度为 6 弧度/秒时有效；最近已重新校准为 **17.0**，参见下方的“更新”一节）。详见下述“初始验证结果”部分以获取详细测量半径的详情。

**Mise à jour (fix wave post-review)** : `SPIN_RATE_MAX` 已从 6.0 转换为
**3.0 rad/s**（这是基于人工决策，没有课程调度——请参见下文）。对 `omega_scale` 的直接机械影响是 `2 · 3.0 · 0.0499 / 0.0175` = **17.1 rad/s**。允许 `omega_scale = 34.0` 上限将使该术语达到 `tanh(17.1/34) = 0.47` 的自身最大值，这将削弱我们试图增强的形状化效果。因此，`SPIN_WHEEL_OMEGA_SCALE` 被修正为 **17.0**，同时保持相同的半波测量值（0.0499 m）作为参考。

### Rewards 重新采用自 `roller_crouch`（稳定/仿真到真机迁移）

| 奖励 | 权重 |
|---|---|
| `upright` (tronc vertical) | 2.0 |
| `feet_flat` (lames à plat) | -2.0 |
| `self_collisions` | -1.0 |
| `body_ang_vel` (xy seulement) | -0.05 |
| `action_rate_l2` | -1.0 (课程调度 -0.5 → -1.0) |
| `neck_action_rate_l2` | -0.5 |
| `joint_torques_l2` | -1e-3 |
| `neck_joint_pos_l2` **除 `head_yaw`** | -0.2 |

头部：颈部的侧倾/旋转保持在中立位置（sim2real），但`head_yaw`**排除**于项之外，因此不受陀螺仪控制。 实现：`neck_joint_pos_l2`通过正则表达式`.*(neck|head).*`硬编码其关节；因此，要么向这个函数添加一个正则表达式参数，要么编写一个变体`neck_joint_pos_l2_no_yaw`。 选择：**向`neck_joint_pos_l2`添加一个参数`pattern`**（默认值不变），以避免重复。

## 重置 / 入口状态

```python
cfg.events["reset_base"].params["pose_range"]["z"] = (0.1335, 0.1435)
cfg.events["reset_base"].params["velocity_range"] = {"x": (0.0, 0.3)}
```

Injection via `reset_root_state_uniform`. **绝对不要**在 `push_by_setting_velocity` 使用 `mode="reset"` ：这正是导致 crouch (`root_vel +=`) 上出现 NaN 的原因——在潜在发散的根速度下，自由关节的基座会爆炸。

## 域随机化

与 `roller_crouch` 完全相同，不偏离（验证过的 repo 中的 sim2real 配方）：COM 体格 + 头部，质量/惯性，关节摩擦 BAM，骨架，轮子摩擦，每 0.2 m/s 推力，IMU 每 3–6 s 恶化 6°，编码器偏差 ±0.015 rad。

## 观察结果

Layout **61** 与 roller / ground_pick / crouch 相同 — 用于 ONNX 加载到槽位：`[gyro(3), projected_gravity(3), joint_pos(14), joint_vel(14), last_action(14), command(13)]`，带有 `command = [twist(3), head_pose(4), body_pose(6)]` 头/身体零填充。

因此：从 actor（保留在 critic 的侧边）中移除 `base_lin_vel`，从 critic 的侧边移除 `height_scan` 和 `foot_height`，`wheel_vel` 侧边，移除 passive terms `joint_pos`/`joint_vel`，延迟和噪音与蹲下时相同。

陀螺仪在观察 → 策略 **观察** 自己的 ω_z ：任务是可观察的。

## 终止条件

`time_out`, `fell_over`, `out_of_terrain_bounds` (继承) + `nan_state` (`microduck_mdp.robot_state_is_nan`), 如蹲姿。

## 课程调度

| 术语 | 步骤 |
|---|---|
| `action_rate_weight` | −0.5 (0) → −0.8 (250 it.) → −1.0 (500 it.) |
| `leg_antisym_weight` | 1.0 (0) → 0.5 (1500 it.) → 0.25 (3000 it.) |
| `com_range` | 0.003 → 0.005 (500 it.) → 0.01 (1000 it.) |
| `head_com_range` | 0.003 → 0.005 (500 it.) → 0.01 (1000 it.) |

(迭代 × 24 步/环境，如其他环境)

没有针对目标速度的课程调度：6 rad/s 一开始就设定（初始目标；降至3 rad/s，依然没有课程调度，详见修正案）。参见“Plan B”。

## PPO

`MicroduckSpinRlCfg` = 機器人 `MicroduckRollerCrouchRlCfg` 的副本：actor/critic (512, 256, 128)，观测归一化，适应性学习率 PPO (1e-3，`desired_kl=0.01`)
`num_steps_per_env=24`, `symmetry_cfg=None`, `experiment_name="spin"`, `run_name="spin"`, `max_iterations=8000`.

## 测试

`tests/test_spin.py` — 纯函数，无模拟器：
- `spin_rate_by_phase` : 值域在 4 段落 (0, rate_max, rate_max, 0, 0)
- 上升坡道上的单调递增，下降坡道上的单调递减
- 当 `rate_max = 6.0` 时，**单周期积分约为 4π**，用于验证梯形曲线的**形状**（每周期 `2.1 × rate_max` rad）。修订后当前目标值由下一条验证。包络的精确值为 12.6 rad，4π = 12.566，容差为 1 %。
- **实际下发的目标**（`mdp.SPIN_RATE_MAX`）无论 `rate_max` 为何，每周期积分均为 `2.1 × SPIN_RATE_MAX` rad。此测试由 7d916aa 加入，目标改变却未同步考虑转圈数时会失败。当前目标（3.0 rad/s）对应 6.3 rad，约 1 圈。
- 整个休息段，`gate(φ) = 0` 全部，`∈ [0,1]` 全部。

`tests/test_spin_cfg.py` — 生成 env ：
- commande = `GroundPickPhaseCommand`, `period == 4.0`, `randomize_phase is False`
- `"angular_momentum" not in cfg.rewards`（检查奖励章节提到的陷阱）
- `symmetry_cfg is None`
- actor observation dimension == 61
- 在按组的 (actor + critic) 精确顺序中保持项一致——`roller_crouch`，自 7d916aa 开始，ONNX 导出时加载到运行时槽位的严格条件

启动：`uv run --with pytest pytest tests/ -q`

## 训练 / 部署

```bash
uv run train Mjlab-Spin-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max_iterations 8000
# surveiller Episode_Reward/spin_rate_track (doit monter)
uv run scripts/play_latest.py     # alias md-play
uv run scripts/export_latest.py   # ONNX, normaliseur d'obs baké
```

```bash
microduck_runtime --variant pre-alpha --new-cmd-obs --roller \
  --model output.onnx --new-dxl-imu --kp 200 --action-scale 0.8 \
  --ground-pick spin.onnx \
  --ground-pick-period 4.0 \      # = SPIN_PERIOD
  --ground-pick-kp-ratio 1.0 \    # défaut 0.6 -> forcer 1.0 (entraîné kp 200)
  --ground-pick-action-scale 0.8  # matcher action_scale runtime
```

按钮 **A** → 转动，然后自动返回到轮滑策略。

## 成功标准

在 play：~2 逆时针旋转 ~2.6 秒，身体前倾 < ~10 厘米，机器人整个身体直立，前一个周期的休息阶段后保持中立站姿稳定。*(针对初始目标的评价标准为 ~6 转/秒 / ~2 转；达到 ~3 转/秒，见修订，这将是 ~1 转的持续时间——未修订的评价标准，机器人尚未达到。)*

## 如果训练受限，计划B。

Dans l'ordre :
1. **速度课程**：`SPIN_RATE_MAX` 3 → 6 rad/s（需要将`rate_max`通过奖励参数使`CurriculumTermCfg`可控）。**部分遵循**：在校准训练结束后，目标已成功降低至3 rad/s（参见修订内容），但**未遵循速度课程**——目前3 rad/s是一个固定目标，而非逐步提升至6的起点。人类选择先观察机器人在该速度下能完成什么，然后再考虑逐步提升。
2. 骑上`spin_wheel_differential`并延缓`leg_antisymmetry`的衰减。
3. 扩大`std`的`spin_rate_track`(1.5 → 2.5)以获得更远的有利梯度。
4. 最后，切换到策略B（在姿态编辑器中手动绘制复合姿势），开始动作，然后释放。

## 超出范围

- 向右转（切换到另一个槽位的策略镜像）——稍后。
- Foot版本（不使用轮滑）。
- 连续速度控制所需的运行时命令通道。

## 初始验证的结果

### 半条路精确测量和`omega_scale`

在轮滑模型的 `left_foot` 和 `right_foot` site 上测得半轮距为 **0.0499 m**，设计原估值为 0.03 m。以 6 rad/s 匀速旋转时，预计轮速差为 `2 · 6.0 · 0.0499 / 0.0175` = **34.2 rad/s**，比默认 20.0 高 71 %，超过计划中的 30 % 阈值。因此 `SPIN_WHEEL_OMEGA_SCALE` 从 20.0 调到 **34.0**。测试仍显式传入 `omega_scale=20.0`，以免受
constante.

### 冒烟测试 (步骤 2 : 5 次迭代，64 个环境，保留 NaN)

Terminé sans exception。`Episode_Termination/nan_state` 保持在 0.0000 上下，而 `/tmp/mjlab/nan_dumps/` 从未被创建。六个奖励 spin 在记录的键 `Episode_Reward/` 中正确出现：`spin_rate_track`、`spin_rate_l1`、`spin_stay_in_place`、`spin_wheel_differential`、`spin_grounded`、`leg_antisymmetry`。

观察对称性（步骤 1）：环境 spin 的 actor 观察项列表与 `roller_crouch` 完全**相同**——8 个术语，相同的顺序：`base_ang_vel, projected_gravity, joint_pos, joint_vel, actions, command, head_command, body_command`。这是 ONNX 导出能够加载到运行时插槽的条件。

注意要点：使用示例计划命令带`--enable-nan-guard`标志被该仓库CLI拒绝——你需要使用`--enable-nan-guard True`。

### 标定训练（步骤 3，500 次迭代）

4096 envs, 500 itérations, ~2,32 s/itération, 出口代码 0，Wandb 日志记录器 (因此 `scripts/play_latest.py` / `md-play` 重置 run)。

**实际验证结果** : `Mean episode length` = **57.83 步** 在 1000 步 (20 秒 @ 50 Hz)，即 **~1,16 秒**。`Episode_Termination/fell_over` ≈ **70**，`time_out = 0.0000`，`nan_state = 0`。机器人 **每次都会摔倒**，在 φ ≈ 0,29 — 在切换模式的中间阶段。它从未达到减速（φ ≥ 0,525) 或停止（φ ≥ 0,650) ： **71% 的周期从未被训练过**。

训练期间回合长度从 23,98 增到 57,83 步，因此 `Episode_Reward/spin_rate_track` 的上升（0,0291 → 0,3168）主要反映**维持站立的时间变长**。仅按计划要求看曲线上升，无法判断该项的跟踪效果。完全静止时也能获得 `6.0 × 0.405 = 2.43`，因为静止段只需站着不动就能获得全额奖励。无论跟踪质量如何，站立更久的策略都更容易拿到这部分奖励。

### Derived diagnostic — estimations,而非直接测量

这些值来自日志最后一块奖励项之间的报告，这消除了记录器应用的未知归一化因子。作为估计值，可以从相同的方法中重复获得：

**已掌握的部分。** 在保持站立的约 1,2 s 内，机器人能较好地跟踪目标。由 `spin_rate_l1 / spin_rate_track`（−0,0097 / 0,3168，权重分别为 0,5 和 6,0，`std = 1.5`）解 `e = 0.3674 · exp(−(e/1.5)²)`，得到偏航角速度的平均绝对跟踪误差约为 **0,35 rad/s**。使用 `spin_rate_l1 / spin_rate_track` 的比值和按奖励管理器归一化方式反推这两种方法，所得结果相符。机器人能启动旋转，但无法持续站稳。

什么是不成立的：塑造块（`spin_wheel_differential` 1,0，`spin_grounded` 0,5，`spin_stay_in_place` −1,0) 总权重约为 1,0，而目标主要目标为6,0，大约占策略在轮滑中放弃的13%。而`spin_wheel_differential` 是不变的，与瞬时旋转中心无关：一个以6 rad/s 转速旋转的中心和一个以6 rad/s 转速在左脚上旋转的摆动，两者都会产生相同的34,2 — 这个术语并没有编码中心旋转，只有`spin_stay_in_place` 才能做到。`spin_stay_in_place` ≈ −0,0069 说明
`‖v_xy‖ ≈ 0,35 m/s` : 机器人仍然在进行平移，与一个偏心的轮滑（轮滑作为中心）而不是围绕身体中心的旋转更加一致。

### 按照此诊断决定更改配置

目标减半，`SPIN_RATE_MAX` 从 6.0 调至 **3.0 rad/s**，`spin_stay_in_place` 从 −1.0 加重至 **−3.0**（见奖励表和上文调至 17.0 的 `SPIN_WHEEL_OMEGA_SCALE`）。**目标转速暂不使用课程调度**。先试验半速下的表现，再视需要逐步提速。

**减小启动期间漂移成本。** 加强 `spin_stay_in_place` 至 −3.0 已经揭示了一个在审核中发现的问题：这个术语是唯一一个不随相位变化的项，因此在起飞阶段全额计费机器人过渡移动——也就是机器人需要推着地面以获得角速度的时刻——正是这个时刻。
où l’élan d'entrée (jusqu'à 0.3 m/s) doit être **转换**成旋转。该成本现在被乘以 `SPIN_LAUNCH_DRIFT_SCALE = 0.2` 在 `[0, ACCEL_END)`，之后变为全额。它在静止时 **不** 被关闭，与起始阶段不同：这是机器人真正需要保持静止的时刻。

步骤4（观察动作）尚未完成，留待人类操作。

⚠️ 这四个测试（三个新的关于衰减的测试，一个修改过的） **未**被执行——机器在提交时被用于其他任务。在进行任何长运行之前，请先运行：`uv run --with pytest pytest tests/test_spin.py tests/test_spin_cfg.py -q`。
