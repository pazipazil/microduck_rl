# 斜坡模式 — `roller_slope` (自然平衡下滑)

Date : 2026-07-22
状态：设计验证，准备实施计划。

## 目标

训练一个专门的策略，其中 **microduck（轮滑）从平坦地面开始，获得一个小的向前推力，滚动到一个下坡的斜坡，然后保持平衡滑到底部**。在整个下滑过程中没有手动控制：策略的目标是 **避免摔倒**。

策略需要处理逐渐增加的斜坡（~2° → ~20°）通过难度课程。

## 规划决策（头脑风暴）

| 话题 | 决策 |
|---|---|
| 行为 | 被动平衡下滑（重力推动前进，没有强制的踩踏） |
| 控制 | 没有——纯粹的平衡，强制的`twist`命令设置为零 |
| 方法 | **A** — 专门任务，独立（如`roller_crouch`） |
| 地形形状 | **简单斜坡**：平坦起始 + 下坡斜坡（没有金字塔） |
| 任务场景 | 从平坦地面开始 → 前向推力速度 → 在斜坡上滑行 |
| 斜度 | 课程 **0/2° → 20°** |
| 部署 | 标记`--slope <onnx>` + 按键**`Y`**在`infer_policy.py`（Y自由） |

## 架构

### 1. 新任务

文件：`src/mjlab_microduck/tasks/microduck_roller_slope_env_cfg.py`，从
`microduck_velocity_rollers_env_cfg.py`克隆。

- 甚至机器人轮滑`MICRODUCK_WALK_ROLLERS_ROBOT_CFG`，甚至物理，甚至域随机化/噪声/延迟。
- **相同的观测61D**（扭转+头部/身体在零填充）→策略通过运行时路径`--new-cmd-obs`加载，并且与其他轮滑策略互换使用。
- 通过`src/mjlab_microduck/tasks/__init__.py`记录，使用`register_mjlab_task`配置PPO`MicroduckRollerSlopeRlCfg`（`experiment_name`/`run_name` = `roller_slope`)。

### 2. 平坦+坡道地形（自定义）

由mjlab提供的倾斜地形是金字塔形的；因此，我们编写了一个专门的`SubTerrainCfg`（例如`FlatRampTerrainCfg`)，其方法`function(difficulty, spec, rng)`构建：

- 一个 **起始平地**（长度约 1-2 米），机器人在此处生成；
- 一个 **下坡斜面** 接着出现，其角度由 `difficulty` 在 `[~2°, ~20°]` 上 **插值**。

地形通过 `TerrainEntityCfg(terrain_type="generator", ...)` 建立，并使用 `TerrainGeneratorCfg` 生成多个难度级别的环境（因此有多个斜面角度）。每个环境的原点应落在平地上，斜面应该朝向它。

> 需要处理的实现风险：起始生成位置在平地上的定位（不在瓷砖中心），以及斜面方向设置，使得“前方”即“向下”。

### 3. Commande = 无

将 `twist` 槽位置零（`rel_standing_envs = 1.0`，速度范围为 0，`rel_heading_envs = 0.0`）。头部和躯干指令继续填零，策略不接收移动指令。

### 4. 重置与加速度速度

- `reset_base` : 起始时在平地上，名义高度 `z` 轮滑 (~`0.1335–0.1435`，如轮滑鞋)。
- **速度输入**通过`velocity_range`的`reset_root_state_uniform`（状态专用 + 范围）注入，**而不是**通过`push_by_setting_velocity`（它会与当前状态相加，可能导致自由关节发散至NaN — 已经在`roller_crouch`中学到的教训）：
  `x ≈ (0.2, 0.5) m/s`向前。
- 保存轻量级的随机推力在整个episode期间（鲁棒性），就像roller env中的那样。

### 5. 奖励

核心在于“保持直立 + 自然姿态”，以对抗懒惰的反最优（避免为了最大化稳定性而摔到地上）：

- `upright` (tronc vertical) — **主要**
- `alive` (生存奖励步数)
- **立姿名义**：奖励朝向 HOME 置位（机械姿态插补恢复自 `roller_crouch`，但目标固定为立姿），以保持正常的轮滑姿势而不是防御性的蹲姿。
- `feet_flat` (地面平放轮滑)
- `body_ang_vel`, `angular_momentum` (无摇摆 / 无打滑)
- `action_rate_l2`, `neck_action_rate_l2`, `joint_torques_l2`, `self_collisions` (柔顺性 + sim2real)

> 没有速度/刹车奖励：下滑是被动的。我们只奖励“在下滑时保持直立”。

### 6. 结束语

- **Chute** : `bad_orientation` (tronc trop incliné).
- Bas atteint : `out_of_terrain_bounds` (机器人到达了坡底 → 重置)。
- `nan_state`, 超时。

### 7. 难度课程（raideur）

进度 **柔和 → 硬朗** ：开始时在几乎平坦的坡道上，随着成功的增加逐渐增加坡道的角度至 20°。

> 实施风险：标准课程调度`terrain_levels_vel` 推动
> 根据行驶距离与命令速度之间的关系。这里的目标。
> 为零，因此**需要自定义晋级条件**。满足以下条件时提高难度：
> 机器人能安全到达终点线而不摔倒，如果过早摔倒则退回到起点。

### 8. 部署 — 按钮 `Y`

在 `scripts/infer_policy.py`：

- 新的标志 `--slope <onnx>` 加载策略坡度作为附加会话（与 `--walking` / `--standing` / `--ground-pick` 的模式相同）；
- `GLFW_KEY_Y = 89`（目前 **空闲** — 头部位于 `H`）切换当前活动会话到/从策略坡度；
- 添加了键盘快捷键帮助行。

现有控制并未被破坏（与控制头部控制的按键共享标志 `H` 的部分例外）。

## 不在范围内的内容（YAGNI）

- 不支持左/右转向或下坡制动。
- 不支持上坡或穿越。
- 不支持金字塔或多方向地形。
- 不从现有的轮滑权重进行微调（从头开始训练）。

## 交付物

1. `microduck_roller_slope_env_cfg.py` (env + `FlatRampTerrainCfg` + PPO 配置)。
2. 将任务记录在 `tasks/__init__.py`。
3. 需要的自定义奖励/课程调度在 `tasks/mdp.py`（站立姿势、等级提升）。
4. 将分支 `--slope` + 按钮 `Y` 添加到 `scripts/infer_policy.py`。
5. 对纯函数进行单元测试（难度级别角度坡度、可能的提升标准）。
