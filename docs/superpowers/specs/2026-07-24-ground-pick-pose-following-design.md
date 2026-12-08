# Ground-pick 通过插值相位进行重置

**Date** : 2026-07-24
**Branche** : `new_pre_alpha_ground_pick`
**目标文件** `src/mjlab_microduck/tasks/microduck_ground_pick_env_cfg.py` （原地重写）
**Task id** : `Mjlab-GroundPick-Flat-MicroDuck` (不变)

## 1. 目标

替换当前 ground_pick 的任务目标（奖励嘴部下降至地面，然后分别奖励站立）为一个 **姿态跟踪直接目标**：定义两个姿态目标——STAND 和 DOWN，并奖励 **姿态插值**（STAND→DOWN→STAND）的跟踪。

动机（重申 roller_crouch 的方法，已被验证）：姿态插值的目标是 **构造上对称的** — “站起来”（目标 → STAND）与“蹲下”（目标 → DOWN）被同等奖励，这解决了懒惰最优解问题，即策略会下降但无法站稳。信号 **在每个阶段都是密集的**（目标在持续移动），而与权重 `sin` 相关的固定目标信号在状态转换时没有提供任何信号。

动作仍然通过 **A 按钮** 触发，通过 runtime 的 slot `--ground-pick` 实现（一次触发，自动返回主策略）。保持观察 61D 统一不变 → 支持策略在 slot 中互换。

## 2. 目标姿态

按 **关节名称** 解决关节（不包括嘴部）——稳健，与 roller 的方法一致。14 个关节。

- **STAND_POSE** = HOME (`default_joint_pos` 模型）。源混合；不要重新定义为固定值——使用模型的默认值作为源（blend=0）。在部署时，主策略从 HOME 开始，然后返回到自己的姿势。

`asset.find_joints([name])`

- **DOWN_POSE** = 初始值来自 `scene_walk.xml` 中的 **keyframe FOLD** (深前折，低头 → 嘴巴朝下)。文件头部按名称指定，**注释为可由放置在地上的真实机器人读取 `read_pose.py` 替换**。初始值为：

  ```python
  DOWN_POSE = {
      "left_hip_yaw": 0.0, "left_hip_roll": 0.0, "left_hip_pitch": 1.57,
      "left_knee": 1.57, "left_ankle": 0.0,
      "neck_pitch": 1.0, "head_pitch": 1.0, "head_yaw": 0.0, "head_roll": 0.0,
      "right_hip_yaw": 0.0, "right_hip_roll": 0.0, "right_hip_pitch": -1.57,
      "right_knee": -1.57, "right_ankle": 0.0,
  }
  ```

## 3. 阶段轮廓 (4 段)

Commande `GroundPickPhaseCommand` : `[cos(2πφ), sin(2πφ), 0]`, période **4.0 s**
(默认的 runtime slot → 不需要更改部署时的周期)。

```
DESCENT_END=0.15  HOLD_END=0.50  RISE_END=0.65   (période 4 s)
[0, 0.15)     descente  STAND->DOWN   ~0.6 s   blend 0->1
[0.15, 0.50)  bas       DOWN          ~1.4 s   blend 1
[0.50, 0.65)  remontée  DOWN->STAND   ~0.6 s   blend 1->0
[0.65, 1.0)   haut      STAND (repos) ~1.4 s   blend 0
```

`blend ∈ [0,1]` : 0 = STAND (HOME), 1 = DOWN. 目标 = `stand + blend·(down - stand)`。
可调参数（文件头部）。

**`randomize_phase=False`** : 每个episode都从φ=0（即启动按钮A被触发时的状态）开始，就像轮滑装备展开时那样。由于episode在不同时间点重置，环境自然在不同阶段变得不相关（不需要随机化）。需要在`GroundPickPhaseCommandCfg`中添加一个标志`randomize_phase`（默认值为`True`，其他sit/stand任务保持不变）。
honoré dans `reset()`.

## 4. 新的 MDP 功能（轮滑范围、适应性、按名称）

在 `src/mjlab_microduck/tasks/mdp.py`. 存在的 `phase_pose_match` 的不同名称（这是固定权重目标的变体）以避免混淆。

- **`phase_pose_blend(phase, descent_end, hold_end, rise_end) -> Tensor`** — 纯粹的，
  合并 4 段 0..1（隔离测试可用）。
- **`_phase_pose_error(env, asset_cfg, command_name, target_pose, descent_end, hold_end, rise_end, source_pose=None) -> (cur, target)`** — 通过名称解决关节；`source_pose` = HOME (`default_joint_pos`) 如果 `None`；计算 `phase = atan2(sin,cos)/2π % 1`，`blend`，然后 `target = source + blend·(target_pose - source)`。
- **`phase_pose_track(env, command_name, target_pose, source_pose=None, std=0.3, descent_end, hold_end, rise_end, asset_cfg) -> Tensor`** — 高斯 `exp(-((cur-target)/std)²).mean(-1)`。
- **`phase_pose_track_l1(env, ...même args sans std...) -> Tensor`** — 弹性 `-(cur-target).abs().mean(-1)`（当高斯饱和时梯度常数）。

`target_pose` = `DOWN_POSE` (字典按名称)。`source_pose=None` → HOME。

## 5. 奖励

重写与当前版本的区别——我们替换掉了姿态回弹机制，保持了稳定/调节/sim2real。

| 奖励 | 权重 | 状态 | 角色 |
|---|---|---|---|
| `phase_pose_track` (std 0.3) | **6.0** | **NOUVEAU** | 插值跟踪 STAND↔DOWN |
| `phase_pose_track_l1` | **2.0** | **NOUVEAU** | 从零开始训练 L1 |
| `mouth_ground_proximity` (std 0.10) | **1.0** | 重新调整 (是 2.0) | filet: 确保在 DOWN 动作不完美时嘴巴触地；腿内扣（+sin） |
| `upright` | 0.2 | 保持住 | tronc ~vertical (faible, le robot penche) |
| `feet_grounded` | 3.0 | 保持住 | 双脚在整个动作过程中保持触地2 |
| `self_collisions` | -1.0 | 保持住 | |
| `head_impact_penalty` (阈值 2 N) | -0.5 | 保持住 | pas de slam tête (DOWN amène la tête bas) |
| `action_rate_l2` | -0.8→-2.0 (curric) | 保持住 | 平滑 |
| `neck_action_rate_l2` | -1.0 | 保持住 | |
| `joint_torques_l2` | -5e-3 | 保持住 | |
| `body_ang_vel` | -0.05 | 保持住 | |
| `angular_momentum` | -0.02 | 保持住 | |
| `soft_landing` | -1e-5 | 保持住 | |

**移除** `mouth_perpendicular_to_ground`、`ground_pick_return_pose_legs` 和 `ground_pick_return_pose_neck`，由姿态跟踪接替。

其余部分不变：DR 模块（CoM/头CoM/质量惯性/刚体/IMU对齐/编码器偏置/推力），观测61D加上零头/身体，末端装置（`nan_state`），课程调度（`action_rate_weight`，`com_range`，`head_com_range`），RlCfg（`experiment_name="ground_pick"`）。

## 6. 平等性部署（sim2real）

```bash
microduck_runtime ... \
  --ground-pick ground_pick.onnx \
  --ground-pick-period 4.0 \       # = période env (défaut, rien à changer)
  --ground-pick-kp-ratio 1.0 \     # entraîné kp 200 → forcer 1.0 (défaut 0.6 baisse à 120)
  --ground-pick-action-scale 1.0   # = action.scale env
```

## 7. 测试

`tests/` (启动 `uv run --with pytest pytest tests/ -q` )：

- **纯函数**：在关键点处 `phase_pose_blend` （φ=0→0, φ=0.075→0.5, φ=0.3→1, φ=0.575→0.5, φ=0.8→0，每段单调递增）；
  `phase_pose_track`/`_l1`：最大值（cur==target）和符号。
- **环境构建**：`make_microduck_ground_pick_env_cfg()` 构建完成；
  命令 = `GroundPickPhaseCommand` 使用 `randomize_phase=False`，`period=4.0`；
  奖励 `phase_pose_track`/`phase_pose_track_l1` 存在；
  `mouth_perpendicular_to_ground`/`ground_pick_return_pose_*` 缺失；
  `mouth_ground_proximity` 存在，权重为 1.0。

## 8. 训练 / 游戏 / 导出

```bash
uv run train Mjlab-GroundPick-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max_iterations 20000
uv run scripts/play_latest.py     # md-play
uv run scripts/export_latest.py   # normaliseur baké dans l'ONNX
```
Surveiller `Episode_Reward/phase_pose_track` (doit monter).

## 9. 范围外事项与备注

- **重复定义 `pose_target_match`**（mdp.py 第 1577 和 1914 行）。这是当前未处理的潜在问题。
- **Ajustement DOWN_POSE** : 如果嘴巴没有足够接触地面，调整 FOLD 字典（理想情况下，参考 `read_pose.py` 中放置在地面的真机器人）而不是增加 `mouth_ground_proximity`。
- **Transition au déploiement** : STAND=HOME = 主策略的中立位置 → 不需要在切换到部署时有突然变化（与轮滑中注意到的 STAND≠HOME 不同）。
