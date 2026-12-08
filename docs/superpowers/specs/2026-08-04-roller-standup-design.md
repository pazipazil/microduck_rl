# 设计 — `roller_standup` : 在轮滑上站起

**目标**：一个专门针对微鸭子在摔倒后能够 **站起在轮滑上**，并且能够 **保持站立姿势** 的策略。

将 `standup`（鸭子行走者）的配方移植到轮滑模型中。现有环境不做任何修改。

---

## 已决定事项

| 设计项 | 采用方案 | 被排除的替代方案 |
|---|---|---|
| 格式 | 周期性专用策略 | Greffer le relevé sur l'env roller (recette `velstand`) → risque réel de casser la foulée acquise |
| 起始姿势 | 直立式腹部朝前背部朝前 | `assis` (n'existe que pour le hand-off depuis la policy `sit`, pas d'équivalent roller) ; côtés (couverture max mais convergence bien plus dure) ; sans `debout` (la policy se relèverait puis retomberait) |
| 自由滚动的轮子 | 逆轮滑滚动摩擦课程调度 | 过大的初始摩擦；强制执行滑冰技巧通过奖励机制（历史记录：奖励风格的直接奖励产生了有害的次优解——如滑蹲的懒惰优化器） |
| 目标姿态 | HOME 加实测高度 | 使用轮滑下蹲任务的 `STAND_POSE`（待评估，其与轮滑中立姿态不同，切回时可能产生突变）。从实机读取姿态（会阻塞开发） |
| 指令 | twist 指令接近 0 | 通过相位或按钮槽下发指令（见“部署”），或允许控制头部 |

---

## 架构

**新文件**：`src/mjlab_microduck/tasks/microduck_roller_standup_env_cfg.py`
- `make_microduck_roller_standup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg`
- `MicroduckRollerStandUpRlCfg` (`experiment_name="roller_standup"`)
- 任务 ID：`Mjlab-RollerStandUp-Flat-MicroDuck` (仅扁平化，无粗糙变体)

**Dérivation** : `cfg = make_microduck_velocity_rollers_env_cfg()`.

这是`roller_slope`（246行）模式，而不是`roller_crouch`（479行，从`make_velocity_env_cfg()`开始复制所有DR块）模式。因此，我们安全地继承了它。
de dérive :

- 机器人 `MICRODUCK_WALK_ROLLERS_ROBOT_CFG` (14个主动关节 + 4个被动轮，BAM m6，kp_fw 200)；
- 感知器 `feet_ground_contact` (子树模式 `ankle_{l,r}_v1`) 和 `self_collision`；
- 全部的 DR：CoM 根部 + 头部，质量/惯性（伪惯性），BAM 摩擦，骨架，编码器偏移，IMU 观测偏移摩擦，滚珠摩擦；
- **统一观察61D** `[gyro(3), projected_gravity(3), joint_pos(14), joint_vel(14),
  last_action(14), command(13)]` — 运行时互换的持久条件；
- 终止 `nan_state` (保持扩展：关节 + 自由关节 + 轮子)。

模型轮子 **实际上** 能够伸展：`robot_allcollisions_rollers.xml` 装有碰撞几何体在根部 (`np_f970`)，髋部，腿，头壳和下巴，除了 4 个轮胎。已验证。

---

## 测量常数

通过精确的刚体运动学（碰撞几何体顶点的最小顶点，关键帧 `STAND` 的位置，根部拉回接触）在 `scene_rollers.xml` 和 `scene.xml` 之间测量：

| 位置 | 脚模型 | 轮子模型 |
|---|---|---|
| 站立（`STAND` = HOME） | 0.1172 | **0.1407** |
| 平躺（休息） | 0.0752 | 0.0752 |
| 平躺（休息） | 0.0476 | 0.0475 |

控制一致性：`standup` 使用在负载下测量的 `STAND_Z = 0.115` 与 0.1172 的运动学 → ~2 毫米的下沉。我们应用同样的修正，并且结果正好落在已经用于轮滑的 `reset_base z = 0.1335–0.1435` 中。

```python
ROLLER_STAND_Z   = 0.138   # tronc debout sur roues, sous charge (+23 mm vs pieds)
ROLLER_PRONE_Z   = 0.075   # hauteur de repos à plat ventre
EPISODE_LENGTH_S = 6.0
```

轮滑的高度与两个模型相同（是躯干的外壳接触，而不是脚）。这并不意味着`prone_z`项在`standup`的课程调度中可以完全重用：参见“重置”下的注释——`prone_z_min`项偏离0.076，而不是0.05，因为一个区域同时适用于两个姿势（腹部、背部），而在重置时这些姿势的接触高度并不相同。

La grandeur mesurée est bien celle que lisent les récompenses : `height_target_gaussian` 和 `height_l1_penalty` 使用 `root_link_pos_w[:, 2]`，其值正好是 `xpos[trunk_base].z`（自由关节在 `trunk_base`) — 数字上验证了这一点。

## 关节索引


被动轮滑被 **插入** 到关节的顺序中。在 MuJoCo 中验证了真实顺序。
(`m.jnt_qposadr`, 模型轮滑，18关节之后的自由关节) ：

```
0-4   left_hip_yaw, left_hip_roll, left_hip_pitch, left_knee, left_ankle
5-6   passive_LF_wheel, passive_LR_wheel
7-10  neck_pitch, head_pitch, head_yaw, head_roll
11-15 right_hip_yaw, right_hip_roll, right_hip_pitch, right_knee, right_ankle
16-17 passive_RF_wheel, passive_RR_wheel
```

```python
_LEG_JOINTS   = [0, 1, 2, 3, 4, 11, 12, 13, 14, 15]   # standup : [0-4, 9-13]
_NECK_JOINTS  = [7, 8, 9, 10]                          # standup : [5-8]
_WHEEL_JOINTS = [5, 6, 16, 17]
```

只有`_LEG_JOINTS`真正被消耗（通过放置奖励）。`_NECK_JOINTS`和`_WHEEL_JOINTS`被声明用于文档和索引测试：肩膀通过名称被解决（`neck_joint_pos_l2`在每一步都调用`find_joints(r".*(neck|head).*")`，以确保轮滑引起的偏移具有鲁棒性）而轮滑通过正则表达式`^passive_.*`。

该文档明确指出了这一脆弱性。它被一个构建 env 并在这些索引处检查关节名称的测试锁定（参见“Tests”）。

---

## 奖励

### Retiradas do herança轮滑

| 移除的项 | 原因 |
|---|---|
| `wheel_speed`，`braking`，`skating_air_time`，`glide`，`single_support`，`gait_symmetry`，`forward_lean`，`heading_hold` | graceful slide reward: 不适用于蹲下的状态 |
| `feet_flat` | 起身时轮滑鞋不会贴平地面，该惩罚会妨碍动作 |
| `hip_roll_neutral` | 起身需要向外伸展双腿 |
| `pose`，`com_height_target` | 替换为以下定位/高度目标 |
| (`upright` (高斯基底)) | 被替换为 `upright_linear` + `upright_sharp` |

### 滑轮遗产守则

| 奖励 | 权重 | 角色 |
| --- | --- | --- |
| `action_over_limit` | −0.5 | sim2real (超控超过限位器)的保护，与任务无关 |
| `self_collisions` | −1.0 | |
| `body_ang_vel` | **−0.05** | 有意轻量化：`standup`文档显示，当为−0.15时，记录器会冻结（阻止运动） |
| `angular_momentum` | −0.02 | |
| `action_rate_l2` | curriculum −0.4 → −0.8 → −1.0 | 使轮滑平滑至−1.0；我们重新开始使用`standup`的斜坡（开始时柔和→有助于大翻转的启动） |
| `neck_action_rate_l2` | −0.5 | 头部稳定 |
| `neck_joint_pos_l2` | −0.5 | 保持头部直立（`roller_slope`的选择）——**取代**`head_pose`的命令`standup` |
| `joint_torques_l2` | −1e-3 | |

### 添加

| 奖励 | 权重 | 角色 |
| --- | --- | --- |
| `joint_torque_rate_l2` | −2e-3 | 抗抖动：`standup`将其识别为唯一不会阻碍翻转的减震器（它惩罚的是力矩的变化，而不是其幅度或躯干的旋转） |

### 回放奖励（移植自`standup`，重新映射）

这十个术语被**复制**，其权重已经根据`microduck_standup_env_cfg.py`中记录的迭代调整好。只有关节索引和两个高度发生了变化。
所有现有的mdp函数都存在——**无需在`mdp.py`中编写任何内容**。

| 奖励 | MDP 函数 | 权重 | 旋转执行器参数 | 角色 |
|---|---|---|---|---|
| `pose_stand_legs` | `pose_target_match` | +8.0 | `std=0.5`, `joint_indices=_LEG_JOINTS`, `target_overrides=None` (HOME) | 目标关节姿态 |
| `pose_stand_l1` | `pose_l1_penalty` | +5.0 | `joint_indices=_LEG_JOINTS`, `target_overrides=None` | 弹性 L1：梯度在 HOME 较远时保持恒定 |
| `height_stand` | `height_target_gaussian` | +4.0 | `std=0.04`, `target_height=0.138` | 高斯分布较宽 → 从地面发射 |
| `height_stand_sharp` | `height_target_gaussian` | +4.0 | `std=0.015`, `target_height=0.138` | 高斯分布较窄 → 强制最后几厘米 |
| `height_stand_l1` | `height_l1_penalty` | +30.0 | `target_height=0.138` | 使“保持在地面”成为负分（否则会陷入懒惰的最优解） |
| `com_upward_velocity` | `com_upward_velocity` | +3.0 | `max_height=0.148` | 对 `standup` 的上升运动进行惩罚（例如，0.125 与 0.115 相比，相当于 +10 mm 的上升裕度） |
| `gentle_rise` | `trunk_vertical_accel_penalty` | −0.02 | | 对 `\|a_z\|` 进行惩罚 → 保持上升的平滑和恒定速度 |
| `upright_linear` | `body_upright_linear` | +6.0 | | `cos(tilt)`：躺下时梯度较强 |
| `upright_sharp` | `upright_gaussian_at_height` | +6.0 | `std=0.3`, `height_low=0.075`, `height_high=0.138` | 紧致的高斯分布 → 杀死后仰倾斜 |
| `standing_composite` | `standing_composite_score` | +15.0 | `height_std=0.04`, `upright_std=0.40`, `pose_std=0.40`, `target_height=0.138`, `joint_indices=_LEG_JOINTS` | 高度 × 正确 × 姿态得分乘法器 |

凡是 `standup` 使用 `asset_cfg=SceneEntityCfg("robot", body_names=("trunk_base",))` 的项，此处也使用相同配置。

**v1 省略躯干和头部的碰撞冲击惩罚。** 与 `standup` 一致，此类惩罚仅在 `velstand` 中启用。

---

## 观察与控制

**观察**：完整继承自 env roller (61D)。没有任何修改——这就是为什么我们从这个 env 中继承的原因。

我们添加了 `nan_policy = "sanitize"` 到 actor 和 critic 的组中，就像 `roller_slope`：一个罕见的接触会导致自由关节发散到 NaN，观察值被清理（→ 0）以防止训练失败，同时环境的错误会在下一个步骤中重置。

**控制**：slot `twist` 被中立化，与 `standup` 完全相同。

```python
command = cfg.commands["twist"]
command.rel_standing_envs = 0.0
command.rel_heading_envs  = 0.0
command.heading_command   = False
command.ranges.heading    = None
command.resampling_time_range = (EPISODE_LENGTH_S, EPISODE_LENGTH_S * 2)
command.debug_vis = False
command.ranges.lin_vel_x = (-0.01, 0.01)
command.ranges.lin_vel_y = (-0.01, 0.01)
command.ranges.ang_vel_z = (-0.05, 0.05)
cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(command))
```

这些 slots `head_pose` (4) 和 `body_pose` (6) 保持零填充——家族惯例
轮滑 (`roller`, `roller_crouch`, `roller_slope`). C'est un écart assumé vis-à-vis du `standup` de
行走 (`head_pose`), qui pilote la tête via une vraie commande `scripts/infer_policy.py` 4D (voir « 风险 »).

解释扭转中中和的正当理由：在 `standup`，行走的策略 `--standing` 被加载到 `--walking`，切换是 **自动根据速度命令的大小** (`infer_policy.py:262`，阈值 0.05)；当 `standing` 激活时，扭转槽被设置为零 (`infer_policy.py:239`)。相位槽（`ground_pick`, `fold`) 用于单次触发的特技，而不是连续动作。

---

## 重置

添加事件 `set_ground_state`（模式 `reset`），插入 **在** `reset_base` 和 `reset_robot_joints` 的继承事件之后（事件顺序遵循字典中插入顺序）：

```python
cfg.events["set_ground_state"] = EventTermCfg(
    func=microduck_mdp.set_random_ground_state,
    mode="reset",
    params={
        "face_down_prob":  0.50,   # ventre — piloté par le curriculum ci-dessous
        "face_up_prob":    0.00,   # dos — introduit tard (le plus dur)
        "sitting_prob":    0.00,   # pas de bucket assis → aucun override de joint à remapper
        "standing_prob":   0.50,
        "prone_z_min":     0.076,  # cf. note ci-dessous — pas un simple héritage du standup
        "prone_z_max":     0.09,
        "standing_z_min":  0.134,  # roller (contre 0.11–0.12 pour les pieds)
        "standing_z_max":  0.144,
        "sitting_tilt_max": math.radians(10),  # ± bruit de pitch/roll ; s'applique AUSSI au bucket debout
    },
)
```

Note : 在 `set_random_ground_state` 中，桶 `standing` 重复使用了桶 `sitting` 的四元数 —— 因此桶 `sitting_tilt_max` 也会在站立时产生噪音，这是预期的。

**在 `prone_z_min` = 0.076（而不是 0.05，错误地重复了 `standup` 的值）**：俯卧和背部姿势共享一个 z 坐标范围，但它们测量的接触高度不同——俯卧为 0.0752，背部为 0.0475；因此，单一的坐标范围可能不适合两者。`standup` 的评论解释了其`0.05` 底板的原因，因为它在 **在重力下稳定后测量的高度约为 0.044**；然而，在重置瞬间，重点在于 HOME 姿势下的接触高度，而不是跌落后恢复的高度。在 0.05 的高度，腹部会在地面下 **陷入 25 毫米**，然后策略通过 `gentle_rise` / `joint_torque_rate_l2` 为此付出代价。`prone_z_min = 0.076` 消除了这种嵌入，代价是背部在开始时高出其恢复高度 28-42 毫米——这比接触嵌入是一个更柔和的特征。

无 `mdp.py` 修改：`reset_robot_joints` 基础使用 `joint_names=(".*",)` 与 `velocity_range=(0.0, 0.0)` 和 `default_joint_vel` (HOME_FRAME `joint_vel={".*": 0.0}`) → 每次重置时，4 被动轮已经重置。已验证。

**课程调度 `ground_state_mix`** (`event_param_curriculum`)，即使初始逻辑简单 → 复杂，也与 `standup` 相同：后背部分被延迟引入，并在最后接受最多训练。

| 迭代 | 站立 | 腹部 | 后背 |
|---|---|---|---|
| 0 | 0.50 | 0.50 | 0.00 |
| 600 | 0.35 | 0.45 | 0.20 |
| 1500 | 0.25 | 0.40 | 0.35 |
| 2500 | 0.20 | 0.40 | 0.40 |

(步骤单位为 `common_step_counter` = `iter × 24`.)

**Poussées** : `push_robot` 是从滚轮（±0.2 m/s，间隔 3-6 秒）的推力（env roller）继承来的。添加了从 `standup` 上的课程调度来避免干扰热启动：0 → ±0.08（迭代 500）→ ±0.2（迭代 1000）。

**终止条件** ：移除了 `fell_over`（机器人 **开始** 倒下——在这里，倾斜终止条件没有意义）。`nan_state` 被继承并保留下来。

**地形** ：`plane`。对于这个 v1，没有粗糙度变体——与滚轮环境一致，该环境没有 `rough` 参数。

---

## 旋转滚动摩擦课程调度，反转

这是设计中真正的新部分，也是任务提出的核心问题：**轮子在滚动，没有纵向附着力来推动地面。**

该机制已经存在并被继承（`randomize_wheel_friction` 通过 `dr.dof_frictionloss` 在 `^passive_.*` + `wheel_friction_curriculum` 上）。在滚轮环境中，它从 0 → 0.0015 上升。在这里，我们将它 **下降**：

| 迭代 | 摩擦损失 | 效果 |
|---|---|---|
| 0 | 0.05 | 轮子几乎被锁住 → 它像有腿一样站起来 |
| 1000 | 0.02 | |
| 2000 | 0.008 | |
| 3000 | 0.003 | |
| 4000 | 0.0015 | 真实的滚动摩擦值（滚轮环境的真实值） |

`wheel_friction_curriculum` 只简单地应用最近达到的阶梯 `if env.common_step_counter > stage["step"]` — 它在下降时也表现得同样好。
**无需编写任何代码。**

**这个课程调度告诉我们**：如果 `Episode_Reward/standing_composite` 在摩擦降低时倒下，我们将得到明确的证据，表明无附着的“腿式”动作无法传递到自由轮子，需要引导滑冰者的滑行技术（如中间的膝盖支撑，一个一个地使用滑冰鞋）。这是一个可利用的结果，而不是失败。

---

## 网络和 PPO

与 `standup` 一致。actor 和 critic 都使用 `(512, 256, 128)` 和 ELU，开启 `obs_normalization=True`（`export.py` 将归一化器写入 ONNX），PPO 采用 `lr=1e-3` 和自适应调度，`desired_kl=0.01`，
`entropy_coef=0.01`, `gamma=0.99`, `lam=0.95`, `num_steps_per_env=24`, `save_interval=250`,
`max_iterations=15_000`。**关闭对称性增强**，因为 `SYMMETRY_CFG` 按旧的 51 维布局编写，无法处理 61 维布局。这与所有 v1.5+ 的环境一致。

---

## 测试

`tests/test_roller_standup_cfg.py` :

1. 环境被构建 (`play=False` 和 `play=True`)；
2. **关节索引 `_LEG_JOINTS` / `_NECK_JOINTS` / `_WHEEL_JOINTS` 的名称是正确的**（以防止间隔轮子的脆弱性）；
3. 预期的记录奖励存在，滑冰奖励不存在 (`wheel_speed`，`glide`，`single_support`，`feet_flat`，……)；
4. `fell_over` 不存在，`nan_state` 存在；
5. 课程调度 `wheel_friction` 是递减的，并且最终为 0.0015；
6. 课程调度 `ground_state_mix`：最后一个层级的概率之和为 1，并且 `face_up_prob` 以单调递增的方式增长；
7. **观察的对称性**：actor/critic 的名称和维度与 `make_microduck_velocity_rollers_env_cfg()` 的相同（否则 ONNX 在插槽中无法加载）。

启动：`uv run --with pytest pytest tests/ -q`。

---

## 训练和部署

```bash
uv run train Mjlab-RollerStandUp-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max_iterations 15000
```

监控`Episode_Reward/standing_composite`（必须上升），尤其是其在滚动摩擦级（迭代1000/2000/3000/4000）的行为。

Play : `uv run scripts/play_latest.py`. Export : `uv run scripts/export_latest.py`.

部署目标：策略`--standing`面对策略`--walking`的轮滑，自动切换命令幅度。**保留**：`infer_policy.py` 是本地的 sim/clavier 脚本；机器人运行时是 Rust 二进制文件`microduck_runtime`，不在该仓库中——这里没有验证它是否提供与相同切换机制的等效`--standing`。转移文档只列出了`--model`、`--ground-pick`、`--fold-policy`。待确认。这不会改变训练过程：如果运行时没有这个槽位，策略仍然可以在按钮槽位中使用（命令将变为一个阶段，而不是零——这将是唯一需要调整的地方）。

## 挑战与警戒点

1. **自由轮记录可能需要专门的技术来实现。** 这是主要的风险。摩擦课程被设计为以可读的方式解决这个问题，而不是绕过它。
2. **“背部”桶是最难的。** `standup` 文档指出，在这个姿势上它会“什么都不做”冻结，并且问题的原因是 *运动阻尼器* (`body_ang_vel` 高，`action_rate` 太强)。这里采用的值是“到处都能站起来”版本的值——除非有理由，否则不要增加它们。
3. **无头零填充 vs 命令`head_pose`。** 如果策略在`--standing`中部署，并且有人操作头部按钮，`infer_policy`将`cmd[3:7] = head_offset`，策略会看到分布外的行为。这种选择是出于对轮滑驾驶的惯例；如果头部驾驶在滚动过程中变得必要，需要重新考虑。
4. **摩擦损失0.05远非现实。** 从0到2000次迭代的阶梯生产出的策略无法转移；只有在最后一个阶梯之后的检查点（迭代4000+）才是部署的候选者。

## 超出范围

- 将滚动策略集成到记录中（配方`velstand`）——决定推迟，直到可行性验证。
- 侧边的起始桶。
- 粗糙/崎岖地形变体。
- 根据根部/头部碰撞施加惩罚。
- 对`roller`，`roller_crouch`，`roller_slope`，`standup`，`velstand`或`mdp.py`的任何环境修改。
