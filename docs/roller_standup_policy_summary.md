# 策略 `roller_standup` — 站起来玩轮滑

**目标**：微鸭（轮滑版）从地面出发——腹部朝下或背部朝下——然后 **站稳在轮子上**， **保持站立姿势**。

- **任务** : `Mjlab-RollerStandUp-Flat-MicroDuck`
- **文件** : `src/mjlab_microduck/tasks/microduck_roller_standup_env_cfg.py`
- **基线** : 基于轮滑机器人（`velocity_rollers`) → 同一机器人，相同物理属性/域随机化（Domain Randomization, DR），**相同61D观察**（在运行时可互换，通过 `--new-cmd-obs` 负载）。
- **规格** : `docs/superpowers/specs/2026-08-04-roller-standup-design.md`
- **盲策略** : 无地形扫描；本体感受性 + `projected_gravity`.

## 高度（测量的，不是猜测的）

| pose | 模型脚部 | 模型轮滑 |
|---|---|---|
| 站立 | 0.1172 → `STAND_Z=0.115` 负载下 | 0.1407 → **`ROLLER_STAND_Z=0.138`** |
| 平躺（休息） | 0.075 | 0.075 |
| 平躺（休息） | 0.048 | 0.048 |

休息时的地面高度在两个模型中相同：是躯干的壳接触，而不是脚。

## ⚠️ 关节指数 — 轮子是交错的

```
0-4   jambe gauche      5-6   roues gauches
7-10  cou / tête       11-15  jambe droite      16-17  roues droites
```
`_LEG_JOINTS = [0-4, 11-15]`. 该模型的`standup` (`[0-4, 9-13]`) 值表示没有轮滑，但在这里指向轮滑。被`tests/test_roller_standup_cfg.py::test_joint_indices_match_actual_roller_model`锁定。

## Reset — 出发地面

`set_random_ground_state` : 腹部 (`prone_z` 0.076–0.09，当腹部离开地面时，风速为 0.0752) / 背部 / **已经站立** (`standing_z` 0.134–0.144)，± 10° 的俯仰/横滚噪声。没有“坐姿”桶。只有“站立”桶是必要的：没有它，策略能够上升但无法保持平衡。

**课程调度 `ground_state_mix`** (简单 → 困难，背部最后)：

| 迭代 | debout | 腹部 | dos |
|---|---|---|---|
| 0 | 0.50 | 0.50 | 0.00 |
| 600 | 0.35 | 0.45 | 0.20 |
| 1500 | 0.25 | 0.40 | 0.35 |
| 2500 | 0.20 | 0.40 | 0.40 |

## 奖励


十种已调整权重的术语来自 `standup` ： `pose_stand_legs` (+8)，`pose_stand_l1` (+5)，`height_stand` (+4，标准 0.04)，`height_stand_sharp` (+4，标准 0.015)，`height_stand_l1` (+30)，`com_upward_velocity` (+3)，`gentle_rise` (−0.02)，`upright_linear` (+6)，`upright_sharp` (+6)，`standing_composite` (+15). 更 `joint_torque_rate_l2` (−2e-3)，反抖动不会阻止转弯。

继承的正则项包括 `body_ang_vel` **−0.05**（会抑制动作，**保持较轻**）、`angular_momentum` −0.02、`action_rate_l2`（从 −0.4 渐变到 −1.0，轮滑配置的 −2.0 不适用）、`neck_action_rate_l2` −0.5、`neck_joint_pos_l2` −0.5（保持头部端正）、`joint_torques_l2` −1e-3、`action_over_limit` −0.5 和 `self_collisions` −1.0。

移除所有滑行奖励，以及 `feet_flat`（起身过程中轮滑鞋不会贴平地面）和 `hip_roll_neutral`（起身时需要分开双腿）。

## ⚠️ 硬指标：轮子在滚动

无沿地面推进的纵向附着力。滚动摩擦的**课程调度**是反向的（原本滚轮使物体上升，这里它使物体下降）。

| 迭代 | 摩擦损失 | |
|---|---|---|
| 0 | 0.05 | 轮滑几乎卡住 → 如同用脚一样站起来 |
| 1000 | 0.02 | |
| 2000 | 0.008 | |
| 3000 | 0.003 | |
| 4000 | 0.0015 | 轮滑真正的价值所在 |

监控各层级的`Episode_Reward/standing_composite`。如果崩溃，脚部紧贴地面不会传递到自由轮上 → 将需要采用轮滑者的引导技术（如中间支撑、一只一只地滑行）。这是一次结果，而非失败。

监控机器人在`standing_composite`中的水平偏移，每次摩擦层变化。`root_link_pos_w[:2]`既看不到也不衡量水平速度：一个在滑行时远离起点的策略和一个滑行并停止的策略获得相同的分数。只要没有视觉上测量这种偏移，摩擦力课程（这个环境中的问题，这个环境存在的策略是为了解决）的结果就不可靠。

Sim2real：只有第 4000 次迭代后的检查点才有资格部署。在此之前，策略依赖于真实机器人上不存在的摩擦力。

## 指令

将 `twist` 槽位的指令设在接近零的范围内，`lin_vel_x`、`lin_vel_y` 为 ± 0.01，`ang_vel_z` 为 **± 0.05**（扩大到 5 倍，与 `standup` 相同）。`head_pose` 和 `body_pose` 槽位按轮滑约定填零。部署时使用 `--standing` 加载此策略，以 `--walking` 加载轮滑策略，按指令幅度自动切换（`infer_policy.py:262`，阈值 0.05）。此时 twist 槽位保留为零（`infer_policy.py:239`）。

**Réserve** : `infer_policy.py` 是本地 sim/clavier 的脚本。机器人运行时是 Rust 二进制文件 `microduck_runtime`，不在仓库中——它尚未验证是否提供了一个等效的 `--standing`。过渡文档仅列出了 `--model`，`--ground-pick`，`--fold-policy`。待确认。

## 终结

`fell_over` **被删除** (机器人启动时跌倒)。`nan_state` 继承。`nan_policy="sanitize"` 使用 actor/critic 的策略。

## 网络与 PPO

Actor 和 critic `(512, 256, 128)` 选中，PPO `obs_normalization=True` 自适应，`lr=1e-3`，`desired_kl=0.01`，`gamma=0.99`，`lam=0.95`，episode `num_steps_per_env=24`，s，6。 **对称性关闭** (`max_iterations=15000` 为 `SYMMETRY_CFG` 布局 51D）配置。

## 运行命令

```bash
uv run train Mjlab-RollerStandUp-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max_iterations 15000
uv run scripts/play_latest.py        # alias md-play
uv run scripts/export_latest.py      # alias md-export
uv run --with pytest pytest tests/test_roller_standup_cfg.py -q
```

### ⚠️ 轮滑时摔倒的警示

一个动作从未以默认的蹲姿开始：play的执行器被重置为初始状态，因此`common_step_counter`从0开始，课程调度应用其阶段0，其中`face_up_prob = 0`。我们只能看到50%的站立和50%的站立起来，无论加载的检查点成熟度如何。然而，蹲姿是最具挑战性的，正是我们想要检查的地方。

`STANDUP_PLAY_FACE_UP` 力求混合（与 `SLOPE_PLAY_DIFFICULTY` 中的相同模式 `roller_slope`），**仅在路径 `play=True`** — 训练和其简单的课程调度均不受影响：

```bash
STANDUP_PLAY_FACE_UP=1.0 md-play    # 100 % de départs sur le dos
STANDUP_PLAY_FACE_UP=0.4 md-play    # le mélange du dernier palier du curriculum
STANDUP_PLAY_FACE_UP=none md-play   # défaut (palier 0, pas de dos)
```

其余样本（`1 - face_up`）均分：在报告的第二部分，最后一级的 2:1 分布中，
因此 `0.4` 精确复制了训练结束时的混合（0.40 / 0.20 / 0.40）。

## 🔧 修正反暴力（经过第一次机器人测试）

**症状** 在第 4000 多个检查点时：非常剧烈的运动，头撞到地面，
机器人从后面摔倒失败。 **也在模拟中出现** → 这既不是仿真到真实（sim2real），也不是检查点太年轻，
而是奖励设计的问题。

**根本原因：`gentle_rise` 奖励了暴力。** `trunk_vertical_accel_penalty` 已经返回了 `-|a_z|` (`mdp.py:2171`)；乘以重量 **−0.02**，从 `standup` 继承而来，
这就形成了双重负数，因此 `+0.02·|a_z|` — **身体加速越突然，策略的奖励越高**。通过日志确认：
`Episode_Reward/gentle_rise = +0.0118` sur le run `vweolw91`，这是唯一一个正的惩罚项。

`mdp.py` 混合了两种符号约定，这是陷阱：

| 项 | 函数返回 | 正确的权重 |
|---|---|---|
| `height_stand_l1`，`pose_stand_l1`，`gentle_rise` | `-abs(...)`，已经为负 | **正数** |
| `joint_torques_l2`，`joint_torque_rate_l2`，`action_rate_l2`，`body_impact_cost` | 正数的大小 | **负数** |

被锁定在 `test_already_negative_penalties_use_positive_weights`。

⚠️ **步行者`standup`的修正器具有完全相同的问题**（相同的函数，相同的权重 −0.02）。
这解释了在评论中记录的无休止的减震尝试失败的原因（“暴力 / 摇晃 / 超出范围 - 回到地面”）：
它们对抗着推动策略在相反方向的项。 **在这里未修正** — 这是另一个环境，需要单独处理。

**结构相关的问题。** 总奖励在 ≈+41.6饱和到 95–99% 之间，而所有执行器的总奖励 ≈−1.2%，其中 `joint_torque_rate_l2`–−0.0002/步和 `joint_torques_l2`–−0.0001/步，即没有奖励。
比率约为 35:1 : 没有任何理由过于温和。

**État actuel des corrections :**

| | avant | maintenant | pourquoi |
|---|---|---|---|
| `gentle_rise` | −0.02 (奖励) | **+0.02** (惩罚) | 标签修正；奖励保持小，以确保在翻转时policy值较高——`\|a_z\|`在翻转时必然很高，大重量会成为运动的阻碍 |
| `joint_torque_rate_l2` | −2e-3 | **−0.2** | 拉杆安全：惩罚力矩变化，而不是运动 |
| `head_impact_penalty` | 无 | **始终无** | 尝试过−1.0，导致policy冻结——详见下文 |

### ⚠️ 撞头冲击力惩罚使策略冻结 — 不要照搬

使用 `velstand` (`body_impact_cost`，子树 `neck`，-1.0，阈值 2.0) 的值：**策略已经收敛为保持静止。** 测量 (run `d8rnko6p`)：

| 术语 | 之前（剧烈） | 有头冲击力（冻结） |
| --- | --- | --- |
| `standing_composite` | +14.32 | **+3.26** |
| `upright_sharp` | +5.76 | +1.06 |
| `head_impact_penalty` | — | **−1.01** ← 最大的负数项 |
| `joint_torque_rate_l2` | −0.0002 | −0.255（因此不是罪魁祸首） |

错误的推理：认为对“针对性”的惩罚不会限制运动。
**这里错误——为了从背部站起来，这个机器人会旋转其头部和肩膀。** 头部是旋转的关键支撑点，而不是一个旁生的伤害；惩罚头部会封锁唯一可用的机制，而背部已经是一个失败的例子。

**导致动作停滞的局部最优。** 机器人躺着时，`pose_stand_legs` 仍能拿到满分 8 中的 **+7.72**。躺卧时双腿原本就在 HOME 位，几乎无需动作即可获得此奖励。因此需要由 `height_stand_l1`（权重 +30）使留在地面上的净奖励为负，应保持其强度。

**Hypothèse en cours de test** : taper la tête était un *症状* de la violence (le bug de signe payait la brutalité, et une montée brutale finit sur la tête), pas un défaut séparé. Si le slam revient maintenant que le signe est corrigé, la reprise doit être une pénalité **高高**（如`upright_sharp`所示），这会避免倒地旋转阶段。

**方法论** ：这三次修正是同时进行的，因此无法确定凝固现象——只有最有可能的嫌疑人被指认。未来一次一次地进行修正。

**动作仍猛烈时的重调方法。** 收敛时 `|Δτ|²` 约为 0.1，因此 `joint_torque_rate_l2` 的贡献约为 `0.1 × |poids|`。优先加重这一项。`body_ang_vel`（−0.05）和 `action_rate_l2`（逐步调到 −1.0）均会抑制动作，`standup` 记录中这两项分别为 −0.15 和 −1.2 时，仰卧起身会停滞。若仰卧起身失效，优先调低 `joint_torque_rate_l2` 的惩罚强度。

## 本文范围之外

将记录整合到滚动策略（`velstand`食谱）中；侧向起始桶；粗糙变体；头部/躯干撞击惩罚。

当前奖励未惩罚躯干水平速度 `root_link_lin_vel_w[:, :2]`，因此机器人滚出一段距离再起身也能拿满分。起身本身需要平移，直接奖励静止会抑制动作，`standup` 已记录过这种失败模式。若实测确认滚动过远，可在接近 `ROLLER_STAND_Z` 时再启用静止奖励。
