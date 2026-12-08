# VelStand policy — 如何训练当前的策略

一个策略能够行走、在零命令下保持站立不动、保护性地倒下并重新站起来，头部可转向，（从 v7 开始）身体在站立时可转向，以及（从 v8 开始）平稳可靠地执行起身和偏航命令。任务 `Mjlab-VelStand-Rough-Backlash-MicroDuck`，配置文件 `src/mjlab_microduck/tasks/microduck_velstand_env_cfg.py`（其模块文档字符串和每个 `ENABLE_*` 开关持有的设计和学习路径）以及 `src/mjlab_microduck/tasks/distill.py` 中的 BC 机械装置。

**Current policy: wandb `pollen-robotics/mjlab_microduck/j4i6yoq2` @ `model_1250.pt`** —
`velstand.onnx` 在 Hub `pollen-robotics/microduck-policies`，标签为 **v9** (2026-11)，这是
**v7 文件未作更改重新发布的文件**。v8 (`0045i2si` @ 2749，2026-10-12) 在机器人上表现不如 v7，因此被回滚；v9 存在只是为了让机器人端的策略更新器看到一个更新版本，而不是一个降级版本。

**最新政策（2026-11-10）：v7 + yaw remap = wandb `pollen-robotics/mjlab_microduck/n3fg9pgq` @ `model_2000.pt`** (Hub `apirrone/velstand_v7_yaw_remap`，尚未纳入官方集合)。在机器人上，它表现得像 v7，并且表现更好。请参见下方的“Stage v7 + yaw remap”。

**最新策略，金属齿轮（2026-11-10）：v7 + 飞轮角度映射在金属齿轮伺服模型上微调
domain randomization = wandb `pollen-robotics/mjlab_microduck/j3tf601c` @ `model_2999.pt`** (Hub
`apirrone/velstand_metalgears_2999`，私人，尚未纳入官方集)。对于带有金属齿轮 XL330 的髋关节弯曲、膝盖和颈部弯曲的机器人，它工作得很好。请参见“金属齿轮阶段”下方的内容。在分支 `xl330-metal-gears` 上，每一轮训练都使用该伺服模型（README，“执行器模型”）。

**当前检出版本训练 v7 加偏航角重映射的配置。** 开启 `ENABLE_ANCHOR_YAW_REMAP`，关闭 v8 的两项起身改动（`ENABLE_JOINT_MASKED_TEACHER` 和 `ENABLE_WIDE_SPAWNS`）。全部关闭时，通过比对完整配置确认所有环境配置（平地／崎岖地面，训练／回放）均与提交 `454ddb91` 相同，后者也已确认与训练 v7 的提交 `53fb7d1` 一致。训练器配置仅有无实际效果的 bc_cfg 默认值，以及改从 Hub 训练包加载教师（检查点相同）的差异。全部开启可复现 v8。

## 行系

直到 v7 每个阶段都是 **热启动** (`MICRODUCK_WARM_START=1` + `--agent.resume True` 在另一次运行的检查点上开启)：权重、观测归一化器和优化器保持不变，`common_step_counter` 并且迭代从 0 开始，因此 velstand 的自身课程（倒地禁用、俯卧/蹲姿生成、恢复经济学、保护成本、翻倒推力）从阶段 0 重新运行。继承的加速度方案课程被合并到最终阶段（`WARM_START = True`）。
v8 的阶段是 **纯粹的恢复**（没有 `MICRODUCK_WARM_START`）：计步器继续运行，因此每个课程保持在最终阶段——策略被微调，而不是重新教授。

| 阶段 | 训练运行 @ 跑步点 | 代码 | 它添加了什么？ |
|---|---|---|---|
| 步行教师 | `441tzs6d` @ 3750 | 速度配方 | `alpha_walking.onnx` — 学生开始的行走步态和BC锚定的行走步态 |
| 站立教师 | `69u48n8l` @ 9750 | 站立环境 | `alpha_stand.onnx` — 起始 BC 专家（从 v7 开始，还是身体倾斜老师） |
| velstand v1 | `6op8a8u8` @ 5999 | `d3edc1f` (tag `velstand-best-6op8a8u8`) | 保护性摔倒 + 通过专家BC站起 + 走路锚点，平地 |
| v5/v6生产 | `fhathosb` @ 3750 | `e40fbda`，分支 `protective_fall` | 相同的配方适用于Rough + Backlash，修复了地形崎岖的生成问题。 |
| **v7 prod = v9** | **`j4i6yoq2` @ 1250** | `53fb7d1`，分支 `improve_velstand2` | 站立身体控制（下方） |
| v8 起滑 | `qz5g3bwi` @ 1750 | `333ef7b`，分支 `improve_standup_velstand` | 关节掩码站立教师 + 宽式起始生成（下方）；已测试机器人，未发表 |
| v8 (已回滚) | `0045i2si` @ 2749 | `3750776`，分支 `improve_standup_velstand` | 步行锚点以校准的 yaw 重映射和精细 yaw 奖励（见下文）；Hub v8，被 v9 替换为 v7 |
| **v7 + yaw remap** | **`n3fg9pgq` @ 2000** | 分支 `velstand_v7_yaw_remap` | 仅v8b的锚点Yaw重映射，从v7开始的简单恢复（见下文） |
| **金属齿轮** | **`j3tf601c` @ 2999** | 分支 `xl330-metal-gears` @ `0cbe40ae` | 在带 1 A 电流上限的金属齿轮舵机模型上续训 v7 加偏航角重映射的配置，见下文 |

## 阶段金属齿轮 — `j3tf601c` (2026-11-10)

| | |
|---|---|
| 运行环境 | HF Jobs, `rtx-pro-6000`，命名空间 `pollen-robotics` (作业 `6af2e0939737d9a9e08fa0ab`，检查点在 `pollen-robotics/velstand-v7-yawremap-metalgears`) |
| 起始检查点 | `n3fg9pgq` @ `model_2000.pt`，**续训**（课程保持在最终阶段） |
| 代码版本 | 分支 `xl330-metal-gears` @ `0cbe40ae` (BAM `xl330m288t-mg-rl`) |
| 使用的检查点 | **`model_2999.pt`** (最后的一个) — 机器人测试于 2026-11-10：工作得很好 |

```bash
uv run train Mjlab-VelStand-Rough-Backlash-MicroDuck --env.scene.num-envs 4096 --agent.resume True \
  --wandb-run-path pollen-robotics/mjlab_microduck/n3fg9pgq --wandb-checkpoint-name model_2000.pt \
  --agent.max_iterations 1000 \
  --hf-jobs --namespace pollen-robotics --flavor rtx-pro-6000 --run-name velstand-v7-yawremap-metalgears
```

### 原因

机器人现在在左/右髋屈曲、左/右膝和颈部屈曲处安装了金属齿轮 XL330-M288-T，运行 ROBOTIS 的 V4 固件，这在位置控制中强制执行 1 A 电流限制（工厂固件仅在基于电流的模式下执行）。使用塑料齿轮策略运行时，它们稍微有些偏离，最差的是在推恢复时。应力测试日志显示了限制的重要性：没有它时，这些关节在行走时峰值电流为 1.6–2.5 A（p95），10 秒窗口中有 15–30% 的时间关节电流超过 950 mA。

### 什么改变了（仅限执行器 —— 奖励、课程调度、DR、观测值未改变）

| 部件 | 什么 |
|---|---|
| BAM `xl330m288t-MG` m6 | 在机器人伺服配置（V4 固件，I = D = 0，`pwm_slope` 255，`current_limit` 1000 mA）的悬臂台上识别，90 条日志，3 个质量，kp 50–400；供应侧电流限制为 1 A。保留外 MAE 14.3 mrad；在大步幅时 16–20 mrad，而没有限制器时为 28–36 mrad。摩擦是与塑料齿轮的主要区别（负载依赖的斯蒂贝克项 ≈ 0.23，与 ≈ 0 相比）；kt、R、电枢在 ~10% 的范围内与这里使用的塑料齿轮模型一致 |
| 每关节伺服模型 | `per_joint_motors=((METAL_GEAR_JOINTS_EXPR, "xl330m288t-MG"),)`，一个 BAM 执行器组，`(J,)` 参数 (`bam_servos.py`）；塑料齿轮关节不变，没有电流限制 |

### 模型评估 (`scripts/velstand_bench.py`，平面 + 齿隙，每种情况 64 个环境，都在金属齿轮模型上）

| | 2500 | 2750 | **2999** | `n3fg9pgq@2000` |
|---|---|---|---|---|
| 0.8 / 1.0 / 1.2 m/s 推扰后的跌倒率 | 47 / 77 / 97 | 55 / 73 / 89 | 53 / 77 / 98 | 50 / 69 / 91 |
| … 恢复中，跌倒百分比 | 90 / 86 / 95 | 94 / 91 / 86 | **97 / 96 / 97** | 97 / 95 / 84 |
| 提升 HOME fd / fu / side | 100 / 98 / 100 | 100 / 92 / 98 | **100 / 100 / 100** | 100 / 98 / 100 |
| 提升 RJ FD / FU / 侧边 | 100 / 95 / 92 | 98 / 83 / 92 | 97 / 92 / 89 | 98 / 84 / 91 |
| 在原地±0.6 / ±1.0 rad/s | +0.57 / −0.56 · +0.99 / −0.95 | +0.52 / −0.54 · +1.04 / −0.87 | +0.58 / −0.53 · +0.90 / −0.88 | +0.43 / −0.58 · +0.97 / −0.99 |
| vx 0.2 / 0.4 → 达成 | 0.08 / 0.18 | 0.08 / 0.17 | 0.09 / 0.19 | 0.09 / 0.19 |
| 直线滑行漂移 | ≤ 0.04 | ≤ 0.11 | ≤ 0.06 | ≤ 0.02 |
| 身体滚转 ±10° 倾斜 | 1.6 / 3.1 % | 0 / 0 | 0 / 4.7 % | 0 / 0 |

### Checkpoint选择
±~6 points是64个环境中的噪声。`n3fg9pgq@2000`在金属合金模型（每个案例32个环境，未进行微调之前）上已经非常接近：行走/偏航/身体不变，推力在噪声范围内。

2999: 最佳推力恢复在每个量级，并且最佳从 HOME 状态起身，原地 ±0.6 对称。
弱点：原地 ±1.0 时 0.90 / -0.88，直线行走漂移达到 0.06 rad/s，4.7% 的摔倒发生在身体滚转 -10°。2750 的起身动作最弱（rj 面朝上 83%，16% 从未起身），并且漂移最多。2500 从随机关节起身效果最好，并且转向均匀，但推力恢复效果较差。

### 部署预演记录

此前 CPU 部署预演（`infer_policy.py`）未模拟指令延迟。在 0.2 m/s 的指令下，velstand 的速度为 0.00 m/s（develop 分支同样如此）。现在已加入训练所用的 3–6 个物理步的延迟。即便如此，2500 检查点在预演中仍无法从静止按 0.2 m/s 指令起步，但在 0.3 m/s 指令或 Warp 仿真中可以。比较检查点时也应检查低速起步。

## v7 加偏航角重映射阶段 — `n3fg9pgq` (2026-11-10)

| | |
|---|---|
| 主机 | HF Jobs, `rtx-pro-6000` |
| 起始检查点 | `j4i6yoq2` @ `model_1250.pt`, **续训**（课程保持在最终阶段） |
| 使用的检查点 | **`model_2000.pt`** (run ended at 2249) — robot-tested 2026-11-10: like v7, turns better |

```bash
uv run train Mjlab-VelStand-Rough-Backlash-MicroDuck --env.scene.num-envs 4096 --agent.resume True \
  --wandb-run-path pollen-robotics/mjlab_microduck/j4i6yoq2 --wandb-checkpoint-name model_1250.pt \
  --agent.max_iterations 1000
```

### 为什么

v8 在机器人上表现比 v7 更好，但还是被回滚了，原因是其他原因，因此 v8 的起立变化（v8a）是嫌疑人，而航向重映射（v8b）则不是。此阶段仅在 `ENABLE_ANCHOR_YAW_REMAP`（`track_yaw_fine` + ≥ 0.2 rad/s 的转向在位桶）之上应用 v7。

A 重新运行了 v7 阶段（从 `fhathosb@3750` 热启动，运行 `cg9ssbo9`，4000 次迭代）显示，**训练更长时间并不能解决 yaw 问题**：原地 1.0 rad/s 总是 ≤ v7 的 ≈ 0.45，直到第 3000 次检查点，0.6 总是 ≈ 0，而左右偏移和直线行走漂移在检查点之间漂移。这由行走锚定限制，而不是训练时间。

### Sim eval (`scripts/velstand_bench.py`，平坦 + 齿隙，每种情况64个环境，推任务为128个环境)

| | v7 `j4i6@1250` | Hub v8 `0045i2si@2749` | **`n3fg9pgq@2000`** | `n3fg9pgq@2249` |
|---|---|---|---|---|
| 在原地±1.0 / ±0.6 rad/s | +0.48 / −0.41 · ≈ ±0.08 | +0.96 / −0.89 · ±0.56 | **+0.88 / −0.94 · +0.35 / −0.54** | +0.87 / −1.01 · +0.42 / −0.58 |
| vx 0.2, ±0.6 / ±1.0 | +0.33 / −0.20 · +0.53 / −0.41 | ≈ ±0.56 · ≈ ±0.9 | **±0.55 · +0.91 / −0.95** | ±0.55 · +0.91 / −1.01 |
| 直线行走漂移 | ≤ 0.05 | ≤ 0.06 | ≤ 0.01 | ≤ 0.02 |
| 起升 HOME fd / fu / side | 100 / 98 / 100 | 100 / 86 / 92 | 100 / 95 / 100 | 100 / 95 / 100 |
| 起升 RJ fd / fu / side | 100 / 88 / 91 | 98 / 95 / 94 | 98 / 88 / 95 | 97 / 78 / 83 |
| 推动 0.8 / 1.0 / 1.2 m/s，末端上升 | 98 / 95 / 98 | 100 / 97 / 97 (64 envs) | 96 / 94 / 91 | — |

Checkpoint 选择：本次运行的这些检查点之间的起身可靠性（1750: HOME 面朝上 80%，2249: rj 面朝上 78%）；2000 是每个家庭中 v7 水平的检查点。慢的原地转动（0.3 rad/s）仍然 ≈ 0，而 +0.6 在原地则向左较弱。

## Stage v7 — `j4i6yoq2` (站立身体控制)

| | |
|---|---|
| 主机 | COACH2, RTX 5090 |
| 起始检查点 | `fhathosb` @ `model_3750.pt`, 重新训练运行 |
| 使用的检查点 | **`model_1250.pt`** (run ended at 1499; see checkpoint choice) |

```bash
MICRODUCK_WARM_START=1 uv run train Mjlab-VelStand-Rough-Backlash-MicroDuck --env.scene.num-envs 4096 \
  --agent.resume True --wandb-run-path pollen-robotics/mjlab_microduck/fhathosb \
  --wandb-checkpoint-name model_3750.pt --agent.max_iterations 1500
```

### 原因

v5/v6 的 velstand 完全忽略了身体命令（`claude_experiments/velstand_body_probe.py` 测量值为 0 mm / 0°）：速度配方在行走或转向时将 `body_pose` 的值设为 0，范围为 ±5 mm / ±0.05 rad，而行走和行走锚点保持不变，`alpha_walking`，这使得它从未学会。旧管道的 `alpha_stand` 跟踪滚转/俯仰（9.2–9.5° 对 10°），但不跟踪 z 方向。

### 所有更改（都在`ENABLE_BODY_CONTROL`背后）

| 部件 | 什么 |
|---|---|
| `StandingGatedPoseCommand` (mdp.py) | 身体命令 = 采样值 × `twist.is_standing_env` → 走路/转向时为零，因为运行时发送；30% 的零值桶（站立保持训练）；在一半的重采样时将 z 设为零，因此只有倾斜命令存在 |
| 范围 | 滚转/俯仰 ±6° → **±12°** 在迭代 300 时（≈ `alpha_stand` 的训练范围），z −2.5 / +1 cm，x/y/yaw 微小（在 `alpha_stand` 的标准化器内） |
| 转化身体路由 (`body_slice`) | 活动身体命令的站立帧离开行走锚点；**仅倾斜 → `alpha_stand` BC**，z 帧 → PPO 只有（`alpha_stand` 无法蹲下）。命令在观测中，因此这些帧可以分离（没有教师泄露） |
| `body_pose_tracking` | 活动时的站立-门控 z/滚转/俯仰高斯分布（z 标准差 1 cm，角度 5°，权重 2，名义 z 0.116 = 测量的站立脊柱高度） |
| `upright_body_cmd_relative` | 与命令倾斜相同的基准 `upright` 测量 |
| `variable_posture_body_relaxed` | 活动身体命令时，腿部姿态的标准差更宽松（髋滚 0.05 → 0.25 等；紧立标准差定价了一个 10° 滚转，−0.85/步） |

训练前检查奖励（每步，站立，同一环境）：跟踪 10° 倾斜比忽略它好 +1.35（俯仰），+1.57（滚转），+2.1（两者）；零命令不变。

### 模拟评估在选择的检查点（平滑 + 间隙，与 v6 `fhathosb@3750` 对比）

| | v7 `j4i6yoq2@1250` | v6 `fhathosb@3750` |
|---|---|---|
| 前滚翻 ±10° / 俯身翻 ±10° | +8.4 / −8.2° · +9.8 / −7.0° | 0 (ignored) |
| body z −2 cm | ≈ 0 (未学习) | 0 |
| 原地转动 +1.0 / −1.0 rad/s | 0.45 / −0.37 | 0.12 / −0.19 |
| 直线滑行Yaw漂移 (0.3 / 0.4 m/s) | 0.05 / 0.03 弧度/秒 | −0.03 / −0.07 |
| 推扰跌倒率，0.3 m/s（前进 0.35 / 后退 / 转向） | 0 / 9 / 4 % | 1 / 12 / 9 % |
| 轮滑起跳后摔倒起身时间 (1.0 / 1.2 m/s) | 93 / 95 % | 91 / 85 % |

工具: `velstand_body_probe.py`, `velstand_walk_stability.py`, `velstand_improve_bench.py`
(`--only walk|rise`), `velstand_ckpt_eval.sh <run> <ckpt> <ref.onnx>` (所有在 `claude_experiments/` 中，本地，gitignored)。

### 选择检查点

尽管训练指标差异不大，但检查点在 yaw 行为上差异很大：`500` 在 0.4 m/s 时以 0.20 rad/s 的速度向右转，`1499` 则以 0.27 rad/s 的速度向左转。`1250` 没有漂移。始终在选择检查点之前运行走动扫掠。

## 阶段 v8a — `qz5g3bwi` (平滑、可靠的起立)

| | |
|---|---|
| 主机 | COACH2 |
| 开始 | `j4i6yoq2` @ `model_1250.pt`，**直接恢复**（课程保持最终） |
| 使用的检查点 | **`model_1750.pt`**（运行结束于 2749）—— 2026-10-08 测试的机器人，v8b 基础 |

```bash
uv run train Mjlab-VelStand-Rough-Backlash-MicroDuck --env.scene.num-envs 4096 --agent.resume True \
  --wandb-run-path pollen-robotics/mjlab_microduck/j4i6yoq2 --wandb-checkpoint-name model_1250.pt \
  --agent.max_iterations 1500
```

### 为什么

v7 在大约 26% 的随机关节情况下面朝上起始时会倒在地上（`rj_fu`，电池电量低于），并且上升过程非常剧烈（|ω| p50 ≈ 11 rad/s 面朝上）。根本原因：一个吸引子存在于 **站立老师** `alpha_stand` 中，被 BC 模仿——在某些腿配置（髋屈曲 ≈ −0.8 / −0.7，头部偏航 ≈ −1.6）中，老师的标签是“保持在那里”，学生同意。仅遮蔽老师观察头部的观测值（运行 `s4jdgkux`，提交 `2ee6dc8`) 使情况变得更糟（`rj_fu` 从 73% 增加到 55%）：吸引子存在于老师对“腿”配置的响应中。将 `alpha_stand` 中所有关节观测值在 75° 倾斜以上归零喂给老师，可以挽救 93%-100% 的每一种家庭，并且上升过程更为平缓。

### 有哪些变化

| 组件 | 作用 |
|---|---|
| `ENABLE_JOINT_MASKED_TEACHER` | 提取 `bc_cfg` `expert_mask_cols = range(6, 48)` (joint pos / vel / last action)，`expert_mask_tilt_deg = 75`：在倾斜角度超过 75° 的帧上，助教能看到 HOME 关节，因此它可以根据姿态单独标记起身动作；在倾斜角度低于 75°（半起立）的情况下，助教能看到所有内容。 |
| `ENABLE_WIDE_SPAWNS` | prone slice: 随机关节（包括头部）在 50 %，均匀 SO(3) 方向 + 随机关节 25 %，坐姿生成 5 % — 这开始时处于吸引器生活的地方。 |

这个变化的闸门是增加电池加上`--handoff-s`（遮罩教师接管学生卡住的环境），而不是一个短期的本地训练运行(`s4jdgkux`的400次本地检查看起来不错，但完整的训练运行失败了）。

## 阶段 v8b — `0045i2si` (yaw tracking)

| | |
|---|---|
| 主机 | COACH2 |
| 开始时间 | `qz5g3bwi` @ `model_1750.pt`，**纯恢复** |
| 使用的检查点 | **`model_2749.pt`**（最后一个）——机器人测试日期为 2026-10-12 |

```bash
uv run train Mjlab-VelStand-Rough-Backlash-MicroDuck --env.scene.num-envs 4096 --agent.resume True \
  --wandb-run-path pollen-robotics/mjlab_microduck/qz5g3bwi --wandb-checkpoint-name model_1750.pt \
  --agent.max_iterations 1000
```

### 为什么

机器人转向效果不佳：在原地 0.3/0.6 rad/s → ≈ 0, 1.0 → ~0.4；行走时只有大约一半的指令。`alpha_walking`（`441tzs6d` @ 3750）的“行走锚点”具有这一曲线（输入 0.6 → 0，1.0 → 0.35 在原地；行走时约为 0.6 倍）并且 BC 系数为 1.0 的 BC 复制它。移除转向帧（`ENABLE_YAW_FIX`，运行 `sape62zb`，`brkpcnn8`) 后，转向完全消失——保持关闭。

### 什么改变了 (`ENABLE_ANCHOR_YAW_REMAP`)

| 部件 | 什么 |
|---|---|
| `bc_cfg["anchor_yaw_remap"]`（`remap_anchor_yaw`的提炼） | 锚点被馈送使其能够达到所命令的速率的偏航：符号逆表 `ANCHOR_YAW_REMAP`，在 \|v_xy\|（0–0.4）× 目标 \|wz\|（0.1–1.0）之间线性，0 → 0。仅锚点的输入发生变化；学生的观测保持真正的命令和站立教师的帧不变 |
| 表校准 | `claude_experiments/calibrate_walk_yaw.py`：锚点的.pt 运行在 GPU 上批量处理 \|vx\| 0–0.4 × 馈送 ±0.2–2.4 rad/s，单调逆向测量响应。通过重映射（`validate_anchor_yaw_remap.py`)：在原地 0.5 / 0.7 / 1.0 → 0.56 / 0.68 / 1.07，0 落下 |
| `track_yaw_fine` | 仅偏航的高斯分布（`track_yaw_rate_fine`，标准差 0.35，权重 2）——原生术语的标准差 0.71 在小误差时几乎没有梯度 |
| 原地转向桶 | 20% 的扭转重采样是原地转向，\|wz\| ≥ 0.2 |

## v8 模拟评估（平滑 + 齿隙，0.2 = vx 0.2 m/s）

偏航（`velstand_yaw_probe.py --backlash`，达到 rad/s，平均值为在 2 秒后经过直立环境）：

| 命令 | v7 `j4i6@1250` | v8a `qz5g@1750` | **v8 `0045i2si@2749`** |
|---|---|---|---|
| 原地转向 ±0.3 | 0.00 / 0.00 | 0.00 / 0.00 | **+0.08 / −0.22** |
| 原地转向 ±0.6 | +0.08 / −0.03 | +0.05 / −0.04 | **+0.52 / −0.57** |
| 原地转向 ±1.0 | +0.47 / −0.35 | +0.34 / −0.42 | **+0.97 / −0.87** |
| 0.2, ±0.3 | +0.18 / −0.07 | +0.22 / −0.04 | **+0.25 / −0.32** |
| 0.2, ±0.6 | +0.32 / −0.20 | +0.35 / −0.19 | **+0.54 / −0.56** |
| 0.2, ±1.0 | +0.55 / −0.37 | +0.50 / −0.40 | **+0.92 / −0.88** |

站立式 (`velstand_rise_battery.py --backlash`，2 × 128 环境组每组，12 秒；`rj` = 随机关节，`so3` = 均匀朝向，`limp` = 蹬地式着陆)：

| 初始姿态类别 | v7 恢复率 % / 卡住率 % | **v8 恢复率 % / 卡住率 %** | v7 → v8 面朝上 \|ω\| p50 |
|---|---|---|---|
| 面朝下/面朝上/侧向 | 100 / 100 / 100 | **100 / 100 / 99** | 11.1 → **6.8** rad/s (面朝上) |
| rj 面朝下 | 96 / 3.5 | **100 / 0.4** | |
| rj 面朝上 | 73 / **26.6** | **94 / 5.9** | 10.1 → **7.8** |
| rj 侧向 | 91 / 9.4 | **96 / 3.5** | |
| so3 面朝下 / 面朝上 / 蹬地式 | 100 / 86 / 91 | **100 / 96 / 98** | |
| 坐姿 | 89 / 11.3 | **99 / 0.8** | |

超过垂直位移的偏移量在两者之间约为 4-5 度；上升速度较慢（面朝上 t_rec p50 从 1.1 秒变为 1.5 秒），且更为平缓——用户在机器人上看到的情况。

行走 / 推动 (`velstand_bench.py --backlash --only walking,push`)：vx 跟踪 ≈ v7 并且 `alpha_walking`（0.4 米/秒 → 0.17 实现，与老师相同）；直线行走的偏航漂移 −0.02 / +0.03 / +0.08 rad/s 在 0.2 / 0.3 / 0.4 米/秒时（运行早期的检查点向左漂移 +0.10–0.13，最终稳定在 2749）；行走时推动 0.15 米/秒：0.8 / 1.0 / 1.2 米/秒 → 跌倒 53 / 90 / 98%，**恢复 100 / 100 / 99%**（v7 93–95%），t_rec p90 3.2 秒。

### 检查点选择

`0045i2si` 的检查点主要在 yaw 对称性和直线行走漂移方面有所不同：@2000 左右各旋转的角度相差 ~80%，同时向左和向右偏移了 +0.10–0.13 rad/s 直走；@2749 在 yaw 方向上的表现接近对称，直线行走的漂移 ≤ 0.08。在每个检查点上站立表现都一样好。如之前所述：始终先运行 yaw 陀螺仪探针和行走平板，然后再进行选择。

## 已知限制

- **身体z轴（蹲姿）**未被学习（≤ 1 mm对于−2 cm）：该轴没有教师，1500次迭代的PPO并未找到它。
- **缓慢的原地偏航**（从v8固定为0.5 rad/s）。以0.3 rad/s原地旋转仍然很弱且间歇性（+0.08 / −0.22）：该偏航锚点自身在此处有双峰的开始。垫子的默认范围是±1.0 rad/s（`[pad_drive]`在microduck），在v8跟踪的范围内。
- **偏航历史（v7）。** v7的死区来自行走锚点（参见v8b）。一个运行时重映射`wz_obs = sign(c)·(0.33 + |c|/0.6)`是v7的模拟仅工作绕过，对于v8而言，**这不是**，v8会使用真正的命令。

## 重现 / 部署

```bash
uv run scripts/export.py Mjlab-VelStand-Rough-Backlash-MicroDuck \
  --wandb-run-path pollen-robotics/mjlab_microduck/j4i6yoq2 --checkpoint 1250
uv run python claude_experiments/velstand_yaw_probe.py output.onnx --backlash
uv run python claude_experiments/velstand_rise_battery.py output.onnx --backlash
```

始终通过 `scripts/export.py` 导出（观测器正则化已集成到 ONNX 中）。Hub 上的官方集由人工更新（替换 `velstand.onnx`，仅编辑其 manifest 入项，提交，`create_tag vN`）；`uv run publish` 用于单策略仓库。
