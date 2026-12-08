# 坐立策略 — 当前策略是如何训练的

在一项策略中（姿态标志位于twist vx槽中：0 = 站立，1 = 坐下），允许头在两种姿态中命令。任务`Mjlab-SitStand-Flat-MicroDuck`，配置`src/mjlab_microduck/tasks/microduck_sitstand_env_cfg.py`（模块文档字符串包含奖励设计及其课程大纲）。

当前策略：wandb `pollen-robotics/mjlab_microduck/vfhxgrum` @ `model_2250.pt`（在真实机器人 2026-10-01 上验证）。这是一个两阶段 lineage — 基础运行，然后是一个相同的任务 **重置**，采用坐姿跌倒强化。

## 阶段 1 — 基础训练运行 `jngaedcs` (从头开始)

| | |
|---|---|
| 代码 | commit `c832147` ("better sit stand", 2026-08-12) |
| 主机 | COACH, RTX 4090 |
| 使用的检查点 | `model_1250.pt` — 此前部署的 `alpha_sitstand.onnx`（Hub 上的 `pollen-robotics/microduck-policies` 与 `microduck/policies/` 的 md5 均为 `ae90646…`，权重完全一致） |

```bash
uv run train Mjlab-SitStand-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 10000
```

Gentle sit and rise, seated head control. **已知缺陷：** 坐下时突然头部移动会使机器人向后倾斜；它会保持约30°的坐姿，并且颈部伺服过度加载以保持头部。

## 阶段 2 — 重置 `vfhxgrum` (坐姿摔倒强化)

| | |
|---|---|
| 代码 | commit `77ffadf` ("fix sitstand fall back"), branch `sitstand_no_fall_back` |
| 运行环境 | COACH2, RTX 5090 |
| 起始检查点 | `jngaedcs` @ `model_1250.pt`, 续训（保留迭代计数 1250） |
| 使用的检查点 | **`model_2250.pt`** （在第 2761 次迭代停止训练，第 2250 次的检查点在实机上表现良好） |

```bash
uv run train Mjlab-SitStand-Flat-MicroDuck --env.scene.num-envs 4096 \
  --wandb-run-path pollen-robotics/mjlab_microduck/jngaedcs --wandb-checkpoint-name model_1250.pt \
  --agent.resume True --agent.max_iterations 2250
```

### 续训与 `MICRODUCK_WARM_START=1` 的区别

这是**同一个任务**，应恢复 `common_step_counter`。现有课程（头部范围、域随机化、推扰、动作变化率、起身上限）都从基础运行的 1250 次迭代处继续。新扰动按绝对步数调度，在续训 250 次迭代后开始。`--agent.max_iterations` 是在已加载迭代数上**追加**的次数（追加 2250 会在 3500 结束）。`MICRODUCK_WARM_START=1` 会将课程都重置到阶段 0，即使策略已通过这些阶段，因此该选项用于跨任务初始化。

### 所有更改都在提交 `77ffadf` 中。

根原因，在更改任何内容之前测量（`claude_experiments/sitstand_head_bench.py`，`sitstand_tip_probe.py`）：训练头部命令只会每隔几秒钟重新采样（从不快速），而且从未出现后坐坐姿状态，因此既没有刺激也没有恢复数据。

| 项 | 类型 | 什么 | 课程调度 (迭代) |
|---|---|---|---|
| `seated_head_jerk` (`seated_head_command_jerk`) | 间隔事件，0.3–0.8 秒 | 仅限坐姿环境：头部命令反转（快速摆动）或在实时范围内重新采样（跳跃） | prob 0 → **0.2 @1500** → **0.4 @2000** |
| `seated_tip` (`seated_backward_tip`) | 间隔事件，3–6 秒， p=0.5 | 仅座椅环境：后仰俯踢（-ω_y，±30%滚轮混动） | 0 → (1.0, 2.5) rad/s @1500 → (1.5, 3.25) @2000 → (2.0, 4.0) @2500 |
| `neck_strain_leaned` (`neck_torque_when_tilted`) | 成本，权重 **−0.5** | mean (\|τ_neck\|/0.1)² × sit-blend × backward-lean × tilt ramp 12°→25° | 始终开启（当直立/站立/起立/前倾时为零） |

坐姿已设定，姿态调整完成（α ≥ 0.98），因此没有事件触及站立状态或发生过渡。选择的`model_2250`在0.4的 jerk 阶段和 (1.5, 3.25) rad/s 的角速度结束阶段进行训练； (2.0, 4.0) 阶段从未达到。

### 训练日志

第 1500 次迭代时平均奖励从 140 降到 125，第 2000 次从 131 降到 116。每个阶段增加坐稳的难度，奖励会在该阶段内回升。`neck_strain_leaned` 从第 1500 次后不久的 −0.11 回升到第 1990 次的 −0.013，说明策略停止强行扭动颈部。全程惩罚项均 ≤ 0，没有 `nan_state` 重置。

### 模拟评估 (`claude_experiments/sitstand_fallback_eval.py`，坐姿，128 环境 × 30 期，最终强度的扰动)

| | jngaedcs@1250 (旧) | vfhxgrum@2000 |
|---|---|---|
| 头部仅晃动 — 时间后仰 > 20° | 21% | **3.1%** |
| 仅头部急动，结束时处于倾斜的环境比例 | 32% | **3.1%** |
| 加入踢击扰动后处于后仰的时间占比 | 47% | 21% |
| 颈部在倾斜时延时 \|τ\| | 0.20 Nm | **0.045 Nm** |

第 2000 次迭代时，遭受足以使机器人明显倾倒的强踢后，恢复率仍约为 0。实机上由头部运动引起的问题到第 2250 次迭代已消失。

## 重新生产 / 部署

```bash
uv run scripts/export.py Mjlab-SitStand-Flat-MicroDuck \
  --wandb-run-path pollen-robotics/mjlab_microduck/vfhxgrum --checkpoint 2250 --onnx-file sitstand.onnx
uv run python claude_experiments/sitstand_fallback_eval.py sitstand.onnx [--no-tip]   # before/after battery
```

始终通过`scripts/export.py`导出（ONNX的观测正常化器已内置）。

## 开项

游戏手柄(`padd --max-head`，默认2.5度)，可以发出超出训练头部范围的指令(±1.10颈部/头部俯仰，±1.40偏航，±0.31翻滚)以及大部分超出关节限值的指令。将头部命令限制在`robotd`训练范围内——向关节限位发出的指令本身就是颈部过载的来源。扩大训练范围(偏航至~±2.5，俯仰至~−1.7)是一个单独的操作，稍后重新训练。
