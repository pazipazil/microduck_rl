# Microduck 极速跑步与高难度动作训练

基于 Pollen Robotics 的 Microduck，在 MuJoCo Warp 中用 PPO 训练双足运动策略。项目有两条实验路线：提高平地徒脚冲刺的峰值速度，以及用姿态参考、奖励和课程学习训练有节奏的蹲起、舞步、前滚翻等动作。

## 当前基线

在 RTX 4060 Laptop GPU 上，用 512 个并行环境从平地步态的第 500 次更新权重开始训练直线任务。直线任务运行了 1,500 轮，耗时约 36 分钟。每档评估包含 32 个仿真回合，前 1 秒预热，随后统计 5 秒的身体前向均速。

| 权重 | 前进指令 | 实测前向均速 | 测试未摔倒 | 出现双脚腾空的回合 |
| --- | ---: | ---: | ---: | ---: |
| `model_250.pt` | 0.25 m/s | 0.291 m/s | 32/32 | 0/32 |
| `model_1499.pt` | 1.00 m/s | 0.857 m/s | 32/32 | 29/32 |

表中是仿真**均速**。本项目的标准化峰值基准、节拍舞蹈和其他高难度动作结果待测。上游提供了前滚翻、踢球和倒地起身的任务，可作为动作课程的起点。

## 环境

训练使用支持 CUDA 的 NVIDIA GPU、Python 3.12 和 uv。克隆仓库后，在仓库根目录安装并列出已注册的任务。

```bash
uv sync --locked --python 3.12
uv run --no-sync list-envs
```

首次安装会下载 CUDA 依赖及锁定版本的 BAM 舵机模型。已安装环境可用 `--no-sync` 直接运行。

## 训练与回放

先运行一轮小规模检查，再训练平地步态作为直线任务的初始化。下面的命令假设从零训练平地步态，512 个并行环境可按显存调整。

```bash
uv run --no-sync train Mjlab-Velocity-Flat-MicroDuck \
  --env.scene.num-envs 64 --agent.max-iterations 5 \
  --agent.logger tensorboard --agent.run-name smoke

uv run --no-sync train Mjlab-Velocity-Flat-MicroDuck \
  --env.scene.num-envs 512 --agent.max-iterations 500 \
  --agent.logger tensorboard --agent.run-name walk-seed
```

把 `WALK_CHECKPOINT` 的值换成刚生成的 `model_499.pt` 的实际相对路径。`MICRODUCK_WARM_START=1` 加载权重并从头运行新任务的课程。

```bash
WALK_CHECKPOINT='logs/rsl_rl/velocity/<walk-run>/model_499.pt'

MICRODUCK_WARM_START=1 uv run --no-sync train Mjlab-BasicRun-Flat-MicroDuck \
  --init-checkpoint "$WALK_CHECKPOINT" \
  --env.scene.num-envs 512 --agent.max-iterations 1500 \
  --agent.logger tensorboard --agent.run-name basic-run
```

把 `RUN_DIR` 换成实际输出目录。可在 MuJoCo 回放不同阶段的 checkpoint，也可以在 TensorBoard 查看回合长度、奖励及速度跟踪误差。

```bash
RUN_DIR='logs/rsl_rl/basic_run/<basic-run>'

uv run --no-sync play Mjlab-BasicRun-Flat-MicroDuck \
  --checkpoint-file "$RUN_DIR/model_1499.pt" --num-envs 1 --viewer native

uv run --no-sync tensorboard --logdir "$RUN_DIR"
```

高难度动作可从上游的前滚翻任务开始验证训练流程。

```bash
uv run --no-sync train Mjlab-Roulade-Flat-MicroDuck \
  --env.scene.num-envs 64 --agent.max-iterations 5 \
  --agent.logger tensorboard --agent.run-name roulade-smoke
```

`logs/` 存放本地 checkpoint、TensorBoard 日志和实际训练配置，`params/env.yaml` 和 `params/agent.yaml` 分别记录环境、奖励及 PPO 参数。导出的 ONNX、模型权重和本机编辑器配置由 Git 忽略。

## DuckEMW 同模型对照

`scripts/duckemw_running.py` 使用 DuckEMW 锁定的公开 Playground 提交及该提交锁定的 BAM 舵机库。模型、网格和训练配置会下载至 `data/duckemw/` 并校验 Git 对象哈希。参考模型有 14 个关节，质量为 0.737243 kg，使用原版 XL330 舵机参数。 [DuckEMW 子模块](https://github.com/emwstudio/DuckEMW/tree/main/third_party) · [固定的 Playground 提交](https://github.com/Vottivott/microduck-playground/tree/80b3e8cfaf6fbebd929162cb3fba92e43e79a8a9)

```bash
uv run --no-sync python scripts/duckemw_running.py setup
uv run --no-sync python scripts/duckemw_running.py inspect

uv run --no-sync python scripts/duckemw_running.py train \
  --env.scene.num-envs 64 --agent.max-iterations 5 \
  --agent.logger tensorboard --agent.run-name duckemw-smoke

uv run --no-sync python scripts/duckemw_running.py bench \
  data/duckemw/hannes-12195.pt \
  --speeds 2.2 --num-envs 512 --seed 123
```

在 `bench` 中同时传入参考和待测权重，就会用同一模型、同一指令及随机种子评估。输出中的 `body_peak` 是倾斜低于 45° 时的身体前向瞬时峰值，`peak` 是沿赛道方向的瞬时峰值。训练入口默认采用 DuckEMW 记录中的 2.5 m/s 指令上限、2.6 m/s 推进奖励上限和 750 轮高速课程间隔。

## 实验方向

- **峰值速度**：以同一份跑步 checkpoint 做速度指令采样的对照实验。固定模型、赛道、评估时长与随机种子，逐个比较 checkpoint 的直立瞬时峰值、回合峰值 P99、0.2 秒滑窗峰值、10 秒均速和摔倒率。用固定前向指令评估，记录速度峰值前后的倾斜、足部接触和舵机输出。
- **高难度动作**：从固定节拍的两拍蹲起开始，用躯干高度误差、幅度、拍点偏差和摔倒率验收。再增加点头、重心切换和舞步衔接。前滚翻、踢球和倒地起身可分别用完成率、落地后稳定时间以及任务特定指标评估。

直线跑步的速度课程和奖励配置在 [microduck_basic_run_env_cfg.py](src/mjlab_microduck/tasks/microduck_basic_run_env_cfg.py)。共享观测、舵机与平地步态配置在 [microduck_velocity_env_cfg.py](src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py)。自定义奖励和课程函数在 [mdp.py](src/mjlab_microduck/tasks/mdp.py)，新任务通过 [tasks/__init__.py](src/mjlab_microduck/tasks/__init__.py) 注册。

## 来源与许可

基础训练环境和模型来自 Pollen Robotics。冲刺奖励、评估和动作设计参考以下项目。 [Microduck 上游](https://github.com/pollen-robotics/microduck_rl) · [RL_duck](https://github.com/Xbotics-Embodied-AI-club/RL_duck) · [DuckEMW](https://github.com/emwstudio/DuckEMW) · [Microduck Playground](https://github.com/Vottivott/microduck-playground)

代码沿用 Apache 2.0。Pollen Robotics 的 STL 网格沿用 CC BY-NC-SA 4.0。 [代码许可证](LICENSE) · [模型许可证和署名](LICENSE-MODELS.md)
