# Swizzle头控制（Y按钮）——设计

**日期:** 2026-07-27
**分支:** `new_pre_alpha_rollers`
**触碰的任务:** `Mjlab-Velocity-Swizzle-MicroDuck` (`microduck_velocity_swizzle_env_cfg.py`)

## 目标

让操作员在轮滑时移动鸭子的头部到不同的姿态（Y按钮），**而不会在头部移动时导致葫芦步散架**。头部姿态是指物理头部/颈部关节（上下左右看）——与`heading_tracking`（身体的行进方向，未改变）无关。

当前的葫芦步策略如果头部移动作为外部偏移量（它不会补偿CoM偏移），就会翻倒，因此头部必须**策略管理**：策略产生头部姿态并保持平衡。这与`--new-cmd-obs`模式下的行走策略匹配——头部是一个注入到观察中的命令，策略产生姿态（没有外部的“双加”）。

## 方法（选择：A — 通过观察命令管理头部策略）

将已经在`microduck_velocity_env_cfg.py`中存在的头部命令机制移植到葫芦步环境：将一个真实的头部姿态命令喂入（目前填充为零的）`head_command`观察槽，奖励头部跟踪该命令，并通过课程调度逐步引入，以避免干扰葫芦步。

没有外部偏移选项（之前已拒绝：如果头部移动而不由策略补偿，葫芦步不会保持直立）。

## 改变（全部在`make_microduck_velocity_swizzle_env_cfg`)

1. 头朝向命令项。添加 `cfg.commands["head_pose"] = UniformPoseCommandCfg(...)`，从速度环境复制：4D `[neck_pitch, head_pitch, head_yaw, head_roll]` 偏差值相对于默认值，`resampling_time_range = (2.0, 5.0)`，关节级范围（头部滚转更紧，匹配机械范围较小）。
2. **使用实际的 `head_command` 观测。** 在 actor 和 critic 中，将当前由 `zero_command_padding(dim=4)` 填零的头部槽位换成实际的指令观测 `func=<head command obs>, params={"command_name": "head_pose"}`。保持 61 维布局，`body_command` 继续填零，本任务没有躯干姿态控制。
3. **`head_pose_tracking` 奖励。** 添加 `cfg.rewards["head_pose_tracking"]` (`microduck_mdp.head_pose_tracking`, `command_name="head_pose"`, `std=0.5`)，初始权重 0 (课程调度渐进式)。
4. **在训练后期启用课程。** `reward_weight` 课程将 `head_pose_tracking` 的权重由 0 提高至 **4.0**。保持为 0，直到约 **1500 次迭代**、葫芦步已稳定，再用约 1000 次迭代逐步增大，引入方式与 velstand 的躯干姿态相同。同时逐步扩大头部姿态指令范围，从很小的头部位移开始，在同一时间段内扩展到全范围。先学稳葫芦步，再学较大幅度的头部动作。具体数值可调。
5. 重置颈部惩罚（要求）。当前的环境有 `neck_joint_pos_l2`，它会拉紧颈部/头部关节朝向 HOME——它会与 `head_pose_tracking`（它会拉它们到指令）作对，这样头部就永远不会移动。排除头部姿态关节从 `neck_joint_pos_l2`（或者删除它），模仿速度环境的处理方式（它的评论是：保持它们在两者“都会拉它们到 HOME，而头部姿态跟踪会拉它们到指令”）。保持 `neck_action_rate_l2`（平滑性，无冲突）。

其他部分（swizzle、反向移动、航向课程、DR、观察布局、命令）保持不变。需要重新训练swizzle任务。

## 运行时

无运行时代码变更。`microduck_runtime` **Y键** 已经驱动 `head_command` 观察槽（新命令观察模式将头偏移作为命令注入，即“不要重复添加”）。一旦重新训练了带有头控制的 swizzle 策略，它就会响应 Y 键。部署标志保持不变（`--roller --new-cmd-obs ...`）。

## 测试 / 验证

- 冒烟测试：`uv run train Mjlab-Velocity-Swizzle-MicroDuck --env.scene.num-envs 16
  --agent.max-iterations 2` runs; `head_pose_tracking` 出现在奖励日志中；`head_pose` 命令和真实的 `head_command` 观察构建没有错误。
- 真实运行：`head_pose_tracking` 在课程调度启动后上升；swizzle 保持稳定（当头课程开始时，跌落率不会激增）。在查看器/机器人上：移动头命令会移动头，轮滑保持滑行。

## 调参旋钮

- 头部在课程调度启动时干扰 swizzle → 向后推迟课程调度启动时间，或者更缓慢地扩大头部范围。
- 头部跟随不佳 → 提高 `head_pose_tracking` 目标权重，或者检查颈部惩罚是否仍在与之对抗。
- 头部太抖动 → 保持或提高 `neck_action_rate_l2`。
