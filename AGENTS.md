# AGENTS.md

Microduck 是一款约重 800 g、身高约 25 cm 的双足机器人，配备 14 个 Dynamixel XL330 舵机。此仓库基于 [mjlab](https://github.com/mujocolab/mjlab)（MuJoCo Warp）和 PPO（rsl_rl）构建强化学习环境。策略以 50 Hz 的控制频率训练并导出为 ONNX，由 `pollen-robotics/microduck` 仓库中的运行时部署到实机。以下约定服务于仿真到实机的迁移，帮助避免策略在仿真中可用却在实机上失效。

## 指令

```bash
uv run list-envs                                    # live task registry
uv run train <TASK_ID> --env.scene.num-envs 4096    # train (add --hf-jobs for Hugging Face Jobs)
uv run train <TASK_ID> --env.scene.num-envs 64 --agent.max_iterations 5   # SMOKE TEST — always run first
uv run play <TASK_ID> --wandb-run-path <entity/project/run_id>
uv run scripts/export.py <TASK_ID> --wandb-run-path <...>   # → ONNX (bakes obs normalizer — mandatory path)
uv run publish --task <TASK_ID> --wandb-run-path <...> --checkpoint N --repo <user>/microduck-<name> --kind episodic --duration-s 4.0
                                                    # → HF Hub repo (policy.onnx + schema-2 manifest.json + README) the daemon loads via `robotctl policy add`
                                    #   add --share-training to also bundle the training checkpoint (opt-in, see below)
uv run share-training --wandb-run-path <...> --checkpoint N [--onnx hf://<policy-repo>/<file>.onnx]
                                    # → training bundle (full .pt + provenance + teachers) in <owner>/microduck-training
uv run train <TASK_ID> --init-checkpoint hf://<owner>/microduck-training/bundles/<exp>/<run>_<iter>
                                    # resume from a bundle (MICRODUCK_WARM_START=1 to warm-start another task)
uv run scripts/infer_policy.py --walking out.onnx   # CPU MuJoCo deployment rehearsal (BAM M6 actuators + command delay as in training; --no-bam = XML PD;
                                    #   --plastic-gears for policies trained with MICRODUCK_PLASTIC_GEARS=1)
                                    #   macOS: `uv run mjpython scripts/infer_policy.py ...` (the viewer needs mjpython).
                                    #   A 61->14 policy on a model with a `mouth` joint drives the 14 others;
                                    #   the mouth holds --mouth (rad, default 0.0). Action size read from the ONNX.
MICRODUCK_PLASTIC_GEARS=1 uv run train <TASK_ID> ...   # opt-out: plastic-gear XL330 on all 14 joints (default = 5 metal-gear joints, see Invariants)
uv run --with pytest pytest tests/
```

先在 64 个环境中训练 5 次迭代，几分钟内就能发现约 95% 的配置错误。长时间训练前务必先做这项冒烟测试。

## 仓库映射

- `src/mjlab_microduck/tasks/mdp.py` — 所有自定义MDP功能（奖励、事件、观察、命令、课程调度）。在此处添加新功能，按任务分组。
- `src/mjlab_microduck/tasks/microduck_*_env_cfg.py` — 一个配置模块对应一个任务家族。`microduck_velocity_env_cfg.py` 是主要的行走配方，同时也是其他环境构建或镜像的基础（机器人、驱动器、观察器、命令）。
- `src/mjlab_microduck/tasks/__init__.py` — 任务注册（基础 + `-Backlash-` 变体）。
- `src/mjlab_microduck/tasks/backlash.py` — 包裹任何环境配置为其反作用孪生。
- `src/mjlab_microduck/robot/microduck_constants.py` — 机器人配置，HOME 坐标系，BAM 执行器配置。
- `src/mjlab_microduck/robot/microduck/` — 从 Onshape 导出的 MJCF（使用 onshape-to-robot，每个模型对应一个 `config_mjcf_*.json`）、场景和 `add_backlash.py`。**2026-12 在 `mjcf-final-export` 分支基于最终量产 CAD 重建**，共 15 个关节，含 `mouth`，见下文“导出 MJCF”。Onshape 只导出两个模型：`robot_allcollisions.xml` 和 `robot_allcollisions_rollers.xml`（独立轮滑鞋装配体，含 roller_blade 和 4 个被动轮 `passive_{L,R}{F,R}_wheel`，均沿 +y 旋转。右后轮的配合关系导出为 −y，由配置中的 sed 翻转）。`derive_variant.py` 生成其余模型和场景
  从他们那里获取并验证它们（相同的物理属性，精确的碰撞集，rollers == 脚之外的所有碰撞）：`walk`（鞋底；腿和动力支撑的自碰撞），`groundcontact`（鞋底、电池、髋部、腿、头壳、下巴：2026-09集），`groundcontact_rollers`（用轮胎代替鞋底），以及`_backlash`双胞胎（`add_backlash.py`，2°，包括嘴巴中的每个伺服；轮子未改动）。绝不要手动编辑生成的文件。在`allcollisions`中，暴露的所有部分都会发生碰撞；XL330壳体（网格`xl330_pg` / `xl330_mg`）由`*_servo_collision`命名，由`name_servo_collision_geoms` → VelStand的
  伺服-冲击传感器。
- `src/mjlab_microduck/actuator/friction_dr_bam.py` — BAM执行器 + 摩擦DR + 轴承编码器 + 逐关节伺服模型。
- `src/mjlab_microduck/bam_servos.py` — per-joint BAM模型（金属/塑料齿轮），无需点焊，因此`infer_policy.py`共享它。
- `src/mjlab_microduck/export.py` — ONNX导出（包含规范化功能）；`scripts/export.py` 包裹它。
- `src/mjlab_microduck/publish/` — `uv run publish` 生成 schema 2 清单，检查 ONNX 张量形状、运行冒烟测试，再上传到 Hub。`training.py` 对应 `uv run share-training`，用于发布训练包。
- `src/mjlab_microduck/checkpoints.py` — 检查点规格（`hf://...` 训练包或本地路径）和 `--init-checkpoint` 训练选项，供训练、导出和蒸馏教师使用。接口约定见 `microduck` 仓库的 `docs/policy-manifest.md`。可以发布恒定指令的单次动作或持续运行策略，其中包含阶段和姿态标志。
- `scripts/` — 出口包装器，推断，sim2real 比较，wandb 辅助工具。
- `tests/` — cfg不变性和MDP回归测试（仅需CPU，无需GPU）。

## MJCF导出（Onshape → MuJoCo）——流程

该模型即是仿真到真机迁移的合同：在任何其他操作接触它们之前，都会验证这些导出模型是否与之前的模型相符。

- **Export**: 用户在 Onshape 中运行官方的 onshape-to-robot 应用（使用 repo 配置 `config_mjcf_<variant>.json`；该应用忽略 `additional_xml` 和 `post_import_commands`)，并将 zip 文件（包含 robot.pkl 和原始网格）交予他人。然后在本地，使用一个 scratch 复制，其中包含 robot.pkl、原始 `assets/`、配置（复制到 `config.json`) 和 `additional_xml` 文件：`PATH="/opt/homebrew/opt/gnu-sed/libexec/gnubin:$PATH" uvx --from onshape-to-robot --with pymeshlab onshape-to-robot --convert .`（post_import_commands 是 GNU sed；macOS 需要 `brew install gnu-sed`)。
  复制 `robot_<variant>.xml` + `assets/` 到 `microduck/`; 删除该应用的 `scene.xml` / `robot.pkl`. 保留 zip: `--convert` 需要 RAW 网格。两个导出共享大部分网格; 保留一个副本(全碰撞的那个)并添加仅限轮滑的特定网格(它们在两个 Onshape 组件之间通过浮点噪声有所不同)。
- **应用会把 `ignore` 规则写入 robot.pkl。** 修改 `ignore` 后需要重新从应用导出，因为 `--convert` 不会重新应用规则。规则按 Onshape 实例名匹配，名称转小写后去掉最后的 `<n>`，使用 fnmatch，可用 `?` 匹配分隔符，如 `shaft?sleeve*`。规则无法单独匹配重复零件的某个实例（例如某一个舵机），也不按 XML 名匹配。被忽略的零件保留质量和惯量。
- Mass: 每个部分都有一个加权的 Onshape 质量重置；Onshape-to-机器人读取重置（已在左侧壳体上验证：质量、质心和惯性精确）。一个带有质量 0 的部分意味着 Onshape 未为它返回质量（2026-12：演讲者有重置但没有材料）。始终比较导出的总质量 / 质心 / 惯性与 Onshape 组件的 Mass 属性。
- Joint signs: 一个新生成的CAD文档一旦导出，每个关节轴都会反转；通过在Onshape mate连接器上添加`_inv`后缀来解决。始终与之前的模型（以及daemon：嘴巴−5°闭合，+30°张开）比较关节轴和范围。
- 碰撞计算开销。MuJoCo将网格视为凸包。`additional.xml`将凸包限定在64个顶点（`<mesh maxhullvert="64"/>`：CPU 单步耗时 51 → 37 µs，中位数凸包误差0.25 mm，最大误差1.7 mm）。位于另一相同体凸包内部的部分被禁用（`ignore: collision`），内部部分完全被忽略。
- **虚假自接触。** 下颌、neck_pitch 支架等 U 形零件的凸包可能包住相邻零件，形成持续的虚假接触。让机器人悬空，在每一关键帧测量嘴部处于 −5/0/+30° 时的接触。只排除在所有姿态下都接触的零件对，详见 `allcollisions_contacts.xml`。
- 安装了一个重新导出的模型（无论是哪个模型）：`uv run python src/mjlab_microduck/robot/microduck/derive_variant.py` 会重新生成行走 / 地面接触 / 轮滑 / 反弹模型和场景（关键帧来自 `scene_allcollisions.xml`）；部分名称匹配不到的部分是一个错误（旧的地面接触配置会忽略命名错误的部分）。
- 安装重新出口前的检查：zip配置 == repo配置；物理参数（身体质量、惯性、关节轴/范围/位置、站点）与前一个模型相同，除了人为更改的部分；每个sed都生效（主干z、脚几何名称、动力支持、头摄像头、ToF平行于头摄像头）；碰撞/可见部分列表如预期；没有永久的自接触；CPU步进时间与之前相比。

## 不要破坏这些不变量

- **所有策略的 actor 共享 65 维观测布局**，运行时可热切换。基础本体感知占 51 维（15 个关节）
  + 13D命令块`[twist(3), head_pose(4), body_pose(6)]` + 口哨命令(1, 最后)的顺序 → 15动作。每个索引都在`src/mjlab_microduck/layout.py`; 引入它，永远不要写原始观测关节索引。一个不使用命令槽位零填充它的环境（保持观测术语，采样小范围）——永远不要删除一个槽位。每个环境在它的主体命令项之后调用`microduck_mdp.add_mouth_command(cfg)`（测试/测试口哨布局.py检查所有注册的任务）。
- 嘴巴是一个策略关节（自从2026-12）。运行时将嘴巴的目标写入嘴巴命令槽中（说话、情绪）；策略使嘴巴移动（`mouth_tracking`奖励、快速重采样）同时保持平衡。IDLE嘴巴命令是关闭的（−5°，守护进程的“没有人驱动嘴巴”），而不是HOME（0）：设计上它挤压嘴巴所持有的内容。每个环境、特技和地面拾取都与一个活的嘴巴命令一起训练，守护进程也会将技能提供给活的命令。遗留策略（61D → 14，在2026-12之前）仍然存在于机器人上。
  通过网络的形状将这两家人区分开来，并且将嘴巴本身保持在一个遗留的设置下；`infer_policy.py` 也是如此。
- 布局有一个名称和一个模型API。每一份导出都会写入 ONNX 标注 `layout = layout.LAYOUT_NAME` ("mouth-v1")；代理拒绝那些名称它不认识的网络（未标记的则是根据宽度判断的）。将输入或输出的含义在相同宽度上进行更改（关节顺序、嘴巴范围/家、填充槽被利用） → 在这里更改名称，并在代理中更改 `Family::layout`。`publish` 表明式声明 `model_api` 3 用于 65 → 15 (1 用于遗留 61 → 14)，所以预先嘴巴的代理说“先更新代理”。
- **旧检查点可自动加载到 65 维环境**（mdp.py Patch 6，`legacy_ckpt.py`）。逐项映射 actor 和 critic 的观测输入，将嘴部输入的权重清零并采用中性的归一化参数，嘴部动作的输出行和 Adam 矩同样置零。加载时通过数值验证确保函数等价。旧行为克隆教师（distill.py）以同样方式扩展，且 BC 损失跳过嘴部动作（`exclude_mouth`）。加入嘴部关节前的运行仍可续训或用于热启动。
- 关节布局 (15 servos = actuator order = action order, `layout.py`): 0–4 左腿 (髋Yaw、髋Roll、髋Pitch、膝、踝关节)，5–8 颈部/头部 (颈部Pitch、头部Pitch、头部Yaw、头部Roll)，9 嘴部，10–14 右腿。`_servo_joint_ids` 拒绝一个伺服关节与 `layout.JOINT_NAMES` 不同的模型。在轮滑/背隙模型上，被动关节交错排列——永远不要在mdp函数中硬编码关节索引；在mdp.py中使用 `_servo_joint_ids` / `_servo_joint_pos` 辅助函数（在纯模型上为恒等函数，在其他地方则正确使用），并且匹配“腿部”的正则表达式必须排除`mouth$`以及颈部/头部。
- 未被驱动的关节都命名为`passive_*`（轮子，背隙铰链）。每个执行器/观察者/奖励选择器都使用`^(?!passive_).*`——在添加关节时保持前缀约定，并且新的`passive_`正则表达式不得意外匹配背隙关节（`^passive_.*wheel`，而不是`^passive_.*`）。
- 执行器是BAM（电压控制的XL330型号，由执行器计算摩擦力）。两个后果：任何独立环境配置必须注册`expand_bam_friction_fields`启动事件，关节摩擦DR必须缩放执行器的`friction_scale` — `dof_frictionloss`在BAM中被归零，因此随机化它是一个无声的操作。
- **逐关节配置舵机，共用一个执行器组。** `per_joint_motors` 为 `METAL_GEAR_JOINTS_EXPR`（髋俯仰、膝和颈俯仰）配置金属齿轮 XL330（`xl330m288t-MG`，V4 固件的供电电流上限为 1 A），其余使用塑料齿轮 `xl330`。拆成两个 BAM 执行器组会独立采样电池电压及其压降，相当于使用两块电池。运行时 BAM 参数为 `(J,)` 张量或数组，禁止原地修改。BAM 自身的 `compute_frictions` 曾因此让 CPU 路径中的摩擦逐步增大。
- **默认使用混合齿轮配置，可通过环境变量切换到全塑料齿轮。** 量产机器人恰有 5 个关节使用金属齿轮 XL330-M288-T，即左右 `hip_pitch`、左右 `knee` 和 `neck_pitch`，其余 9 个使用塑料齿轮。所有任务默认采用这一配置。设置 `MICRODUCK_PLASTIC_GEARS=1`（也接受 `true` 或 `yes`）会使 14 个关节均使用塑料齿轮 `xl330`，重现引入金属齿轮模型前的配置。按金属齿轮配置训练的策略也能在全塑料齿轮机器人上运行，此开关主要用于 A/B 对照以及复现或续训旧运行。
  机械和脚gun：
  - 标志位于`robot/microduck_constants.py` (`PLASTIC_GEARS`，`METAL_GEAR_PER_JOINT_MOTORS`)，在导入时仅读取一次，因此将其设置在命令的环境变量中，而不是通过新手CLI参数或在过程中。被`tests/test_gear_models.py`锁定（出于这个原因，每个案例使用subprocess）。
  - `--hf-jobs` 会将其转发给任务 (`hf_jobs.py`，比如 `MICRODUCK_WARM_START`)。任何新的启动器（脚本、扫掠）也必须将其转发，否则远程运行将默默地训练金属齿轮。
  - 它不会存储在检查点中。不使用运行到金属齿轮所需的变量开关来恢复/预热`--init-checkpoint`或塑料齿轮的训练运行。该运行的环境配置（Wandb配置）记录了它是哪种类型：执行器`per_joint_motors`为空 = 塑料，正则表达式/`xl330m288t-MG`对 = 金属。
  - `play` 也跟随了该变量（仅模拟动力学；ONNX 不受影响）。`scripts/infer_policy.py` 不读取它：在`--plastic-gears`处传递该变量。`infer_policy.BAM_PER_JOINT_MOTORS` 必须等于`METAL_GEAR_PER_JOINT_MOTORS`（在`tests/test_infer_policy_bam.py`测试锁定）。
  - 如果生产伺服混合发生变化，编辑`METAL_GEAR_JOINTS_EXPR`和`BAM_PER_JOINT_MOTORS`在`infer_policy.py`，并更新5关节测试。
- **观测归一化已启用** → 观测归一化必须嵌入到ONNX中。`scripts/export.py` 进行了这项工作；模拟中玩可以隐藏这个bug（它会无论如何应用归一化），所以永远不要手动转换检查点。
- 策略是未过滤的（训练中无动作低通滤波）。不要在没有匹配的运行时标志和转移测试的情况下添加EMA过滤——训练时使用而部署时不使用（无论是哪种方向）都会破坏转移。
- **域随机化不得跨重置累积。** mjlab 1.3.0 的 `dr.*` 在 `operation="add"/"scale"` 时会重新读取编译时默认值。自定义域随机化函数也必须先恢复默认值再应用扰动。质心随机化曾因累积效应持续数月降低所有长时间训练的效果。
- 如果一个观测值被重映射到传感器视图（ backlash 编码器、偏置），那么针对同一量度的任何跟踪奖励都必须测量相同的视图——否则策略因纠正其所见而受到惩罚。
- `-Backlash-` 任务变体必须与其基础任务的机器人模型（行走 / 地面接触 / 轮滑）一致，以便比较反向间隙时不会混淆。

## 创建新环境的流程

1. **选最接近的现有任务作为模板。** 移动任务参考速度跟踪配置，结束于指定姿态的单次动作参考起身任务，受指令控制的双状态动作参考坐站任务，动态动作参考前滚翻任务。前滚翻配置的模块文档记录了 5 轮实验的经验。基于 `make_microduck_velocity*_env_cfg` 构建，可以沿用域随机化、观测、噪声和延迟。若直接使用 mjlab 的基础模板，须移植整套域随机化、观测噪声和 NaN 防护。可以在速度任务中查找 Critic 的 `_safe` 观测项、带 `sensor_names` 的 `nan_state` 终止条件、`expand_bam_friction_fields`、编码器偏差和 IMU 安装偏差。
2. **先在仿真中验证物理假设。**
   - 目标姿态或静止姿态必须是稳定平衡。给初始状态加噪声，保持目标控制量 3 秒，检查倾角和高度。只看高度会把倒地的状态误判为稳定。
   - 在当前机器人模型中实测目标高度，例如记录站立策略下的躯干 z 坐标。每次模型改版都要重新测量。曾有一次 `STAND_Z` 偏离 5 mm，使目标无法达到。
3. 把 `ENABLE_*` 开关和调参常量放在配置文件顶部。环境工厂采用 `make_..._env_cfg(play: bool, rough: bool)`。在 `tasks/__init__.py` 中注册任务，适用时加入 `_BACKLASH_TASKS`。使用独立的 `RslRl...RunnerCfg` 和 `experiment_name`。镜像对称损失默认关闭，非对称任务应保持关闭。`symmetry.py` 中定义了 61 维布局的镜像表。
4. 参考 `tests/test_*_cfg.py` 编写配置测试。在实际模型中检查关节索引、奖惩权重的符号以及门控条件是否按预期打开和关闭。这些测试可在 CPU 上执行。
5. **先用 64 个环境跑 5 轮验证。** 检查环境能否构建、步进有无 NaN、观测是否为 61 维、各项奖励能否计算，以及 ONNX 能否导出。
6. 启动训练并查看下文所述日志。通常要迭代 2–5 次，修正策略利用奖励漏洞的问题。

## 奖励设计

- **先确认惩罚函数的符号。** 符号设错曾影响 4 个环境。 mjlab 的基础代价函数返回 ≥ 0，配负权重。Microduck 部分惩罚函数（如返回 ≤ 0 的 `*_penalty` 和 `*_l1`）需要配正权重。双重取负会奖励违规行为，例如用臀部跳跃或猛坐。每轮检查 W&B 上的 `Episode_Reward/<penalty>`，惩罚项必须 ≤ 0。
- 策略会利用任何未约束的自由度。例如前滚翻可能变成甩动身体或侧肩翻滚，起身可能变成用头支撑。用支撑接触、朝向轴条件和状态锁存明确动作成立的条件。
- 给达到目标的奖励限制增长速率。提前到达后若每步继续得分，策略可能通过猛烈动作抢分。受指令控制的转换动作可以跟踪匀速变化的内部目标，提前超过目标时不给分。单纯的超速惩罚累积代价有限，可能压不住抢分收益。
- 避免仅因机器人处在倒地或过低等状态就给予持续正奖励。可采用势函数塑形，按进度变化计分，例如 `Δcos(tilt)`。抬升有分，保持不动得零分。对于静止任务，检查仰面、俯卧、侧躺等稳定倒地姿态是否仍能拿到大部分正奖励。
- 以指定姿态结束的单次任务，可从 `t=0` 使用固定终点，结合关节和高度的高斯奖励及 L1 项、`|a_z|` 冲击惩罚和两层直立约束。使用较宽的容差，让策略自行寻找路径。逐帧或途经点目标可能让策略停在中间姿态。
- 动态动作需要躯干角速度、角动量和姿态变化，因此这些限制应较轻。动作变化率和关节扭矩变化率能抑制抖动，可从接近 0 的权重开始，在动作学会后再加强。谨慎伸取物体等慢动作可以使用更强的平滑约束。
- 移植正则项时比较它在奖励总量中的占比。PPO 使用相对优势，同样的动作变化率权重，在正向任务奖励总量为原来的 4 倍时，相对影响约降至原来的四分之一。
- 高斯跟踪项的标准差应接近仍需关注的误差。收紧之前先判断误差能否被策略消除。头部约占机体质量的 38%，行走时会摆动。过紧的瞬时头部跟踪曾让策略选择站着不动。可对 1 秒的指数移动平均使用 L1 惩罚，以衡量持续偏差并让周期摆动相抵。
- 若加法奖励允许通过折中姿态拿到各项约 80% 的分数，可用高斯项的乘积。任何一项太差都会拉低总分。容差仍须足够宽，使当前策略能得到可辨识的奖励信号。
- 若关节长期停在硬限位，针对相应关节的实际位置 `qpos` 加接近限位的惩罚。默认的 `dof_pos_limits` 只在活动范围末端约 7.5% 触发。控制范围刻意留宽，因为低比例增益舵机需要超调指令。

## 指令、观测与未激活的权重

- 每个指令槽从第 0 步起保留一个小的非零采样范围，即使该项奖励权重为 0。这让对应的输入权重能在后续课程中发挥作用。
- 通过 `zero_command_prob` 一类机制显式采样全零指令。均匀采样几乎不会产生全零指令，而这正是部署时的待机输入。
- 给罕见但重要的指令单独分配样本。例如通过 `rel_turn_in_place_envs` 专门采样原地转向。各维独立均匀采样时，转向样本约占 2%，不足以学会这个行为。

## 课程调度

- 课程使用环境步数 `iteration × 24`，其中 `NUM_STEPS_PER_ENV = 24`。
- 用 `microduck_mdp.reward_weight` 管理权重调度，为指令及事件范围使用专门的课程函数。`mdp.reward_weight` 按阶段跳变，要把渐变拆成多个阶段。
- 通过对应的管理器修改项配置，例如 `env.event_manager.get_term_cfg(...)`。管理器初始化时会深拷贝配置，直接写入 `env.cfg` 中的 `env.cfg.events[...]` 不会影响实际使用的配置。强制设置出生状态的评估脚本也适用这一点。
- 准备升档时检查策略实际掌握了什么。当前阶段稳定后再提高出生状态难度，动作出现后再引入额外代价。若 W&B 指标刚好在课程边界跳降，可延长当前阶段或推迟新难度。
- 逆向课程可让部分回合从动作中段甚至接近完成的位置开始。它为当前策略补充后半程数据，适合解决策略学会起手却一直做不完整的问题。

## 训练操作及读取一次运行

- 在 wandb 项目 `mjlab_microduck`; 在 `logs/<experiment_name>/`; 重训练与 `--agent.load-checkpoint model_XXXX.pt --agent.resume True`.
- Warm start ≠ resume. mjlab的runner在检查点中存储`common_step_counter`并在加载时恢复它（包括迭代），因此加载另一个任务的检查点会跳过基于步骤的课程表，使其在迭代1达到最终阶段。在重新启动时，前缀`MICRODUCK_WARM_START=1`（mdp.py补丁5，转发到HF任务）以在0时同时重启，并保持权重/归一化器/优化器。此外，将源任务继承的课程表合并到目标配置的最终阶段（见velstand中的`_collapse_curricula_to_final`)——加载的策略是在这些条件下训练的。只有跨任务进行热启动。
  兼容的归一化器（标准专家的 twist std 是 0.005：从它那里从未启动行走环境）。
- 已部署策略的来源记录。自 2026-10-27 起，ONNX 导出文件在元数据中记录 `run_path`、`task_id`、`checkpoint` 和 `checkpoint_sha256`。较早的 Hub 文件只有 `run_path=None`。`pollen-robotics/microduck-training` 的训练包会在各自的 `bundle.json` 的 `onnx[]` 中记录来源，通过 sha256 匹配。对于尚未打包的 ONNX，可用 `scripts/find_onnx_source.py` 精确比对 wandb 检查点权重来查找训练运行（2026-09：行走 = 441tzs6d@3750，站立 = 69u48n8l@9750。Hub velstand v7 = v9（当前）= j4i6yoq2@1250，见 `docs/velstand_policy.md`，sitstand 见 `docs/sitstand_policy.md`）。
- 观察每轮迭代：平均奖励上升且回合长度符合任务需求；每项罚分 ≤ 0；主要任务项实际上在增长（总奖励可以仅靠正则化项提升，而技巧从未发生）。`Episode_Reward/<term>`记录加权值——权重为 0 的项值为 0，与行为无关，因此应参照权重安排。
- Budgets: 简单的 episodic 技巧 ≈ 1000 次迭代在 4096 环境上；步态和课程密集型恢复需要 4000 到 6000 次迭代。
- 在进行理论之前测量。当训练运行“失败”时，先在实际检查点上进行无头评估（按类型启动的电池、最终状态集群、角速率模式），然后再更改奖励：过去的“失败”实际上是早期的检查点，一个成功的标准将一个行为集群一分为二，以及一个支付上限与测量的物理相抗衡。模拟指标可以通过得过，而视频却可能失败——观看视频并检查哪个几何体或轴线触碰。
- 报告实际的滚动结果（“滚动但撞头1在3”），而不是“它有效”。用户决定何时足够好。

## 分享训练检查点（训练包）

完整参考：`docs/training_checkpoints.md`。代理必须遵循的规则：

- 始终选择加入。除非用户在本次会话中请求，否则不要上传检查点（或翻公开源代码仓库）。`publish`不会分享任何额外信息，除非`--share-training`；`share-training`不会创建私有仓库，除非`--public`。
- **策略（ONNX）仓库禁止存放 `.pt` 文件。** 训练包存放在独立仓库，
  `<owner>/microduck-training`, one folder per `bundles/<experiment>/<run>_<iter>/`.
- 当策略在 Hub 上更新（通过 `publish`，或者手动在 `pollen-robotics/microduck-policies`）并且用户希望共享检查点时：在 `share-training` 上运行与 `--onnx <the deployed file>` 完全相同的检查点。它拒绝记录权重不完全匹配的 ONNX 模型——如果它拒绝，那么出处是错误的；找到正确的检查点 `scripts/find_onnx_source.py`，不要降低 `--onnx` 以使其通过。像设置策略一样标记检查点 `--tag velstand-v9`。
- 教师会自动跟随而来（从运行自身的`bc_cfg`读取），因此一个轮滑捆绑是可以进行训练而无需访问 wandb 的。不要手动上传教师。
- bundles是不可变的（按run和迭代键；具有相同ID的不同检查点被拒绝）。只有`onnx`记录会合并到现有的bundle中。
- 加载中：`--init-checkpoint <spec>` 替换 `--agent.resume` + `--wandb-run-path`（两者都是错误）；它会重新开始（课程调度继续）。跨任务是热启动：使用前缀 `MICRODUCK_WARM_START=1`（参见上方的“热启动 ≠ 重新开始”）。先查看捆绑包的 `code.commit`（+ `uncommitted.diff`)。
- 使用 `share-training` 的 `--checkpoint-file`（不使用 wandb）时，以当前检出的 HEAD 记录来源，并拒绝包含未提交改动的工作区。分享前先提交并推送。

## 仿真到真机迁移脚本（耗费真实调试数周）

- 一个全新的`uv sync`是真实情况（HF Jobs run one）：仅通过手动安装本地包才能工作的任何内容在远程环境中都将无法运行。保持`pyproject.toml`诚实。
- **Wheel 按架构区分。** 在 Linux `aarch64`（DGX Spark / GB10）上，PyPI 的 torch wheel 只支持 CPU（`2.9.1+cpu`、`torch.version.cuda is None`），所以 `torch.cuda.device_count() == 0`，mjlab 的 `select_gpus()` 会访问空列表，在第 0 次迭代前报 `IndexError`。`[tool.uv.sources]` 只在 `aarch64` 上让 torch 使用 cu129 索引（与 warp 自带的 CUDA 工具包匹配，x86_64 和 HF Jobs 仍用 PyPI）。`tests/test_aarch64_cuda_torch.py` 检查两个容易被忽略的问题。torch 必须保持为直接依赖（uv 只对直接依赖应用 `[tool.uv.sources]`，删除
  冗余的`torch==`针使得路由无操作，该针必须保持`==`，因为CUDA索引包含比PyPI更新的构建版本（一个`>=`静默地将torch从2.9.1拖到了2.13.0）。
- Physics-aligned limits: 一个25 cm机器人以3.5–5.5 rad/s自然翻滚——不要通过限制来强加人类尺度的速度直觉，而是对冲击和摇晃（|a_z|，动作速率，支撑门）施加反暴力压力，而不是对旋转速度。
- IMU DR是零中心化的——它训练对偏移量的容忍度，而CANNOT补偿系统性的安装偏差（那是运行时校准）。
- BAM 命令延迟是策略的世界的一部分。训练延迟目标位置3–6 PHYSICS 步（15–30 ms，`delay_min_lag`/`delay_max_lag`）。没有它，velstand 在 CPU 复习中会保持静止（对于0.2 m/s 的命令是0.00 m/s）；有了它，它可以匹配战鼓基准。`infer_policy.py` 默认应用它（`BamCommandDelay`，测试锁定在训练配置中）；它的`--delay`是另一回事（策略动作，在20 ms 策略步骤中）。
- 在部署过程中，可以热插拔 ONNX 策略（行走/站立/特技）与共享观测合同——在触碰机器人之前在 `scripts/infer_policy.py` 中预演，使用正确的命令槽写入（一个姿势标志位于 twist vx 槽中；喂入全零意味着“站立”，看起来是“策略忽略按钮”）。
