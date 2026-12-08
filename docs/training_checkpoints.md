# 在 Hub 上的训练检查点 (训练包)

可部署的策略是其自己的 ONNX 文件存储在 Hub 存储库中(`uv run publish`，或手工编纂的`pollen-robotics/microduck-policies`集合)。这些可以运行，但不会进一步训练：ONNX 没有价值网络、优化器或课程调度状态。一个“训练包”是完整的 rsl_rl 检查点加上所有需要来复现或继续训练的组件，存储在单独的存储库中，以保持 ONNX 存储库的小型化。

分享是“自愿”的：除非你运行`share-training`或传递`--share-training`到`publish`，否则不会上传任何内容。除非你指定`--public`，否则包存储库是私有的。

## 结构

每个所有者一个存储库，默认为`<owner>/microduck-training`(Pollen: `pollen-robotics/microduck-training`)：

```
README.md                                   index of every bundle (regenerated on each share)
bundles/<experiment>/<run_id>_<iteration>/
  model_<iteration>.pt    full checkpoint: actor + critic + obs normalizers + optimizer + iteration
                          + common_step_counter (so a resume keeps every curriculum where it was)
  bundle.json             machine-readable provenance (below)
  wandb_config.yaml       the run's resolved env + agent cfg
  uncommitted.diff        only when the run had uncommitted changes (apply on top of the commit)
  README.md               resume / warm-start / export commands for this bundle
```

`bundle.json`（schema 1）包含 `id`、`task_id`、`experiment_name`、`iteration`、`checkpoint_file`、`checkpoint_sha256`、`source.wandb_run`、`code.{repo, commit, on_remote, uncommitted_diff}`、`command`（`uv run train ...` 的完整参数）、`loaded_from`（续训所用的检查点，若它也已共享则带上其 `bundle`）、`teachers`（本次运行 `bc_cfg` 中的蒸馏教师及各自的 `bundle`），以及 `onnx[]`（`repo`、`file`、`revision`、`sha256`，与 actor 权重逐位比对验证）。

Bundles都是不可变的：相同的id但不同的checkpoint字节会被拒绝。仅合并新`onnx`记录，重新共享现有的捆绑包只会上传由多次运行共享的教师。

## 分享

```bash
# while publishing a policy (exports, uploads the ONNX repo, AND bundles the checkpoint + teachers;
# the policy's manifest gets training.bundle and its README the resume command)
uv run publish --task <TASK> --wandb-run-path <entity/project/run> --checkpoint N \
    --repo <owner>/microduck-<name> --kind episodic --duration-s 4.0 --share-training

# any checkpoint, after the fact; --onnx records (after verifying) what it was deployed as
uv run share-training --wandb-run-path <entity/project/run> --checkpoint N \
    [--onnx hf://<owner>/<policy-repo>/<file>.onnx] [--tag <name>-vX] [--public] [--dry-run]

# a local checkpoint (no wandb): provenance = this checkout's HEAD; refuses a dirty tree
uv run share-training --checkpoint-file logs/rsl_rl/<exp>/<run>/model_N.pt --task <TASK>
```

其余的一切都在wandb run中被发现：从命令行中获取任务ID和父检查点，从其git元数据中获取提交信息，从`microduck_rl.diff`中获取未提交差异，以及教师信息。
`train_cfg.algorithm.bc_cfg` (`*wandb_run_path` + `*checkpoint_name` pairs).

当你更新策略在`pollen-robotics/microduck-policies`（手工编纂，无`publish`）时，与`--onnx hf://pollen-robotics/microduck-policies/<file>.onnx`共享检查点，并像设置策略一样标记训练仓库`--tag velstand-v9`。

每个由`scripts/export.py` / `publish`（来自2026-10-27)导出的ONNX模型都携带其出处在ONNX元数据中：`run_path`（W&B运行或检查点规格），`task_id`，`checkpoint`（迭代），`checkpoint_sha256`（等于捆绑的`checkpoint_sha256`），`export_commit`/`export_dirty`（导出的检查点；训练提交在捆绑中）。使用`onnx.load(f).metadata_props`阅读它。早期的导出只有`run_path = "None"`。

丢失了一个旧的ONNX的 provenance？`uv run scripts/find_onnx_source.py <onnx> --experiment <exp>` 会扫描该实验的 wandb 训练运行以查找位精确的检查点。

## 使用

一个 spec 是一个本地路径或 `hf://<owner>/<repo>[@<revision>]/<path>`，其中 `<path>` 是一个 `.pt` 或一个
bundle 目录。它在读取 checkpoint 的任何地方都有效：

```bash
# resume (same task: iteration and curricula continue)
uv run train <TASK> --env.scene.num-envs 4096 \
    --init-checkpoint hf://pollen-robotics/microduck-training/bundles/velstand/0045i2si_2749

# warm start into another task (weights/normalizer/optimizer kept, curricula restart at 0)
MICRODUCK_WARM_START=1 uv run train <OTHER_TASK> --init-checkpoint hf://...

# export to ONNX (normalizer baked in), or publish from it
uv run scripts/export.py <TASK> --checkpoint-file hf://...
```

`--init-checkpoint` 被 train hook (`train_hook.maybe_init_checkpoint`) 消耗，之后经过 `--hf-jobs` 检查，因此 HF Jobs 提交会将其转发，并由该作业使用自己的凭据解决。它取代了 `--agent.resume` 和 `--wandb-run-path`；同时包含两者会导致错误。请先查看捆绑包的 `code.commit`：只有在使用它进行训练时的观测动作布局和课程调度下，才可干净地恢复一个检查点。

蒸馏教师（velstand 的 `bc_cfg`) 会按照以下顺序解决：`checkpoint_path` → `hf_checkpoint`（捆绑包规格）→ `wandb_run_path`，当 Hub 获取失败时会退回到 wandb。设置 `hf_checkpoint` 和 `anchor_hf_checkpoint` 为教师捆绑包，这能让没有访问 Pollen wandb 项目的人训练 velstand。
