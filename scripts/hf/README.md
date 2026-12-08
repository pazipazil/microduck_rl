# HF Jobs训练

在Hugging Face的托管GPU上训练mjlab-microduck。Auth是缓存的HF令牌(`hf auth login`或`HF_TOKEN`);所有操作都通过`huggingface_hub` Python API进行——独立的`hf` CLI不是必需的。

## 一次性设置

```fish
hf auth login    # or export HF_TOKEN (any tool that caches the token works)
wandb login      # auto-detected from ~/.netrc and forwarded
```

## 提交一次训练

你的正常训练命令，加上 `--hf-jobs`：

```fish
uv run train Mjlab-Kick-Flat-MicroDuck \
    --env.scene.num-envs 4096 --agent.max_iterations 4000 --hf-jobs
```

你将被要求选择哪个命名空间来运行——你的个人账户还是你的组织。仓库、uv-cache存储桶、计费信息以及任务本身都位于所选的命名空间中。传递`--namespace <name>`来跳过提示（非交互式运行默认为个人账户）。

省略 `--hf-jobs` 时，命令仍在本地训练。提交选项由本地处理，其余参数转发给
`uv run train` inside the job.

Useful flags:
- `--namespace <name>` — 账号/组织进行运行；跳过提示
- `--flavor l4x1` (default) / `a10g-large` / `a100-large`
- `--timeout 12h` (默认) — 任务将在超过这个值时被杀死
- `--detach` — 提交并立即返回（默认记录流；按 Ctrl-C 分离而不终止作业）
- `--dry-run` — 建立 tarball，打印作业说明，不提交作业
- `--run-name <tag>` — 覆盖自动生成的 `<task>-<timestamp>` 名称
- `--no-uv-cache` — 禁用持久化 `uv` 缓存桶（每次训练运行都有首次使用成本）
- `--no-wandb` — 不要转发 wandb 的密钥

(`uv run scripts/hf/train_hf.py <task> ...` 仍然有效——它只是一个 shim 到相同的代码，该代码位于 `src/mjlab_microduck/hf_jobs.py`。)

## 背后发生了什么

1. `git ls-files` snapshots 跟踪 + 未提交文件的仓库从 (工作树感知) → `src-<stamp>.tar.gz`。
2. Tarball 上传到私有数据集 `<namespace>/mjlab-microduck-src`。
3. 私有模型仓库 `<namespace>/<run-name>` 用于保存检查点。
4. 私有 Hugging Face 存储桶 `<namespace>/mjlab-uv-cache` 在 `/uv-cache` 上挂载，并用作 `UV_CACHE_DIR`，以使 wheel 下载在多次运行中持久化（首次运行冷启动，后续运行快）。
5. `HfApi.run_job` 启动一个容器，该容器：
   - 安装 `uv`，解压 tarball，运行 `uv sync`（预缓存），
   - 启动 `scripts/hf/uploader.py` 在后台运行（监视 `logs/rsl_rl/**/model_*.pt`，每 60 秒推送一次），
   - 运行 `uv run train <task> <args>`，
   - 在退出时进行最终一次性上传。
6. wandb 身份验证作为密钥转发 — 运行会在你的 wandb 项目中实时显示。

## 浏览检查点

提交者在开始时打印 `https://huggingface.co/<namespace>/<run-name>`；在训练期间，新的 `.pt` 文件会在那里出现。

## 管理任务

提交时打印任务 ID 和 URL。从 Python：

```python
from huggingface_hub import HfApi
api = HfApi()
api.list_jobs()                                  # or namespace="pollen-robotics"
for l in api.fetch_job_logs(job_id="...", follow=True): print(l)
api.cancel_job(job_id="...")
```

（如果已安装 CLI，也可使用 `hf jobs ps/logs/cancel`。）
