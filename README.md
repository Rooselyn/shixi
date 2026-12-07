# Qwen3.5-4B Text-to-SQL 后训练

冻结模型生成 SQLite 初稿。修订模型读取题目、数据库结构（schema）、初稿和执行反馈，输出 `KEEP` 或 `REWRITE`。监督微调（SFT）用执行结果构造标签。强化学习（RL）从同一个 SFT 适配器出发，分别训练 DAPO 二值执行奖励和正确保留奖励。任务定义见 [后训练项目.md](后训练项目.md)。

## AutoDL 安装

在 AutoDL 的 Linux x86_64 数据盘上操作，选用 glibc 2.31 或更高的镜像。以下示例用 `/root/autodl-tmp`。模型和数据的 GitHub Release 分卷下载约 16.2 GiB，展开后约 40.3 GiB。建议数据盘留约 100 GiB，用于分卷、环境、参考结果和检查点（checkpoint）。

```bash
cd /root/autodl-tmp
gh auth login --hostname github.com --git-protocol https
gh repo clone Rooselyn/shixi
cd shixi
bash code/fetch_assets.sh
```

私有仓库下载需要有访问权限的 GitHub 账号，以及 `gh`、`git` 和 `zstd`。下载脚本从同一仓库的 [assets-v1](https://github.com/Rooselyn/shixi/releases/tag/assets-v1) 获取模型和数据，校验每个分卷的 SHA-256，再解包为 `models/` 和 `data/`。分卷缓存位于 `.cache/assets-v1/`。切分、初稿、训练和评估产物由下方命令生成。

```bash
mkdir -p .tmp .cache
export CONDA_PKGS_DIRS="$PWD/.cache/conda-pkgs"
export TMPDIR="$PWD/.tmp" UV_CACHE_DIR="$PWD/.cache/uv" PIP_CACHE_DIR="$PWD/.cache/pip"
conda create --yes --name shixi python=3.11.15 pip
conda activate shixi
python -m pip install uv==0.11.21
uv pip install --torch-backend=cu129 -r requirements-cu129.lock.txt
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/nvjitlink/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip check
nvidia-smi
CUDA_VISIBLE_DEVICES=0 python code check-env --require-vllm
```

锁定环境使用 Python 3.11.15、PyTorch 2.10.0+cu129、Transformers 5.9.0、PEFT 0.19.1、TRL 1.8.0 和 vLLM 0.19.1 的 CUDA 12.9 构建。CUDA 12.9 可以在支持 CUDA 13.0 的 NVIDIA 驱动上运行。推理和训练使用 BF16。每个终端激活环境后，将随环境安装的 CUDA 12.9 `nvJitLink` 放在动态库搜索路径首位。[NVIDIA CUDA 版本兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)

模型原始许可证为 Apache-2.0。BIRD 数据使用 CC BY-SA 4.0，来自 BIRD Team，发布包按原始内容分卷，无重新标注。各资产的来源、版本和 SHA-256 见 [sources.json](assets/sources.json) 和 [release-sha256.txt](assets/release-sha256.txt)。[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [BIRD Filtered Train](https://huggingface.co/datasets/birdsql/bird23-train-filtered) · [BIRD Mini-Dev](https://huggingface.co/datasets/birdsql/bird_mini_dev) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [BIRD 官方 EX](https://github.com/bird-bench/mini_dev/tree/1c49a375e76c471e218564da3f4617513d33e371/evaluation)

## 1. 生成训练切分和初稿

以下命令均从仓库根目录运行。按数据库（database）留出内部验证库，生成 1,500 道 SFT 题、1,500 道 DAPO 题、200 道内部验证题和 500 道最终评估题。准备步骤同时执行参考 SQL 并缓存结果。

```bash
python code prepare --workers 12
python code cpu-check --limit 16

CUDA_VISIBLE_DEVICES=0 python code drafts --split sft --batch-size 8
CUDA_VISIBLE_DEVICES=1 python code drafts --split grpo --batch-size 8
CUDA_VISIBLE_DEVICES=0 python code drafts --split validation --batch-size 8
```

可在两个终端并行运行 SFT 和 DAPO 初稿。命令中的 `grpo` 是训练数据切分名。初稿、修订评估、在线候选均用核采样（Top-p sampling），`top_p=0.95`。初稿与修订温度为 0.7，DAPO 在线采样温度为 1.35。输入预算为 8192 tokens，输出上限为 1024 tokens。缓存按切分写入 `artifacts/drafts/top-p/`，同配置可续算。

## 2. 正式训练参数

以下是双 A800-80GB 的首轮对照配置。训练卡使用 GPU 0，vLLM 在线采样用 GPU 1。两组 DAPO 顺序运行，使用相同的冻结初稿、SFT 检查点、训练集、种子与采样配置。

| 方法 | 学习率 | 轮数（epochs） | 每卡微批量（micro-batch） | 梯度累积（accumulation） | 计划优化器步数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT | 1e-4 | 2 | 1 | 4 | 750 |
| DAPO 二值奖励 | 1e-5 | 1 | 1 | 32 | 375 |
| DAPO 正确保留奖励 0.10 | 1e-5 | 1 | 1 | 32 | 375 |

SFT 每步处理 4 道题。DAPO 每题采样 8 条，一步收集 4 个有效组，共 32 条候选参与优化。动态采样（Dynamic Sampling）会过滤零方差组和含截断候选的组，在线生成量因此可能超过每组实验的 12,000 条有效训练候选。补采达到配置上限仍凑不齐有效组时，训练会报错并保留逐候选记录。每 100 个优化器步保存一次检查点，保留最近两个。正式命令省略 `--steps`，由轮数决定步数。传入正整数 `--steps` 会改为固定步数。

```bash
CUDA_VISIBLE_DEVICES=0 python code sft --epochs 2 --batch-size 1 --accumulation 4 \
  --save-steps 100 --output artifacts/train/sft
```

在第二个终端启动 vLLM。保持终端运行，等服务就绪后进入下一步。

```bash
conda activate shixi
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/nvjitlink/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p .tmp .cache
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" HF_HOME="$PWD/.cache/huggingface"
export VLLM_CACHE_ROOT="$PWD/.cache/vllm" TRITON_CACHE_DIR="$PWD/.cache/triton"
export HF_HUB_OFFLINE=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
CUDA_VISIBLE_DEVICES=1 trl vllm-serve --model "$PWD/models/Qwen3.5-4B" \
  --host 127.0.0.1 --port 8002 --dtype bfloat16 --max-model-len 9216 \
  --gpu-memory-utilization 0.85 --enforce-eager
```

回到训练终端执行两组 DAPO。二值奖励取 0 或 1。保留奖励组只在 `KEEP` 且初稿正确时加 0.10。两组使用 token 级损失、0.20/0.28 非对称裁剪（Clip-Higher）和过长奖励塑形（Overlong Reward Shaping）。[DAPO 论文](https://arxiv.org/html/2503.14476v1) · [TRL 1.8 文档](https://huggingface.co/docs/trl/v1.8.0/en/grpo_trainer)

```bash
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost

CUDA_VISIBLE_DEVICES=0 python code dapo --epochs 1 --batch-size 1 --accumulation 32 \
  --save-steps 100 --adapter artifacts/train/sft --reward binary \
  --vllm-server-url http://127.0.0.1:8002 --output artifacts/train/dapo-binary

CUDA_VISIBLE_DEVICES=0 python code dapo --epochs 1 --batch-size 1 --accumulation 32 \
  --save-steps 100 --adapter artifacts/train/sft --reward keep --keep-bonus 0.10 \
  --vllm-server-url http://127.0.0.1:8002 --output artifacts/train/dapo-keep
```

单 A800 可以省略 `--vllm-server-url`，使用 Transformers 在线采样。建议将 DAPO 梯度累积改为 8，一次优化使用 1 个有效组，完整 1 轮对应 1,500 步。若双卡在 NCCL 初始化处停滞，可给训练和 vLLM 两个进程同时设置 `NCCL_SOCKET_IFNAME=lo NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_CUMEM_HOST_ENABLE=0`，再复查连通性。

## 3. 内部验证和最终评估

先统一在 200 道内部验证题上比较五个方法。用执行准确率（execution accuracy，EX）、错误初稿修复率（repair rate）和正确初稿误改率（regression rate）选配置。在完成内部选型后生成 500 道最终评估题的初稿，再将同一对照命令中的 `validation` 改成 `final`。最终评估逐题核对 BIRD 官方 EX。

```bash
evaluate_all() {
  local split=$1 variant
  local -a adapter
  for variant in draft prompt sft dapo-binary dapo-keep; do
    adapter=()
    case "$variant" in
      sft|dapo-binary|dapo-keep) adapter=(--adapter "artifacts/train/$variant") ;;
    esac
    CUDA_VISIBLE_DEVICES=0 python code evaluate --split "$split" --variant "$variant" \
      "${adapter[@]}" --compare-official --output "artifacts/$split/$variant" || return
  done
}

evaluate_all validation

# 内部验证选型完成后执行。
CUDA_VISIBLE_DEVICES=0 python code drafts --split final --batch-size 8
evaluate_all final
```

每个训练目录包含 `metrics.json`、`training_history.csv` 和 `training_curves.png`。DAPO 另外保存 `rollouts.jsonl`，记录入选、零方差和截断候选。评估目录保存逐题结果 `predictions.jsonl` 和指标 `metrics.json`。需要从逐步日志重绘曲线时，执行 `python code curves --run-dir artifacts/train/sft`。

项目命令入口为 `code/__main__.py`，实现位于 `code/text_to_sql/`。可依次阅读 `prepare.py`、`prompts.py`、`inference.py`、`scoring.py`、`training.py`、`dapo.py` 和 `evaluate.py`。
