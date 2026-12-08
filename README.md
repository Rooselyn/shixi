# Qwen3.5-4B Text-to-SQL 后训练

双 RTX PRO 6000 共完成七项正式实验。在 BIRD Dev 2025-11-06 的 1,534 道题上，普通初稿 EX 为 39.18%，SFT 为 48.83%，全覆盖二值 DAPO 为 **50.59%（776/1,534）**。各项实验的实际参数和结果见 [后训练实验汇总](后训练实验汇总.md)。

冻结模型生成 SQLite 初稿。修订模型读取题目、数据库结构（schema）、初稿和执行反馈，输出 `KEEP` 或 `REWRITE`。监督微调（SFT）用执行结果构造标签。强化学习（RL）从同一个 SFT 适配器出发，分别训练 DAPO 二值执行奖励和正确保留奖励。任务定义见 [后训练项目.md](后训练项目.md)。

## 实验结果与目录

| 路径 | 内容 |
| --- | --- |
| `results/benchmarks/` | GitHub 可直接浏览的评测汇总，包含 BIRD Dev 2025、内部验证及历史 Mini-Dev 2026 |
| `results/training/` | GitHub 可直接浏览的训练参数、指标、逐步 CSV 和曲线 |
| `results/archives/` | 完整结果归档，含逐题初稿、预测、DAPO 候选、训练日志、训练状态和诊断。解压后保留原始 `artifacts/` 相对路径 |
| `artifacts/train/` | 本地训练运行目录，含日志、曲线、LoRA 权重和可续训的检查点 |
| `artifacts/bird-dev-2025-11-06/`、`artifacts/validation/`、`artifacts/final/` | 本地 BIRD 外评、内部验证和历史 Mini-Dev 2026 逐题输出 |
| `artifacts/splits/`、`artifacts/drafts/`、`artifacts/reference/` | 本地题目切分、固定初稿及执行参考结果。BIRD 外评的参考缓存在其评测目录下 |
| `vendor/bird-mini-dev/` | BIRD 官方 EX 判分实现，内部验证的官方对照和 BIRD 外部评测会加载这里的代码 |

`artifacts/` 是完整运行目录，包含模型权重、优化器状态以及从原始数据生成的评分输入缓存，因此整目录由 Git 忽略。实验结果另存于 `results/`。查分数和曲线可直接打开结果文件，查逐题 SQL 和完整日志可下载对应 ZIP。[评测指标](results/benchmarks/) · [训练曲线](results/training/) · [完整归档索引](results/archives/README.md)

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

AutoDL 的精简数据布局保留已生成的 1,500 道 SFT 题、1,500 道 DAPO 题、200 道内部验证题及 BIRD Dev 2025-11-06 的 1,534 道评测题。精简后运行 `prepare` 会核验保留的训练和验证切分及其 SQLite 缓存。外部评测数据库位于 `data/bird-dev-2025-11-06/dev_databases/`。原始发布包解出的旧路径也受支持。

下文的 Mini-Dev 2026 流程用于复现历史对照，复现时使用原始数据包。历史逐题结果和汇总保存在 [完整实验归档](results/archives/README.md)。本机保留的 BIRD 2025-11-06 使用文末的评测流程。

以下命令均从仓库根目录运行。从原始发布包重建时，`prepare` 按数据库留出内部验证库，生成 1,500 道 SFT 题、1,500 道 DAPO 题、200 道内部验证题和 500 道历史评估题，同时执行参考 SQL 并缓存结果。

本机系统盘为 30 GB，数据盘 `/root/autodl-tmp` 为 70 GB。运行实验时，将缓存、临时文件和 `--output` 目录放在数据盘。下文命令从 `/root/autodl-tmp/shixi` 执行，默认产物位置为 `/root/autodl-tmp/shixi/artifacts`。

```bash
python code prepare --workers 12
python code cpu-check --limit 16

draft_options=(--batch-size 96 --batch-token-budget 131072 --group-by-length)
CUDA_VISIBLE_DEVICES=0 python code drafts --split sft "${draft_options[@]}"
CUDA_VISIBLE_DEVICES=1 python code drafts --split grpo "${draft_options[@]}"
CUDA_VISIBLE_DEVICES=0 python code drafts --split validation --shards 2 --shard-index 0 "${draft_options[@]}"
CUDA_VISIBLE_DEVICES=1 python code drafts --split validation --shards 2 --shard-index 1 "${draft_options[@]}"
```

可在两个终端并行运行 SFT 和 DAPO 初稿。命令中的 `grpo` 是训练数据切分名。初稿、修订评估及在线候选均使用 `top_p=0.95`。初稿与修订评估温度为 0.7，输出上限为 1,024 token。DAPO 在线采样温度为 1.35，输出上限为 512 token。输入预算为 8,192 token。初稿缓存写入 `artifacts/drafts/top-p/`，同配置可续算。

## 2. 正式训练参数

以下是双 RTX PRO 6000 Blackwell 的实跑参数。SFT 使用双卡 DDP，每卡持有一份模型并处理独立数据分片。DAPO 的 GPU 0 更新模型，GPU 1 用 vLLM 在线采样。两组 DAPO 从同一份 SFT LoRA 开始，共用固定初稿和训练集。

| 方法 | 学习率 | 微批量 | 梯度累积 | 实际优化步数 | 检查点间隔 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT，2 轮 | 1e-4 | 每卡 4 题 | 1 | 376 | 50 |
| DAPO-1，二值奖励 | 1e-5 | 8 条候选 | 4 | 64 | 16 |
| DAPO-2，正确 KEEP 加 0.10 | 1e-5 | 8 条候选 | 4 | 64 | 16 |

SFT 每个完整步全局处理 8 道题。两组 DAPO 每题保留 8 个候选槽位，每步用 4 个有效组更新。若一组含截断候选，下一轮只重采这些槽位。候选均已结束但奖励零方差时，下一轮重采整组。每题最多采样 4 轮，含首轮。补采达到步内上限或题池用尽时，DAPO 保存实际训练进度和逐候选记录并正常停止。训练保留最近两份检查点。

提前停止时，`metrics.json` 的 `status` 为 `stopped`。其中记录已完成的优化器步数、实际训练的题目次数和去重题数、参与训练的候选数，以及最后一轮补采的结果和被丢弃的已选题目。已有优化器步时会保存停止时的适配器。首步前停止时，步数和已训练题数均为 0，仅保存训练状态及采样诊断。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  code sft --epochs 2 --batch-size 4 --accumulation 1 --group-by-length \
  --save-steps 50 --output artifacts/train/sft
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
  --gpu-memory-utilization 0.80
```

回到训练终端执行两组 DAPO。二值奖励取 0 或 1。保留奖励组只在 `KEEP` 且初稿正确时加 0.10。两组使用 token 级损失、0.20/0.28 非对称裁剪（Clip-Higher）和过长奖励塑形（Overlong Reward Shaping）。[DAPO 论文](https://arxiv.org/html/2503.14476v1) · [TRL 1.8 文档](https://huggingface.co/docs/trl/v1.8.0/en/grpo_trainer)

```bash
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost

CUDA_VISIBLE_DEVICES=0 python code dapo --steps 64 --batch-size 8 --accumulation 4 \
  --save-steps 16 --rollout-groups-per-call 4 --max-completion-length 512 \
  --adapter artifacts/train/sft --reward binary \
  --vllm-server-url http://127.0.0.1:8002 --output artifacts/train/dapo-binary

CUDA_VISIBLE_DEVICES=0 python code dapo --steps 64 --batch-size 8 --accumulation 4 \
  --save-steps 16 --rollout-groups-per-call 4 --max-completion-length 512 \
  --adapter artifacts/train/sft --reward keep --keep-bonus 0.10 \
  --vllm-server-url http://127.0.0.1:8002 --output artifacts/train/dapo-keep
```

单卡可以省略 `--vllm-server-url`，使用 Transformers 在线采样。若双卡在 NCCL 初始化处停滞，可给训练和 vLLM 两个进程同时设置 `NCCL_SOCKET_IFNAME=lo NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_CUMEM_HOST_ENABLE=0`，再复查连通性。

## 3. 内部验证和最终评估

先统一在 200 道内部验证题上比较五个方法，关注执行准确率（EX）、错误初稿修复率和正确初稿误改率。当前外部评测采用 BIRD Dev 2025-11-06，命令见下文。历史 Mini-Dev 2026 的 500 题结果仍可在归档中查看。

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
      "${adapter[@]}" --compare-official --batch-size 48 --batch-token-budget 98304 \
      --group-by-length --output "artifacts/$split/$variant" || return
  done
}

evaluate_all validation
```

使用原始资产包复现历史 Mini-Dev 2026 时，在同一 shell 生成 `final` 初稿并调用 `evaluate_all final`。精简数据布局使用保留下来的内部验证和 BIRD Dev 2025-11-06 两个评测入口。

训练目录包含 `metrics.json` 和 `trainer_state.json`。有逐步损失记录时，还会生成 `training_history.csv` 和 `training_curves.png`。DAPO 另外保存 `rollouts.jsonl`，记录入选、零方差和截断候选。评估目录保存逐题结果 `predictions.jsonl` 和指标 `metrics.json`。需要从逐步日志重绘曲线时，执行 `python code curves --run-dir artifacts/train/sft`。

项目命令入口为 `code/__main__.py`，实现位于 `code/text_to_sql/`。可依次阅读 `prepare.py`、`prompts.py`、`inference.py`、`scoring.py`、`training.py`、`dapo.py` 和 `evaluate.py`。

## 阶段 6 · 覆盖全部 1,500 道题的二值奖励 DAPO

从原 SFT LoRA 初始化。将 GRPO 切分按固定种子打乱，整轮无放回取题。每题 8 个候选槽位，最多 4 轮，含首轮。零方差时重采整组，截断时仅重采被截断的槽位。筛出的有效组立即用于当前策略的更新，满 8 组做一步。扫描完题池后，用最后的 1–7 个有效组做一次部分批更新；若无剩余有效组，直接收尾。覆盖以实际完成采样并写入日志的题目计数，训练覆盖另计。

启动正式训练前，在 `test_tmp` 下用 `--limit 32` 做小规模联调，检查重采、部分批、显存和耗时。正式命令保留整轮自动步数上限，实际优化步数由有效组数决定。覆盖运行从最近检查点恢复时，按已提交的采样日志恢复顺序。输出中的 `coverage_complete`、`attempted_sample_ids`、`trained_sample_counts` 可用于核验。

~~~bash
# 独立终端，GPU 1 负责 rollout。
CUDA_VISIBLE_DEVICES=1 trl vllm-serve --model models/Qwen3.5-4B \
  --host 127.0.0.1 --port 8002 --dtype bfloat16 \
  --max-model-len 9216 --gpu-memory-utilization 0.80

# vLLM 健康检查通过后，GPU 0 负责优化。
CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True python code dapo \
  --reward binary --cover-all-samples --adapter artifacts/train/sft \
  --batch-size 8 --accumulation 8 --save-steps 8 --score-workers 4 \
  --rollout-groups-per-call 8 --max-completion-length 512 \
  --vllm-server-url http://127.0.0.1:8002 --output artifacts/train/dapo-binary-coverage
~~~

## 阶段 7 · Qwen3.6-27B 在策略蒸馏

用官方 Qwen3.6-27B（27B 稠密模型）作 BF16 教师，4B 学生从同一 SFT LoRA 初始化。教师快照约 52 GiB。AutoDL 的 `models/Qwen3.6-27B` 链接到 `/dev/shm`，训练结果写到数据盘。共享内存中的模型文件随实例重启清空。代码校验固定版本的教师配置、分词器、聊天模板和权重索引，逐题校验两个模板渲染出的文本前缀，两端用相同的 token ID 和结束符。GPU 0 用当前学生采样并更新 LoRA，GPU 1 用冻结教师在同一序列上做前向。对回复位置做逐 token reverse KL，并按回复平均；提示和 EOS 后填充被掩码。达到生成上限的回复保留真实前缀并记录截断。SQLite 执行指标在验证与最终评测阶段计算。[Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) · [OPD 方法](https://thinkingmachines.ai/blog/on-policy-distillation/)

已完成的原版 OPD 使用每题 1 条回答，微批 4、梯度累积 4、学习率 5e-6，训练 1,500 题共 94 步，每 16 步保存。教师权重已从本机卸载，以下是历史实验的复现命令。强化版对照和教师单独评测见 [实验汇总](后训练实验汇总.md)。

~~~bash
teacher=models/Qwen3.6-27B
mkdir -p /dev/shm/shixi-teachers/Qwen3.6-27B
test -e "$teacher" || ln -s /dev/shm/shixi-teachers/Qwen3.6-27B "$teacher"
HF_HUB_OFFLINE=0 HF_HOME=/dev/shm/shixi-hf HF_HUB_CACHE=/dev/shm/shixi-hf/hub \
  HF_XET_CACHE=/dev/shm/shixi-hf/xet HF_XET_CHUNK_CACHE_SIZE_BYTES=0 \
  hf download Qwen/Qwen3.6-27B --revision 1cda14dd71a3f47115850eb790f416f165da1cb5 \
  --local-dir "$teacher"

CUDA_VISIBLE_DEVICES=0,1 python code opd --adapter artifacts/train/sft \
  --teacher "$teacher" --epochs 1 --batch-size 4 --accumulation 4 --save-steps 16 \
  --max-completion-length 512 --output artifacts/train/opd-qwen36-27b
~~~

## 阶段 6、7 · BIRD Dev 2025-11-06 评测

两阶段均完成后，在两张卡并行评测 1,534 道题。命令需要本地的 BIRD 题目、SQLite 库、冻结初稿、参考缓存和训练好的 LoRA。评测复用固定采样种子及 `vendor/bird-mini-dev/` 的官方 EX 判分。输出包含总体及分难度 EX、修复率、可执行但答错初稿的修复率、误改率、格式动作、截断和逐题预测。三个参考查询超时的题保留在分母中。已有结果可直接查看 [BIRD 评测汇总](results/benchmarks/bird-dev-2025-11-06-stage6-stage7/summary.json)。

~~~bash
options=(--dapo-adapter artifacts/train/dapo-binary-coverage \
  --opd-adapter artifacts/train/opd-qwen36-27b \
  --output artifacts/bird-dev-2025-11-06/stage6-stage7)
export VLLM_WORKER_MULTIPROC_METHOD=spawn
CUDA_VISIBLE_DEVICES=0 python code evaluate-bird-dev-2025 "${options[@]}" --shard 0 &
shard0=$!
CUDA_VISIBLE_DEVICES=1 python code evaluate-bird-dev-2025 "${options[@]}" --shard 1 &
shard1=$!
wait "$shard0" && wait "$shard1" && python code evaluate-bird-dev-2025 "${options[@]}"
~~~
