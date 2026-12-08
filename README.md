# Qwen3.5-4B Text-to-SQL 后训练

双 RTX PRO 6000 共完成五项正式实验。在 BIRD Dev 2025-11-06 的 1,534 道题上，普通初稿 EX 为 39.18%，SFT 为 48.83%，DAPO 为 **50.59%（776/1,534）**。各项实验的实际参数和结果见 [后训练实验汇总](后训练实验汇总.md)。

冻结模型生成 SQLite 初稿。修订模型读取题目、数据库结构（schema）、初稿和执行反馈，输出 `KEEP` 或 `REWRITE`。监督微调（SFT）用执行结果构造标签。DAPO 用二值执行奖励优化修订策略，OPD 用 Qwen3.6-27B 蒸馏修订策略。两者均从同一个 SFT 适配器开始。任务定义见 [后训练项目.md](后训练项目.md)。

## 实验结果与目录

| 路径 | 内容 |
| --- | --- |
| `results/benchmarks/` | GitHub 可直接浏览的评测汇总，包含 BIRD Dev 2025-11-06 和内部验证 |
| `results/training/` | GitHub 可直接浏览的训练参数、指标、逐步 CSV 和曲线 |
| `results/archives/` | 完整结果归档，含逐题初稿、预测、DAPO 候选、训练日志、训练状态和诊断。解压后保留原始 `artifacts/` 相对路径 |
| `artifacts/train/` | 本地训练运行目录，含日志、曲线、LoRA 权重和可续训的检查点 |
| `artifacts/bird-dev-2025-11-06/`、`artifacts/validation/` | 本地 BIRD 外部评测与内部验证的逐题输出 |
| `artifacts/splits/`、`artifacts/drafts/`、`artifacts/reference/` | 本地题目切分、固定初稿及执行参考结果。BIRD 外评的参考缓存在其评测目录下 |
| `code/evaluation_ex.py`、`code/evaluation_utils.py` | BIRD 官方 EX 判分实现，内部验证的官方对照和 BIRD 外部评测会加载这里的代码 |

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

以下命令均从仓库根目录运行。从原始发布包重建时，`prepare` 按数据库留出内部验证库，生成 1,500 道 SFT 题、1,500 道 DAPO 题和 200 道内部验证题，同时执行参考 SQL 并缓存结果。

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

## 2. SFT

正式训练使用双 RTX PRO 6000 Blackwell。SFT 采用双卡 DDP，每卡持有一份模型并处理独立数据分片。每卡每步 4 题，梯度累积 1，全局每个完整步 8 题。学习率为 1e-4，训练 2 轮共 376 步，每 50 步保存检查点，保留最近两份。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  code sft --epochs 2 --batch-size 4 --accumulation 1 --group-by-length \
  --save-steps 50 --output artifacts/train/sft
```

## 3. 内部验证

200 道内部验证题用于比较初稿、提示词修订和 SFT。评测指标包括执行准确率（EX）、错误初稿修复率和正确初稿误改率。

```bash
for variant in draft prompt sft; do
  adapter=()
  if [[ $variant == sft ]]; then adapter=(--adapter artifacts/train/sft); fi
  CUDA_VISIBLE_DEVICES=0 python code evaluate --split validation --variant "$variant" \
    "${adapter[@]}" --compare-official --batch-size 48 --batch-token-budget 98304 \
    --group-by-length --output "artifacts/validation/$variant"
done
```

训练目录保存 `metrics.json` 和训练状态。有逐步损失记录时，还会生成 `training_history.csv` 和 `training_curves.png`。DAPO 另存 `rollouts.jsonl`，记录入选、零方差和截断候选。评估目录保存逐题结果 `predictions.jsonl` 和指标 `metrics.json`。可运行 `python code curves --run-dir artifacts/train/sft` 重绘曲线。

项目命令入口为 `code/__main__.py`。所有脚本与官方判分文件直接放在 `code/` 下。

## 4. DAPO · 覆盖全部 1,500 道题的二值奖励 DAPO

从原 SFT LoRA 初始化。将 GRPO 切分按固定种子打乱，整轮无放回取题。每题 8 个候选槽位，最多 4 轮，含首轮。零方差时重采整组，截断时仅重采被截断的槽位。筛出的有效组立即用于当前策略的更新，满 8 组做一步。扫描完题池后，用最后的 1–7 个有效组做一次部分批更新；若无剩余有效组，直接收尾。覆盖以实际完成采样并写入日志的题目计数，训练覆盖另计。

启动正式训练前，在 `test_tmp` 下用 `--limit 32` 做小规模联调，检查重采、部分批、显存和耗时。正式命令保留整轮自动步数上限，实际优化步数由有效组数决定。覆盖运行从最近检查点恢复时，按已提交的采样日志恢复顺序。输出中的 `coverage_complete`、`attempted_sample_ids`、`trained_sample_counts` 可用于核验。正式运行尝试 1,500 道题，511 道用于训练，完成 64 个优化步。采样不足时输出已完成的优化步数、训练题数与逐候选记录。

~~~bash
# 独立终端，GPU 1 负责 rollout。
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
CUDA_VISIBLE_DEVICES=1 trl vllm-serve --model models/Qwen3.5-4B \
  --host 127.0.0.1 --port 8002 --dtype bfloat16 \
  --max-model-len 9216 --gpu-memory-utilization 0.80

# vLLM 健康检查通过后，GPU 0 负责优化。
CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True python code dapo \
  --reward binary --cover-all-samples --adapter artifacts/train/sft \
  --batch-size 8 --accumulation 8 --save-steps 8 --score-workers 4 \
  --rollout-groups-per-call 8 --max-completion-length 512 \
  --vllm-server-url http://127.0.0.1:8002 --output artifacts/train/dapo
~~~

## 5. OPD · Qwen3.6-27B 在策略蒸馏

用官方 Qwen3.6-27B（27B 稠密模型）作 BF16 教师，4B 学生从同一 SFT LoRA 初始化。教师快照约 52 GiB。AutoDL 的 `models/Qwen3.6-27B` 链接到 `/dev/shm`，训练结果写到数据盘。共享内存中的模型文件随实例重启清空。代码校验固定版本的教师配置、分词器、聊天模板和权重索引，逐题校验两个模板渲染出的文本前缀，两端用相同的 token ID 和结束符。GPU 0 用当前学生采样并更新 LoRA，GPU 1 用冻结教师在同一序列上做前向。对回复位置做逐 token reverse KL，并按回复平均；提示和 EOS 后填充被掩码。达到生成上限的回复保留真实前缀并记录截断。SQLite 执行指标在验证与最终评测阶段计算。[Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) · [OPD 方法](https://thinkingmachines.ai/blog/on-policy-distillation/)

正式 OPD 使用每题 1 条回答，微批 4、梯度累积 4、学习率 5e-6，训练 1,500 题共 94 步，每 16 步保存。教师权重已从本机卸载，以下是历史实验的复现命令。教师单独评测见 [实验汇总](后训练实验汇总.md)。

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

## 6. BIRD Dev 2025-11-06 评测

DAPO 与 OPD 训练完成后，在两张卡并行评测 1,534 道题。命令需要本地的 BIRD 题目、SQLite 库、冻结初稿、参考缓存和训练好的 LoRA。评测复用固定采样种子及 BIRD 官方 EX 判分。输出包含总体及分难度 EX、修复率、可执行但答错初稿的修复率、误改率、格式动作、截断和逐题预测。三个参考查询超时的题保留在分母中。已有结果可直接查看 [BIRD 评测汇总](results/benchmarks/bird-dev-2025-11-06-stage6-stage7/summary.json)。

~~~bash
options=(--dapo-adapter artifacts/train/dapo \
  --opd-adapter artifacts/train/opd-qwen36-27b \
  --output artifacts/bird-dev-2025-11-06/stage6-stage7)
export VLLM_WORKER_MULTIPROC_METHOD=spawn
CUDA_VISIBLE_DEVICES=0 python code evaluate-bird-dev-2025 "${options[@]}" --shard 0 &
shard0=$!
CUDA_VISIBLE_DEVICES=1 python code evaluate-bird-dev-2025 "${options[@]}" --shard 1 &
shard1=$!
wait "$shard0" && wait "$shard1" && python code evaluate-bird-dev-2025 "${options[@]}"
~~~
