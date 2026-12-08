import argparse
import json
import math
import os
from pathlib import Path

from .common import Project


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive finite number")
    return number


def training_args(parser, accumulation=None):
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=positive_int)
    parser.add_argument("--steps", type=positive_int, default=-1)
    parser.add_argument("--epochs", type=positive_int, default=1)
    parser.add_argument("--batch-size", type=positive_int, default=1)
    parser.add_argument("--accumulation", type=positive_int, default=accumulation)
    parser.add_argument("--save-steps", type=positive_int, default=100)


def parse_args():
    parser = argparse.ArgumentParser(description="Execution-guided Text-to-SQL revision")
    parser.add_argument("--config", type=Path, default=Path("project.toml"))
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare")
    prepare.add_argument("--workers", type=positive_int, default=8)
    cpu_check = commands.add_parser("cpu-check")
    cpu_check.add_argument("--limit", type=positive_int, default=12)
    smoke = commands.add_parser("check-env")
    smoke.add_argument("--require-vllm", action="store_true")

    drafts = commands.add_parser("drafts")
    drafts.add_argument("--split", choices=["sft", "grpo", "validation", "final"], required=True)
    drafts.add_argument("--limit", type=positive_int)
    drafts.add_argument("--shards", type=positive_int, default=1)
    drafts.add_argument("--shard-index", type=int, default=0)
    drafts.add_argument("--batch-size", type=positive_int)
    drafts.add_argument("--batch-token-budget", type=positive_int,
                        help="Padded prompt plus completion token budget per generation batch")
    drafts.add_argument("--group-by-length", action="store_true",
                        help="Batch prompts of similar lengths to reduce padding")

    sft = commands.add_parser("sft")
    training_args(sft, accumulation=4)
    sft.add_argument("--group-by-length", action="store_true",
                     help="Group training examples of similar token lengths")
    dapo = commands.add_parser("dapo", aliases=["grpo"], help="DAPO training from an SFT adapter")
    training_args(dapo)
    dapo.add_argument("--adapter", type=Path, required=True)
    dapo.add_argument("--reward", choices=["binary", "keep"], required=True)
    dapo.add_argument("--keep-bonus", type=float)
    dapo.add_argument("--vllm-server-url")
    dapo.add_argument("--max-completion-length", type=positive_int)
    dapo.add_argument("--resume-from-checkpoint", type=Path)
    dapo.add_argument("--rollout-groups-per-call", type=positive_int,
                      help="Number of prompt groups to sample together, including replacement groups")
    dapo.add_argument("--cover-all-samples", action="store_true",
                      help="Attempt the complete GRPO split once in seeded order with binary reward")
    dapo.add_argument("--score-workers", type=positive_int, default=1,
                      help="Concurrent read-only SQLite candidate scoring workers")

    opd = commands.add_parser("opd", help="On-policy reverse-KL distillation on two GPUs")
    training_args(opd, accumulation=8)
    opd.set_defaults(batch_size=2, save_steps=32)
    opd.add_argument("--adapter", type=Path, required=True)
    opd.add_argument("--teacher", type=Path, help="Local directory for the pinned teacher snapshot")
    opd.add_argument("--teacher-manifest", type=Path, help="Select an alternative pinned teacher and token alignment")
    opd.add_argument("--learning-rate", type=positive_float, help="Override the configured OPD learning rate")
    opd.add_argument("--max-completion-length", type=positive_int)
    opd.add_argument("--resume-from-checkpoint", type=Path)

    bird = commands.add_parser("evaluate-bird-dev-2025", help="Score trained adapters on frozen BIRD drafts")
    bird.add_argument("--dapo-adapter", type=Path, help="Also score the stage 6 DAPO adapter")
    bird.add_argument("--opd-adapter", type=Path, required=True)
    bird.add_argument("--teacher-manifest", type=Path, help="Require the alternative teacher used to train the OPD adapter")
    bird.add_argument("--output", type=Path, required=True)
    bird.add_argument("--shard", type=int, choices=[0, 1], help="GPU shard to evaluate; omit to summarize both")

    bird_teacher = commands.add_parser("evaluate-bird-teacher", help="Score the pinned teacher directly and on frozen BIRD drafts")
    bird_teacher.add_argument("--output", type=Path, required=True)
    bird_teacher.add_argument("--teacher-manifest", type=Path, help="Score an alternative pinned teacher")
    bird_teacher.add_argument("--shard", type=int, choices=[0, 1], help="GPU shard to evaluate; omit to summarize both")

    curves = commands.add_parser("curves", help="Export training curves from a saved trainer state")
    curves.add_argument("--run-dir", type=Path, required=True)

    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--split", choices=["validation", "final"], required=True)
    evaluate.add_argument(
        "--variant", choices=["draft", "prompt", "sft", "dapo-binary", "dapo-keep", "grpo-binary", "grpo-keep",
                              "dapo-binary-coverage", "opd-qwen36-27b"],
        required=True,
    )
    evaluate.add_argument("--adapter", type=Path)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--limit", type=positive_int)
    evaluate.add_argument("--batch-size", type=positive_int)
    evaluate.add_argument("--batch-token-budget", type=positive_int,
                          help="Padded prompt plus completion token budget per generation batch")
    evaluate.add_argument("--group-by-length", action="store_true",
                          help="Batch prompts of similar lengths to reduce padding")
    evaluate.add_argument("--compare-official", action="store_true")
    return parser, parser.parse_args()


def setup_cache(project):
    cache = project.root / ".cache"
    temporary = project.root / ".tmp"
    temporary.mkdir(exist_ok=True)
    for key, path in {
        "TMPDIR": temporary, "XDG_CACHE_HOME": cache, "HF_HOME": cache / "huggingface",
        "TRITON_CACHE_DIR": cache / "triton", "VLLM_CACHE_ROOT": cache / "vllm",
        "TORCHINDUCTOR_CACHE_DIR": cache / "torchinductor", "CUDA_CACHE_PATH": cache / "cuda",
    }.items():
        os.environ.setdefault(key, str(path))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def check_env(project, require_vllm):
    import importlib.metadata
    import platform
    import sqlite3

    import torch

    from .inference import generate, load_model, load_tokenizer, render_prompt, sampling_options
    from .prompts import draft_messages

    packages = {}
    for name in ("torch", "transformers", "peft", "trl", "datasets", "accelerate", "vllm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    if require_vllm:
        import vllm

        packages["vllm"] = vllm.__version__
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot initialize CUDA")
    tokenizer = load_tokenizer(project)
    model = load_model(project)
    query = {"question": "How many rows are in table orders?", "evidence": ""}
    prompt = render_prompt(tokenizer, draft_messages(query, "CREATE TABLE orders (id INTEGER);"))
    torch.manual_seed(project.config["split"]["seed"])
    response = generate(
        model, tokenizer, [prompt], max_new_tokens=32, max_prompt_tokens=512, sampling=sampling_options(project),
    )[0]
    return {
        "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
        "packages": packages, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
        "bf16": torch.cuda.is_bf16_supported(), "offline_model": str(project.path("model")),
        **response,
    }


def main():
    parser, args = parse_args()
    project = Project(args.config)
    setup_cache(project)
    if args.command == "prepare":
        from .prepare import prepare_splits

        result = prepare_splits(project, args.workers)
    elif args.command == "cpu-check":
        from .evaluate import check_cpu

        result = check_cpu(project, args.limit)
    elif args.command == "check-env":
        result = check_env(project, args.require_vllm)
    elif args.command == "curves":
        from .curves import export_training_curves

        result = export_training_curves(args.run_dir)
    elif args.command == "drafts":
        from .inference import generate_drafts

        if not 0 <= args.shard_index < args.shards:
            parser.error("--shard-index must be inside [0, --shards)")
        size = args.batch_size or project.config["generation"]["batch_size"]
        path = generate_drafts(
            project, args.split, args.limit, args.shards, args.shard_index, size,
            batch_token_budget=args.batch_token_budget, group_by_length=args.group_by_length,
        )
        result = {"draft_cache": str(path)}
    elif args.command == "opd":
        from .opd import train_opd

        result = train_opd(
            project, args.output, args.adapter, args.teacher, limit=args.limit, steps=args.steps,
            epochs=args.epochs, batch=args.batch_size, accumulation=args.accumulation, save_steps=args.save_steps,
            max_completion_length=args.max_completion_length, resume_from_checkpoint=args.resume_from_checkpoint,
            learning_rate=args.learning_rate, teacher_manifest=args.teacher_manifest,
        )
    elif args.command == "evaluate-bird-dev-2025":
        from .bird_dev_2025 import evaluate_bird_dev_2025

        result = evaluate_bird_dev_2025(
            project, args.output, args.dapo_adapter, args.opd_adapter, args.shard, teacher_manifest=args.teacher_manifest,
        )
    elif args.command == "evaluate-bird-teacher":
        from .bird_dev_2025 import evaluate_bird_teacher
        from .opd_teacher import opd_teacher_settings

        settings = opd_teacher_settings(project, args.teacher_manifest)
        result = evaluate_bird_teacher(
            project, args.output, args.shard, model=settings["teacher_model"], revision=settings["teacher_revision"],
            teacher_path=project.root / settings["teacher_path"], hashes=settings["teacher_sha256"],
        )
    elif args.command in {"sft", "dapo", "grpo"}:
        from .training import train_dapo, train_sft

        settings = dict(limit=args.limit, steps=args.steps, epochs=args.epochs,
                        batch=args.batch_size, accumulation=args.accumulation, save_steps=args.save_steps)
        if args.command == "sft":
            result = train_sft(project, args.output, group_by_length=args.group_by_length, **settings)
        else:
            if args.reward == "binary" and args.keep_bonus is not None:
                parser.error("--keep-bonus only applies to --reward keep")
            bonus = args.keep_bonus if args.keep_bonus is not None else project.config["training"]["keep_bonus"]
            if args.reward == "keep" and not 0 < bonus < float("inf"):
                parser.error("--keep-bonus must be positive and finite")
            result = train_dapo(
                project, args.output, args.adapter, keep_bonus=bonus if args.reward == "keep" else 0.0,
                server_url=args.vllm_server_url, max_completion_length=args.max_completion_length,
                rollout_groups_per_call=args.rollout_groups_per_call,
                resume_from_checkpoint=args.resume_from_checkpoint, cover_all_samples=args.cover_all_samples,
                score_workers=args.score_workers,
                **settings,
            )
    else:
        from .evaluate import evaluate

        needs_adapter = args.variant not in {"draft", "prompt"}
        if bool(args.adapter) != needs_adapter:
            parser.error("--adapter is required for trained variants and only applies to them")
        size = args.batch_size or project.config["generation"]["batch_size"]
        result = evaluate(
            project, args.split, args.variant, args.output,
            adapter=args.adapter, limit=args.limit, batch_size=size, compare_official=args.compare_official,
            batch_token_budget=args.batch_token_budget, group_by_length=args.group_by_length,
        )
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
