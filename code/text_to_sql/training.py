import json
import os
import time
from collections import Counter
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType
from trl import GRPOConfig, SFTConfig, SFTTrainer

from .common import read_jsonl, sha256_file, write_json
from .curves import export_training_curves
from .dapo import DAPOTrainer, ExecutionRollouts
from .inference import load_drafts, load_model, load_schemas, load_tokenizer, render_prompt
from .prompts import revision_messages


def make_examples(project, split, limit, tokenizer):
    samples = read_jsonl(project.split(split))[:limit]
    drafts = load_drafts(project, split)
    schemas = load_schemas(project)
    if not samples:
        raise ValueError(f"No examples selected for {split}")
    examples = []
    settings = project.config["generation"]
    for row in samples:
        sample_id = row["sample_id"]
        if sample_id not in drafts:
            raise ValueError(f"Frozen draft missing or outdated for {sample_id}; run drafts --split {split}")
        draft = drafts[sample_id]
        prompt = render_prompt(tokenizer, revision_messages(row, schemas[row["db_id"]], draft))
        prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
        if prompt_tokens > settings["max_prompt_tokens"]:
            raise ValueError(f"Prompt exceeds configured token budget: {sample_id} ({prompt_tokens})")
        example = {"sample_id": sample_id, "prompt": prompt}
        if split == "sft":
            reply = "KEEP" if draft["correct"] else f"REWRITE\n{row['SQL'].strip()}"
            example["completion"] = reply + tokenizer.eos_token
        examples.append(example)
    return Dataset.from_list(examples), samples, drafts


def common_config(output, steps, seed, epochs, batch, accumulation, save_steps):
    return dict(
        output_dir=str(output), seed=seed, data_seed=seed, max_steps=steps,
        num_train_epochs=epochs, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        per_device_train_batch_size=batch, gradient_accumulation_steps=accumulation,
        logging_steps=1, logging_first_step=True, eval_strategy="no",
        save_strategy="steps", save_steps=save_steps, save_total_limit=2,
        report_to="none", dataloader_num_workers=0,
    )


def prepare_output(output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Training output already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def trainable_snapshot(model):
    return {
        name: parameter.detach().to(device="cpu", copy=True)
        for name, parameter in model.named_parameters() if parameter.requires_grad
    }


def update_summary(model, starting_parameters):
    changed = 0
    squared = 0.0
    maximum = 0.0
    for name, parameter in model.named_parameters():
        if name not in starting_parameters:
            continue
        difference = parameter.detach().cpu().float() - starting_parameters[name].float()
        if not torch.isfinite(difference).all():
            raise RuntimeError(f"Nonfinite parameter update: {name}")
        squared += difference.square().sum().item()
        max_change = difference.abs().max().item()
        changed += int(max_change > 0)
        maximum = max(maximum, max_change)
    return {
        "trainable_tensors": len(starting_parameters), "changed_tensors": changed,
        "l2_change": squared ** 0.5, "max_abs_change": maximum,
    }


def run_training(trainer, output, metadata):
    start_weights = trainable_snapshot(trainer.model)
    if not start_weights:
        raise RuntimeError("No trainable adapter parameters")
    write_json(output / "run_config.json", {
        **metadata, "trainer_args": trainer.args.to_dict(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": torch.cuda.get_device_name(),
        "cuda_runtime": torch.version.cuda,
    })
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    try:
        trained = trainer.train()
    finally:
        trainer.save_state()
        if any("loss" in row for row in trainer.state.log_history):
            export_training_curves(output)
    elapsed = time.monotonic() - started
    update = update_summary(trainer.model, start_weights)
    stats = {
        **trained.metrics, **update, "global_step": trainer.state.global_step,
        "effective_update": bool(update["changed_tensors"]),
        "wall_seconds": elapsed, "gpu_hours": elapsed / 3600,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    write_json(output / "metrics.json", stats)
    if not stats["global_step"]:
        raise RuntimeError(f"Training performed no optimizer step: {output / 'metrics.json'}")
    trainer.save_model(str(output))
    return stats


def train_sft(project, output, *, limit, steps, epochs, batch, accumulation, save_steps):
    output = prepare_output(output)
    seed = project.config["split"]["seed"]
    torch.manual_seed(seed)
    tokenizer = load_tokenizer(project)
    dataset, rows, drafts = make_examples(project, "sft", limit, tokenizer)
    outcomes = Counter()
    for row in rows:
        draft = drafts[row["sample_id"]]
        category = "correct" if draft["correct"] else (
            "wrong_result" if draft["feedback"]["status"] == "ok" else "execution_failed"
        )
        outcomes[category] += 1
    model = load_model(project, trainable=True)
    lora = project.config["lora"]
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=lora["r"], lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"], target_modules=lora["target_modules"],
    )
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, train_dataset=dataset, peft_config=lora_config,
        args=SFTConfig(
            **common_config(output, steps, seed, epochs, batch, accumulation, save_steps),
            learning_rate=project.config["training"]["sft_learning_rate"],
            max_length=None, completion_only_loss=True, loss_type="chunked_nll",
        ),
    )
    masked_tokens = supervised_tokens = 0
    for example, tokenized in zip(dataset, trainer.train_dataset, strict=True):
        prompt_ids = tokenizer.encode(example["prompt"], add_special_tokens=False)
        tokens = tokenized["input_ids"]
        boundary = len(prompt_ids)
        if tokens[:boundary] != prompt_ids or len(tokens) <= boundary:
            raise RuntimeError(f"Unaligned SFT completion boundary: {example['sample_id']}")
        expected = [-100] * boundary + tokens[boundary:]
        if tokenized["labels"] != expected:
            raise RuntimeError(f"Invalid SFT supervision mask: {example['sample_id']}")
        masked_tokens += boundary
        supervised_tokens += len(tokens) - boundary
    sample = trainer.train_dataset[0]
    if trainer.data_collator([sample])["labels"][0].tolist() != sample["labels"]:
        raise RuntimeError("The SFT collator changed the audited supervision labels")
    return run_training(trainer, output, {
        "split": "sft", "sample_ids": [row["sample_id"] for row in rows],
        "draft_outcomes": dict(outcomes),
        "loss_mask_checked": {
            "examples": len(rows), "masked_prompt_tokens": masked_tokens,
            "supervised_completion_tokens": supervised_tokens,
        },
    })


def train_dapo(project, output, adapter, *, limit, steps, epochs, batch, accumulation,
               save_steps, keep_bonus, server_url):
    seed = project.config["split"]["seed"]
    train = project.config["training"]
    group_size = train["num_generations"]
    accumulation = group_size if accumulation is None else accumulation
    if (batch * accumulation) % group_size:
        raise ValueError(f"DAPO batch-size × accumulation must be divisible by {group_size}")
    args = GRPOConfig(
        **common_config(output, steps, seed, epochs, batch, accumulation, save_steps),
        learning_rate=train["dapo_learning_rate"], num_generations=group_size,
        temperature=train["temperature"], top_p=project.config["generation"]["top_p"], top_k=0,
        beta=0.0, remove_unused_columns=False,
        loss_type="dapo", scale_rewards="group", epsilon=train["epsilon"], epsilon_high=train["epsilon_high"],
        mask_truncated_completions=True, max_completion_length=project.config["generation"]["revision_max_new_tokens"],
        use_vllm=bool(server_url), vllm_mode="server", vllm_server_base_url=server_url,
    )
    tokenizer = load_tokenizer(project)
    dataset, rows, drafts = make_examples(project, "grpo", limit, tokenizer)
    if len(dataset) < args.generation_batch_size // group_size:
        raise ValueError("DAPO sample limit is smaller than the number of groups per optimizer step")
    output = prepare_output(output)
    torch.manual_seed(seed)
    execution = ExecutionRollouts(project, rows, drafts, output, keep_bonus)
    model = load_model(project, adapter, trainable=True)
    trainer = DAPOTrainer(
        model=model, execution=execution, max_group_attempts=train["max_group_attempts"],
        processing_class=tokenizer, train_dataset=dataset, args=args,
    )
    stats = run_training(trainer, output, {
        "algorithm": "dapo", "split": "grpo", "sample_ids": [row["sample_id"] for row in rows],
        "starting_adapter": str(adapter),
        "starting_adapter_sha256": sha256_file(Path(adapter) / "adapter_model.safetensors"),
        "keep_bonus": keep_bonus, "sampling": "vLLM server" if server_url else "Transformers",
        "dynamic_sampling": {
            "max_attempts_per_required_group": train["max_group_attempts"],
            "groups_per_update": args.generation_batch_size // group_size,
            "overlong_buffer": execution.buffer,
        },
    })
    stats.update(execution.summary(stats["wall_seconds"]))
    write_json(output / "metrics.json", stats)
    return stats
