import json
from collections import Counter
from pathlib import Path
from time import monotonic, time_ns

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, Trainer, TrainingArguments

from .common import read_jsonl, sha256_file, write_json, write_text
from .inference import load_model, load_schemas, load_tokenizer, render_prompt
from .opd_alignment import SharedByteTokenAlignment
from .opd_teacher import opd_teacher_settings
from .prompts import revision_action, revision_messages
from .training import common_config, make_examples, prepare_output, run_training


def completion_mask(completion_ids, eos_ids):
    eos = torch.isin(completion_ids, completion_ids.new_tensor(eos_ids))
    return eos.cumsum(dim=-1) - eos.long() == 0


def response_reverse_kl(student_logits, teacher_logits, mask):
    if student_logits.shape != teacher_logits.shape or student_logits.shape[:2] != mask.shape:
        raise ValueError("OPD logits and completion mask must align")
    student = student_logits[mask].float().log_softmax(dim=-1)
    teacher = teacher_logits[mask].float().log_softmax(dim=-1)
    per_token = (student.exp() * (student - teacher)).sum(dim=-1)
    # Average over responses so long SQL does not dominate short answers.
    sums = per_token.new_zeros(mask.shape[0]).scatter_add_(0, mask.nonzero()[:, 0], per_token)
    return sums / mask.sum(dim=-1).clamp(min=1)


class OPDTrainer(Trainer):
    def __init__(self, *, teacher, rollout_path, sampling, eos_ids, alignment=None, **kwargs):
        super().__init__(**kwargs)
        self.model_accepts_loss_kwargs = False
        self.teacher = teacher.eval().requires_grad_(False)
        self.rollout_path = rollout_path
        self.sampling = sampling
        self.eos_ids = eos_ids
        self.alignment = alignment
        self.step_started = None

    def collate(self, examples):
        result = self.processing_class.pad(
            {"input_ids": [row["input_ids"] for row in examples]}, return_tensors="pt",
        )
        result["sample_ids"] = [row["sample_id"] for row in examples]
        if self.alignment is not None:
            result["teacher_prompts"] = [row["teacher_input_ids"] for row in examples]
        return result

    def restore_rollouts(self, step):
        lines = self.rollout_path.read_text().splitlines(keepends=True)
        prefix_length = 0
        completed_steps = set()
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            if row["policy_step"] >= step:
                break
            completed_steps.add(row["policy_step"])
            prefix_length += 1
        if completed_steps != set(range(step)):
            raise ValueError("OPD rollouts do not match the checkpoint's completed steps")
        if prefix_length != len(lines):
            archive = self.rollout_path.parent / "interrupted" / f"rollouts-after-step-{step}-{time_ns()}.jsonl"
            write_text(archive, "".join(lines[prefix_length:]))
            write_text(self.rollout_path, "".join(lines[:prefix_length]))

    def log(self, logs, start_time=None):
        if "loss" in logs and self.step_started is not None:
            logs = {**logs, "step_time": monotonic() - self.step_started}
            self.step_started = None
        super().log(logs, start_time)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        tokenizer = self.processing_class
        prompt_ids = inputs["input_ids"]
        prompt_mask = inputs["attention_mask"]
        started = monotonic()
        if self.step_started is None:
            self.step_started = started
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                sequences = self.accelerator.unwrap_model(model).generate(
                    input_ids=prompt_ids, attention_mask=prompt_mask,
                    eos_token_id=self.eos_ids, pad_token_id=tokenizer.pad_token_id,
                    use_cache=True, **self.sampling,
                )
        finally:
            model.train(was_training)

        prompt_width = prompt_ids.shape[1]
        completions = sequences[:, prompt_width:]
        if completions.shape[1] == 0:
            raise RuntimeError("The OPD student produced an empty generation batch")
        mask = completion_mask(completions, self.eos_ids)
        attention_mask = torch.cat((prompt_mask, mask.to(prompt_mask.dtype)), dim=-1)
        # The logit at the last prompt position predicts the first response token.
        positions = torch.arange(prompt_width - 1, sequences.shape[1] - 1, device=sequences.device)
        if self.alignment is None:
            with torch.no_grad():
                teacher_device = self.teacher.device
                teacher_logits = self.teacher(
                    input_ids=sequences.to(teacher_device), attention_mask=attention_mask.to(teacher_device),
                    logits_to_keep=positions.to(teacher_device), use_cache=False,
                ).logits
        output = model(
            input_ids=sequences, attention_mask=attention_mask, logits_to_keep=positions, use_cache=False,
        )
        completion_tokens = [ids[valid].tolist() for ids, valid in zip(completions, mask, strict=True)]
        texts = tokenizer.batch_decode(completion_tokens, skip_special_tokens=True)
        if self.alignment is None:
            aligned_counts = None
            per_response_kl = response_reverse_kl(output.logits, teacher_logits.to(output.logits.device), mask)
            loss = per_response_kl.mean()
        else:
            per_response_kl, aligned_counts = self.alignment.response_kl(
                output.logits, self.teacher, inputs["teacher_prompts"], completion_tokens, texts,
            )
            valid = torch.tensor(aligned_counts, device=output.logits.device) > 0
            loss = per_response_kl[valid].mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite OPD reverse-KL loss")
        elapsed = monotonic() - started
        with self.rollout_path.open("a", encoding="utf-8") as file:
            for index, (sample_id, ids, text, kl) in enumerate(zip(
                inputs["sample_ids"], completion_tokens, texts, per_response_kl.detach().tolist(), strict=True,
            )):
                record = {
                    "sample_id": sample_id, "policy_step": self.state.global_step,
                    "generated_tokens": len(ids), "finish_reason": "stop" if ids[-1] in self.eos_ids else "length",
                    "action": revision_action(text)[0], "response": text, "reverse_kl": kl,
                    "seconds": elapsed / len(completion_tokens),
                }
                if aligned_counts is not None:
                    record["aligned_completion_tokens"] = aligned_counts[index]
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        return (loss, output) if return_outputs else loss


def train_opd(project, output, adapter, teacher_path, *, limit, steps, epochs, batch, accumulation,
              save_steps, max_completion_length, resume_from_checkpoint, learning_rate=None, teacher_manifest=None):
    output = Path(output)
    if torch.cuda.device_count() < 2:
        raise RuntimeError("OPD requires two visible GPUs for student and teacher")
    torch.cuda.set_device(0)
    settings = opd_teacher_settings(project, teacher_manifest)
    cross_tokenizer = settings.get("alignment") == "shared_token_bytes"
    teacher_path = Path(teacher_path or project.root / settings["teacher_path"]).resolve()
    index = teacher_path / "model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(f"Download the configured teacher snapshot to {teacher_path} before training")
    for filename in ("config.json", "tokenizer.json", "chat_template.jinja", index.name):
        if sha256_file(teacher_path / filename) != settings["teacher_sha256"][filename]:
            raise ValueError(f"The OPD teacher file {filename} differs from the pinned snapshot")
    shards = set(json.loads(index.read_text())["weight_map"].values())
    missing = sorted(name for name in shards if not (teacher_path / name).is_file())
    if missing:
        raise FileNotFoundError(f"Missing OPD teacher weight shards: {', '.join(missing)}")

    tokenizer = load_tokenizer(project)
    teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_path, local_files_only=True)
    if not cross_tokenizer and tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
        raise ValueError("OPD requires identical vocabulary IDs")
    eos_ids = [tokenizer.convert_tokens_to_ids(name) for name in ("<|im_end|>", "<|endoftext|>")]
    seed = project.config["split"]["seed"]
    dataset, rows, drafts = make_examples(project, "grpo", limit, tokenizer)
    if limit is None and len(rows) != project.config["split"]["grpo"]:
        raise ValueError("The complete configured GRPO split is required for formal OPD")
    schemas = load_schemas(project)
    teacher_prompts = []
    for row, example in zip(rows, dataset, strict=True):
        messages = revision_messages(row, schemas[row["db_id"]], drafts[row["sample_id"]])
        teacher_prompt = render_prompt(teacher_tokenizer, messages)
        if cross_tokenizer:
            teacher_prompts.append(teacher_prompt)
        elif teacher_prompt != example["prompt"]:
            raise ValueError(f"Teacher and student render different OPD prefixes for {row['sample_id']}")
    prompts = list(dataset["prompt"])
    input_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    if teacher_manifest is not None and not cross_tokenizer:
        if teacher_tokenizer(prompts, add_special_tokens=False)["input_ids"] != input_ids:
            raise ValueError("Teacher and student tokenize the OPD prefixes differently")
    dataset = dataset.remove_columns("prompt").add_column("input_ids", input_ids)
    if cross_tokenizer:
        teacher_ids = teacher_tokenizer(teacher_prompts, add_special_tokens=False)["input_ids"]
        dataset = dataset.add_column("teacher_input_ids", teacher_ids)
    max_tokens = max_completion_length or settings["max_completion_length"]
    sampling = {
        "max_new_tokens": max_tokens, "do_sample": True, "top_k": 0,
        "temperature": project.config["generation"]["temperature"], "top_p": project.config["generation"]["top_p"],
    }
    args = TrainingArguments(
        **common_config(output, steps, seed, epochs, batch, accumulation, save_steps),
        learning_rate=settings["learning_rate"] if learning_rate is None else learning_rate,
        warmup_ratio=0.05, max_grad_norm=1.0,
        remove_unused_columns=False, train_sampling_strategy="group_by_length",
    )
    if args.world_size != 1 or args.device.index != 0:
        raise ValueError("Launch OPD in one process with the student on visible GPU 0")
    # Disable Trainer's single-process DataParallel; visible GPU 1 is reserved for the teacher.
    args._n_gpu = 1
    if resume_from_checkpoint is None:
        prepare_output(output)
    elif (resume_from_checkpoint.resolve().parent != output.resolve()
          or not (resume_from_checkpoint / "trainer_state.json").is_file()):
        raise ValueError("Resume from an OPD checkpoint inside the same run directory")
    torch.manual_seed(seed)
    student = load_model(project, adapter, trainable=True)
    teacher = AutoModelForImageTextToText.from_pretrained(
        teacher_path, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": 1},
    )
    alignment = None
    if cross_tokenizer:
        alignment = SharedByteTokenAlignment(tokenizer, teacher_tokenizer, student, teacher, eos_ids)
    elif student.config.get_text_config().vocab_size != teacher.config.get_text_config().vocab_size:
        raise ValueError("Teacher and student must have the same logit vocabulary size")
    torch.cuda.reset_peak_memory_stats(1)
    trainer = OPDTrainer(
        model=student, teacher=teacher, args=args, processing_class=tokenizer,
        train_dataset=dataset, rollout_path=output / "rollouts.jsonl", sampling=sampling, eos_ids=eos_ids,
        alignment=alignment,
    )
    trainer.data_collator = trainer.collate
    stats = run_training(trainer, output, {
        "algorithm": "opd_shared_token_reverse_kl" if cross_tokenizer else "opd_reverse_kl",
        "split": "grpo", "sample_ids": [row["sample_id"] for row in rows],
        "starting_adapter": str(adapter),
        "starting_adapter_sha256": sha256_file(Path(adapter) / "adapter_model.safetensors"),
        "teacher": settings["teacher_model"], "teacher_revision": settings["teacher_revision"],
        "teacher_sha256": settings["teacher_sha256"], "sampling": sampling,
        "enable_thinking": False, "eos_ids": eos_ids,
        "objective": (
            "response_mean_shared_byte_token_reverse_kl_with_residual"
            if cross_tokenizer else "response_mean_token_reverse_kl"
        ),
    }, resume_from_checkpoint=resume_from_checkpoint)
    rollouts = read_jsonl(trainer.rollout_path)
    stats.update(
        status="completed", trained_sample_count=len(rollouts),
        trained_unique_samples=len({row["sample_id"] for row in rollouts}),
        supervised_completion_tokens=sum(row["generated_tokens"] for row in rollouts),
        rollout_finish_reasons=dict(Counter(row["finish_reason"] for row in rollouts)),
        rollout_actions=dict(Counter(row["action"] for row in rollouts)),
        teacher_peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(1),
    )
    if cross_tokenizer:
        aligned = sum(row["aligned_completion_tokens"] for row in rollouts)
        stats["aligned_completion_tokens"] = aligned
        stats["alignment_coverage"] = aligned / stats["supervised_completion_tokens"]
    if resume_from_checkpoint is not None:
        losses = [row["loss"] for row in trainer.state.log_history if "loss" in row]
        stats["train_loss"] = sum(losses) / len(losses)
        stats.pop("train_steps_per_second", None)
        stats.pop("train_samples_per_second", None)
    write_json(output / "metrics.json", stats)
    return stats
