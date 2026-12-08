import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import lru_cache
from statistics import pvariance
from time import monotonic, time_ns

import torch
from peft.tuners.lora import LoraLayer
from transformers import TrainerCallback
from trl import GRPOTrainer
from trl.trainer.utils import split_tensor_dict

from .common import write_text
from .database import database_path, read_reference
from .prepare import reference_path
from .scoring import score_revision



MAX_SAMPLE_ROUNDS = 4


@dataclass
class RolloutCandidate:
    prompt_ids: list[int]
    completion_ids: list[int]
    logprobs: list[float] | None
    record: dict


@dataclass
class SampleRollout:
    row: dict
    candidates: list[RolloutCandidate | None]
    rounds: list[tuple[str, list[RolloutCandidate]]] = field(default_factory=list)
    status: str = "initial"
    task_variance: float = 0.0
    variance: float = 0.0

    def slots_to_sample(self):
        if self.status in {"initial", "zero_variance"}:
            return list(range(len(self.candidates)))
        return [slot for slot, candidate in enumerate(self.candidates)
                if candidate.record["finish_reason"] != "stop"]

    def finish_round(self, draws):
        trigger = self.status
        for candidate in draws:
            self.candidates[candidate.record["candidate_slot"]] = candidate
        records = [candidate.record for candidate in self.candidates]
        self.task_variance = pvariance(record["task_reward"] for record in records)
        self.variance = pvariance(record["reward"] for record in records)
        if any(record["execution_status"] == "infrastructure" for record in records):
            self.status = "infrastructure"
        elif any(record["finish_reason"] != "stop" for record in records):
            self.status = "truncated"
        elif self.task_variance == 0 or self.variance == 0:
            self.status = "zero_variance"
        else:
            self.status = "valid"
        for candidate in draws:
            candidate.record["round_status"] = self.status
        self.rounds.append((trigger, draws))


def execution_reward(rollout_reward, **_):
    return rollout_reward


class DAPOSamplingExhausted(Exception):
    def __init__(self, details):
        super().__init__("DAPO could not fill the next optimizer step")
        self.details = details


class TrainedGroups(TrainerCallback):
    def __init__(self):
        self.pending = []
        self.sample_counts = Counter()
        self.stop_after_update = False

    def on_step_end(self, args, state, control, **kwargs):
        self.sample_counts.update(self.pending)
        self.pending.clear()
        if self.stop_after_update:
            control.should_training_stop = True

    def summary(self, group_size):
        total = self.sample_counts.total()
        return {
            "trained_sample_occurrences": total,
            "trained_unique_samples": len(self.sample_counts),
            "trained_candidates": total * group_size,
        }


class ExecutionRollouts:
    def __init__(self, project, rows, drafts, output, keep_bonus, max_length=None):
        self.project = project
        self.rows = {row["sample_id"]: row for row in rows}
        self.drafts = drafts
        self.path = output / "rollouts.jsonl"
        self.keep_bonus = keep_bonus
        self.max_length = project.config["generation"]["revision_max_new_tokens"] if max_length is None else max_length
        self.buffer = project.config["training"]["overlong_buffer"]
        if not 0 < self.buffer < self.max_length:
            raise ValueError("DAPO overlong_buffer must be positive and below revision_max_new_tokens")
        self.cutoff = self.max_length - self.buffer
        self.timeout = project.config["sqlite"]["training_timeout_seconds"]
        self.root = project.database_root("grpo")
        self.groups = Counter()
        self.attempted_samples = Counter()
        self.actions = Counter()
        self.statuses = Counter()
        self.tokens = 0
        self.candidates = 0
        self.total_variance = 0.0
        self.resampling_rounds = Counter()
        self.resampled_candidates = 0
        self.resampled_groups = 0

    @lru_cache(maxsize=128)
    def reference(self, sample_id):
        return read_reference(reference_path(self.project, sample_id))

    def score_candidate(self, sample_id, text, ids, end_token_ids):
        row = self.rows[sample_id]
        draft = self.drafts[sample_id]
        database = database_path(self.root, row["db_id"])
        length = len(ids)
        stopped = bool(ids) and ids[-1] in end_token_ids
        finish_reason = "stop" if stopped else ("length" if length >= self.max_length else "no_eos")
        verdict = score_revision(
            database, draft, text, lambda: self.reference(sample_id), self.timeout, truncated=not stopped,
        )
        bonus = self.keep_bonus if verdict.action == "KEEP" and verdict.correct else 0.0
        task_reward = float(verdict.correct) + bonus
        penalty = -min(1.0, max(0, length - self.cutoff) / self.buffer) if stopped else -1.0
        return {
            "sample_id": sample_id, "db_id": row["db_id"], "action": verdict.action,
            "execution_status": verdict.status, "execution_seconds": verdict.seconds,
            "response": text, "draft_correct": draft["correct"],
            "execution_reward": int(verdict.correct), "keep_bonus": bonus,
            "task_reward": task_reward, "length_penalty": penalty, "reward": task_reward + penalty,
            "generated_tokens": length, "generation_max_new_tokens": self.max_length,
            "finish_reason": finish_reason,
        }

    def record_group(self, group, step, *, selectable):
        status = group.status
        if status == "valid":
            status = "selected" if selectable else "surplus"
        group_index = self.groups.total()
        active = {id(candidate) for candidate in group.candidates}
        with self.path.open("a", encoding="utf-8") as file:
            for round_index, (trigger, draws) in enumerate(group.rounds, 1):
                if round_index > 1:
                    self.resampling_rounds[trigger] += 1
                    self.resampled_candidates += len(draws)
                for candidate in draws:
                    record = candidate.record
                    in_final_group = id(candidate) in active
                    record.update(
                        group_index=group_index, step_before_update=step, sampling_round=round_index,
                        resampling_trigger=trigger, group_status=status, in_final_group=in_final_group,
                        selected_for_step=in_final_group and status == "selected",
                        task_reward_variance=group.task_variance, reward_variance=group.variance,
                    )
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    self.actions[record["action"]] += 1
                    self.statuses[record["execution_status"]] += 1
                    self.tokens += record["generated_tokens"]
                    self.candidates += 1
        self.resampled_groups += len(group.rounds) > 1
        self.groups[status] += 1
        self.attempted_samples[group.row["sample_id"]] += 1
        self.total_variance += group.variance
        if status == "infrastructure":
            raise RuntimeError(f"SQLite infrastructure failure in {self.path}")
        return status

    def summary(self, wall_seconds):
        total = sum(self.groups.values())
        zero = self.groups["zero_variance"]
        return {
            "rollout_candidates": self.candidates, "rollout_groups": total,
            "attempted_unique_samples": len(self.attempted_samples),
            "rollout_group_status": dict(self.groups), "zero_variance_groups": zero,
            "zero_variance_fraction": zero / total if total else 0.0,
            "mean_group_reward_variance": self.total_variance / total if total else 0.0,
            "rollout_generated_tokens": self.tokens,
            "rollout_tokens_per_training_second": self.tokens / wall_seconds if wall_seconds else 0.0,
            "rollout_actions": dict(self.actions), "rollout_execution_status": dict(self.statuses),
            "rollout_resampled_groups": self.resampled_groups,
            "rollout_resampled_candidates": self.resampled_candidates,
            "rollout_resampling_rounds": dict(self.resampling_rounds),
        }

    def restore(self, step, groups_per_step, group_size, *, coverage=False):
        with self.path.open(encoding="utf-8") as file:
            lines = list(file)
        groups = defaultdict(list)
        prefix_length = 0
        for line in lines:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                break
            if record["step_before_update"] >= step:
                break
            groups[record["group_index"]].append(record)
            prefix_length += 1
        if sorted(groups) != list(range(len(groups))):
            raise ValueError("DAPO rollout log has missing groups before the checkpoint")

        trained = Counter()
        preferences = defaultdict(list)
        trained_per_step = Counter()
        for records in groups.values():
            first = records[0]
            status = first["group_status"]
            before = first["step_before_update"]
            sample_id = first["sample_id"]
            preferences[before].append(sample_id)
            self.attempted_samples[sample_id] += 1
            if sum(record["in_final_group"] for record in records) != group_size:
                raise ValueError(f"Incomplete DAPO group before checkpoint at step {before}")
            if status == "selected":
                trained[sample_id] += 1
                trained_per_step[before] += 1
            self.groups[status] += 1
            self.total_variance += first["reward_variance"]
            retry_rounds = {}
            for record in records:
                self.actions[record["action"]] += 1
                self.statuses[record["execution_status"]] += 1
                self.tokens += record["generated_tokens"]
                self.candidates += 1
                if record["sampling_round"] > 1:
                    retry_rounds[record["sampling_round"]] = record["resampling_trigger"]
                    self.resampled_candidates += 1
            self.resampled_groups += bool(retry_rounds)
            self.resampling_rounds.update(retry_rounds.values())
        expected_steps = Counter({i: groups_per_step for i in range(step)})
        if coverage and len(self.attempted_samples) == len(self.rows) and step:
            tail_groups = trained_per_step[step - 1]
            if 0 < tail_groups < groups_per_step:
                expected_steps[step - 1] = tail_groups
        if trained_per_step != expected_steps:
            raise ValueError("DAPO rollout history does not match the completed checkpoint steps")
        if prefix_length < len(lines):
            archive = self.path.parent / "interrupted" / f"rollouts-after-step-{step}-{time_ns()}.jsonl"
            write_text(archive, "".join(lines[prefix_length:]))
            write_text(self.path, "".join(lines[:prefix_length]))
        sizes = [len(set(preferences[i][:groups_per_step])) for i in range(step)]
        return trained, sizes


class DAPOTrainer(GRPOTrainer):
    """Select full, informative prompt groups before handing the rollout to TRL 1.8."""

    def __init__(self, *, execution, max_group_attempts, rollout_groups_per_call=None,
                 cover_all_samples=False, score_workers=1, **kwargs):
        if kwargs["args"].world_size != 1:
            raise ValueError("DAPO supports one optimizer process and an optional separate vLLM server")
        if max_group_attempts < 1:
            raise ValueError("DAPO max_group_attempts must be positive")
        if rollout_groups_per_call is not None and rollout_groups_per_call < 1:
            raise ValueError("DAPO rollout_groups_per_call must be positive")
        self.execution = execution
        self.max_group_attempts = max_group_attempts
        self.rollout_groups_per_call = rollout_groups_per_call
        self.score_workers = score_workers
        self.rollout = None
        self.sampling_stop = None
        super().__init__(reward_funcs=execution_reward, rollout_func=self._selected_rollout, **kwargs)
        self.trained_groups = TrainedGroups()
        self.add_callback(self.trained_groups)
        self.sample_rng = random.Random(self.args.seed)
        self.pool = list(self.train_dataset.select_columns(["sample_id", "prompt"]))
        self.coverage_order = None
        if cover_all_samples:
            if self.num_generations % self.args.steps_per_generation:
                raise ValueError("Coverage DAPO requires num_generations divisible by steps_per_generation")
            self.coverage_order = self.pool.copy()
            self.sample_rng.shuffle(self.coverage_order)

    def coverage_summary(self):
        if getattr(self, "coverage_order", None) is None:
            return {}
        attempted = self.execution.attempted_samples
        unattempted = [row["sample_id"] for row in self.coverage_order if row["sample_id"] not in attempted]
        return {
            "coverage_target": len(self.coverage_order), "coverage_complete": not unattempted,
            "attempted_sample_ids": list(attempted), "unattempted_sample_ids": unattempted,
            "trained_sample_counts": dict(self.trained_groups.sample_counts),
        }

    def _run_epoch(self, *args, **kwargs):
        try:
            super()._run_epoch(*args, **kwargs)
        except DAPOSamplingExhausted as stop:
            self.sampling_stop = stop.details
            self.control.should_training_stop = True

    def restore_rollouts(self, step):
        target = self.args.generation_batch_size // self.num_generations
        coverage = getattr(self, "coverage_order", None) is not None
        trained, preference_sizes = self.execution.restore(step, target, self.num_generations, coverage=coverage)
        self.trained_groups.sample_counts.update(trained)
        if coverage:
            attempted = self.execution.attempted_samples
            expected = [row["sample_id"] for row in self.coverage_order[:len(attempted)]]
            if list(attempted) != expected or attempted.total() != len(attempted):
                raise ValueError("DAPO rollout history is not a prefix of the coverage order")
            if len(attempted) == len(self.coverage_order):
                raise ValueError("This checkpoint already covers the entire DAPO pool")
            return
        for preferred_count in preference_sizes:
            self.sample_rng.shuffle(list(range(len(self.pool) - preferred_count)))

    def _selected_rollout(self, prompts, trainer):
        # The parent gets the matching prompt rows and uses its own log-probability and loss computation.
        return self.rollout

    def _prepare_inputs(self, generation_batch):
        if not self.model.training:
            return super()._prepare_inputs(generation_batch)
        slices = self.args.steps_per_generation
        if self._buffered_inputs is None or self._step % (slices * self.num_iterations) == 0:
            generated = self._generate_and_score_completions(generation_batch)
            lengths = generated["prompt_mask"].sum(dim=1)
            order = lengths.argsort(stable=True)
            ordered = {
                key: value[order] if torch.is_tensor(value) and value.ndim > 0 else value
                for key, value in generated.items()
            }
            self._buffered_inputs = split_tensor_dict(ordered, slices)
        return self._buffered_inputs[self._step % slices]

    def _get_per_token_logps_and_entropies(
        self, model, input_ids, attention_mask, logits_to_keep, batch_size=None, **kwargs,
    ):
        # Prompts are left-padded and completions right-padded across the rollout.
        # Trim that shared padding on each text microbatch and restore the logprob shape.
        batch_size = batch_size or input_ids.shape[0]
        prompt_width = input_ids.shape[1] - logits_to_keep
        logprobs, entropies = [], []
        for ids, mask in zip(input_ids.split(batch_size), attention_mask.split(batch_size), strict=True):
            longest_prompt = int(mask[:, :prompt_width].sum(dim=1).max())
            completion_width = max(1, int(mask[:, prompt_width:].sum(dim=1).max()))
            start = prompt_width - longest_prompt
            end = prompt_width + completion_width
            values, entropy, _ = super()._get_per_token_logps_and_entropies(
                model, ids[:, start:end], mask[:, start:end], completion_width, **kwargs,
            )
            padding = (0, logits_to_keep - completion_width)
            logprobs.append(torch.nn.functional.pad(values, padding))
            if entropy is not None:
                entropies.append(torch.nn.functional.pad(entropy, padding))
        return torch.cat(logprobs), torch.cat(entropies) if entropies else None, None

    @torch.no_grad()
    def _sync_rollout_weights(self):
        # TRL merges and unmerges LoRA in place. A BF16 add/subtract round trip
        # can change the training model's frozen weights even without an update.
        started = monotonic()
        snapshots = []
        for layer in self.model.modules():
            if isinstance(layer, LoraLayer):
                base = layer.get_base_layer()
                snapshots.append((base.weight, base.weight.detach().clone()))
                if base.bias is not None and any(layer.lora_bias.values()):
                    snapshots.append((base.bias, base.bias.detach().clone()))
        try:
            self.vllm_generation.sync_weights()
        finally:
            for parameter, original in snapshots:
                parameter.copy_(original)
        self._last_loaded_step = self.state.global_step
        self._log_metric("dapo/weight_sync_seconds", monotonic() - started)

    def _draw_candidates(self, requests, num_generations, end_ids):
        prompts = [group.row["prompt"] for group, _ in requests]
        prompt_ids, images, fields = self._tokenize_prompts(prompts)
        if self.use_vllm:
            _, completion_ids, raw_logprobs, _ = self.vllm_generation.generate(
                prompt_ids, images, num_generations,
            )
            logprobs = [[values[0] for values in seq] for seq in raw_logprobs]
        else:
            completion_ids, logprobs = self._generate_single_turn(prompt_ids, images, fields)
        if len(completion_ids) != len(prompts) or (logprobs is not None and len(logprobs) != len(prompts)):
            raise RuntimeError("DAPO generation returned incomplete prompt groups")
        texts = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        def score_one(task):
            index, ((group, slot), text, ids) = task
            record = self.execution.score_candidate(group.row["sample_id"], text, ids, end_ids)
            record["candidate_slot"] = slot
            return RolloutCandidate(prompt_ids[index], ids, None if logprobs is None else logprobs[index], record)

        workers = min(self.score_workers, len(requests))
        with ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as executor:
            ordered_map = executor.map if executor else map
            return list(ordered_map(score_one, enumerate(zip(requests, texts, completion_ids, strict=True))))

    def _sample_groups(self, rows, end_ids):
        n = self.num_generations
        groups = [SampleRollout(row, [None] * n) for row in rows]
        pending = list(range(len(groups)))
        for _ in range(MAX_SAMPLE_ROUNDS):
            jobs = {n: [], 1: []}
            draws = {index: [] for index in pending}
            for index in pending:
                slots = groups[index].slots_to_sample()
                jobs[n if len(slots) == n else 1].extend((index, slot) for slot in slots)
            for num_generations, batch in jobs.items():
                if batch:
                    candidates = self._draw_candidates([(groups[i], slot) for i, slot in batch], num_generations, end_ids)
                    for (index, _), candidate in zip(batch, candidates, strict=True):
                        draws[index].append(candidate)
            for index in pending:
                group = groups[index]
                group.finish_round(draws[index])
                if group.status == "infrastructure":
                    self.execution.record_group(group, self.state.global_step, selectable=False)
            pending = [index for index in pending if groups[index].status in {"zero_variance", "truncated"}]
            if not pending:
                break
        return groups

    def _generate_and_score_completions(self, inputs):
        n = self.num_generations
        if len(inputs) != self.args.generation_batch_size:
            raise RuntimeError("DAPO expected one complete generation batch per optimizer step")
        preferred = inputs[::n]
        for start, row in enumerate(preferred):
            if any(candidate["sample_id"] != row["sample_id"] for candidate in inputs[start * n:(start + 1) * n]):
                raise RuntimeError("DAPO received a split prompt group from the TRL sampler")
        target = len(preferred)
        coverage = getattr(self, "coverage_order", None) is not None
        if coverage:
            cursor = len(self.execution.attempted_samples)
            pending = list(reversed(self.coverage_order[cursor:]))
            budget = len(pending)
        else:
            budget = target * self.max_group_attempts
            seen = {row["sample_id"] for row in preferred}
            replacements = [row for row in self.pool if row["sample_id"] not in seen]
            self.sample_rng.shuffle(replacements)
            pending = list(reversed(replacements)) + list(reversed(preferred))
        selected = []
        selected_sample_ids = []
        rollout = {"prompt_ids": [], "completion_ids": [], "logprobs": None, "rollout_reward": []}
        outcomes = Counter()
        end_ids = {self._tokenizer.eos_token_id, self._tokenizer.pad_token_id}
        if self.use_vllm and self._last_loaded_step != self.state.global_step:
            self._sync_rollout_weights()

        started = monotonic()
        while len(selected) < len(inputs) and pending and sum(outcomes.values()) < budget:
            missing = (len(inputs) - len(selected)) // n
            count = min(self.rollout_groups_per_call or missing, len(pending), budget - sum(outcomes.values()))
            if coverage:
                count = min(count, missing)
            group_rows = [pending.pop() for _ in range(count)]
            for group in self._sample_groups(group_rows, end_ids):
                status = self.execution.record_group(group, self.state.global_step, selectable=len(selected) < len(inputs))
                outcomes[status] += 1
                if status == "selected":
                    row = group.row
                    selected_sample_ids.append(row["sample_id"])
                    selected.extend(dict(row) for _ in range(n))
                    for candidate in group.candidates:
                        rollout["prompt_ids"].append(candidate.prompt_ids)
                        rollout["completion_ids"].append(candidate.completion_ids)
                        rollout["rollout_reward"].append(candidate.record["reward"])
                        if candidate.logprobs is not None:
                            if rollout["logprobs"] is None:
                                rollout["logprobs"] = []
                            rollout["logprobs"].append(candidate.logprobs)

        attempts = sum(outcomes.values())
        if (coverage and not selected) or (not coverage and len(selected) != len(inputs)):
            raise DAPOSamplingExhausted({
                "next_optimizer_step": self.state.global_step + 1,
                "required_groups": target,
                "selected_groups": outcomes["selected"],
                "attempted_groups": attempts,
                "attempt_budget": budget,
                "exhausted": "candidate_pool" if coverage or attempts != budget else "attempt_budget",
                "remaining_pool_groups": len(pending),
                "group_outcomes": dict(outcomes),
                "discarded_selected_sample_ids": selected_sample_ids,
                "rollouts_path": str(self.execution.path),
            })
        if coverage:
            self.trained_groups.stop_after_update = not pending
            self._log_metric("dapo/attempted_unique_samples", len(self.execution.attempted_samples))
        self._log_metric("sqlite/zero_variance_fraction", outcomes["zero_variance"] / attempts)
        self._log_metric("dapo/attempted_groups", attempts)
        self._log_metric("dapo/selected_groups", outcomes["selected"])
        self._log_metric("dapo/surplus_groups", outcomes["surplus"])
        self._log_metric("dapo/truncated_group_fraction", outcomes["truncated"] / attempts)
        self._log_metric("dapo/rollout_seconds", monotonic() - started)
        self.rollout = rollout
        try:
            results = super()._generate_and_score_completions(selected)
        finally:
            self.rollout = None
        self.trained_groups.pending.extend(selected_sample_ids)
        return results
