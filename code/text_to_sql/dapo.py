import json
import random
from collections import Counter
from functools import lru_cache
from statistics import pvariance

from trl import GRPOTrainer

from .database import database_path, read_reference
from .prepare import reference_path
from .scoring import score_revision


def execution_reward(rollout_reward, **_):
    return rollout_reward


class ExecutionRollouts:
    def __init__(self, project, rows, drafts, output, keep_bonus):
        self.project = project
        self.rows = {row["sample_id"]: row for row in rows}
        self.drafts = drafts
        self.path = output / "rollouts.jsonl"
        self.keep_bonus = keep_bonus
        self.max_length = project.config["generation"]["revision_max_new_tokens"]
        self.buffer = project.config["training"]["overlong_buffer"]
        if not 0 < self.buffer < self.max_length:
            raise ValueError("DAPO overlong_buffer must be positive and below revision_max_new_tokens")
        self.cutoff = self.max_length - self.buffer
        self.timeout = project.config["sqlite"]["training_timeout_seconds"]
        self.root = project.database_root("grpo")
        self.groups = Counter()
        self.actions = Counter()
        self.statuses = Counter()
        self.tokens = 0
        self.candidates = 0
        self.total_variance = 0.0

    @lru_cache(maxsize=128)
    def reference(self, sample_id):
        return read_reference(reference_path(self.project, sample_id))

    def score_group(self, sample_id, texts, completion_ids, end_token_ids, step):
        row = self.rows[sample_id]
        draft = self.drafts[sample_id]
        database = database_path(self.root, row["db_id"])
        records = []
        for text, ids in zip(texts, completion_ids, strict=True):
            length = len(ids)
            stopped = bool(ids) and ids[-1] in end_token_ids
            finish_reason = "stop" if stopped else ("length" if length >= self.max_length else "no_eos")
            verdict = score_revision(
                database, draft, text, lambda: self.reference(sample_id), self.timeout, truncated=not stopped,
            )
            bonus = self.keep_bonus if verdict.action == "KEEP" and verdict.correct else 0.0
            task_reward = float(verdict.correct) + bonus
            penalty = -min(1.0, max(0, length - self.cutoff) / self.buffer) if stopped else -1.0
            records.append({
                "group_index": sum(self.groups.values()), "step_before_update": step,
                "sample_id": sample_id, "db_id": row["db_id"], "action": verdict.action,
                "execution_status": verdict.status, "execution_seconds": verdict.seconds,
                "response": text, "draft_correct": draft["correct"],
                "execution_reward": int(verdict.correct), "keep_bonus": bonus,
                "task_reward": task_reward, "length_penalty": penalty, "reward": task_reward + penalty,
                "generated_tokens": length, "generation_max_new_tokens": self.max_length,
                "finish_reason": finish_reason,
            })
        task_variance = pvariance(record["task_reward"] for record in records)
        variance = pvariance(record["reward"] for record in records)
        if any(record["execution_status"] == "infrastructure" for record in records):
            status = "infrastructure"
        elif any(record["finish_reason"] != "stop" for record in records):
            status = "truncated"
        elif task_variance == 0 or variance == 0:
            status = "zero_variance"
        else:
            status = "selected"
        with self.path.open("a", encoding="utf-8") as file:
            for record in records:
                record.update(group_status=status, task_reward_variance=task_variance, reward_variance=variance)
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.groups[status] += 1
        self.actions.update(record["action"] for record in records)
        self.statuses.update(record["execution_status"] for record in records)
        self.tokens += sum(record["generated_tokens"] for record in records)
        self.candidates += len(records)
        self.total_variance += variance
        if status == "infrastructure":
            raise RuntimeError(f"SQLite infrastructure failure in {self.path}")
        return status, [record["reward"] for record in records]

    def summary(self, wall_seconds):
        total = sum(self.groups.values())
        zero = self.groups["zero_variance"]
        return {
            "rollout_candidates": self.candidates, "rollout_groups": total,
            "rollout_group_status": dict(self.groups), "zero_variance_groups": zero,
            "zero_variance_fraction": zero / total,
            "mean_group_reward_variance": self.total_variance / total,
            "rollout_generated_tokens": self.tokens,
            "rollout_tokens_per_training_second": self.tokens / wall_seconds,
            "rollout_actions": dict(self.actions), "rollout_execution_status": dict(self.statuses),
        }


class DAPOTrainer(GRPOTrainer):
    """Select full, informative prompt groups before handing the rollout to TRL 1.8."""

    def __init__(self, *, execution, max_group_attempts, **kwargs):
        if kwargs["args"].world_size != 1:
            raise ValueError("DAPO supports one optimizer process and an optional separate vLLM server")
        if max_group_attempts < 1:
            raise ValueError("DAPO max_group_attempts must be positive")
        self.execution = execution
        self.max_group_attempts = max_group_attempts
        self.rollout = None
        super().__init__(reward_funcs=execution_reward, rollout_func=self._selected_rollout, **kwargs)
        self.sample_rng = random.Random(self.args.seed)
        self.pool = list(self.train_dataset.select_columns(["sample_id", "prompt"]))

    def _selected_rollout(self, prompts, trainer):
        # The parent gets the matching prompt rows and uses its own log-probability and loss computation.
        return self.rollout

    def _generate_and_score_completions(self, inputs):
        n = self.num_generations
        if len(inputs) != self.args.generation_batch_size:
            raise RuntimeError("DAPO expected one complete generation batch per optimizer step")
        preferred = inputs[::n]
        for start, row in enumerate(preferred):
            if any(candidate["sample_id"] != row["sample_id"] for candidate in inputs[start * n:(start + 1) * n]):
                raise RuntimeError("DAPO received a split prompt group from the TRL sampler")
        target = len(preferred)
        budget = target * self.max_group_attempts
        seen = {row["sample_id"] for row in preferred}
        replacements = [row for row in self.pool if row["sample_id"] not in seen]
        self.sample_rng.shuffle(replacements)
        pending = list(reversed(replacements)) + list(reversed(preferred))
        selected = []
        rollout = {"prompt_ids": [], "completion_ids": [], "logprobs": None, "rollout_reward": []}
        outcomes = Counter()
        end_ids = {self._tokenizer.eos_token_id, self._tokenizer.pad_token_id}

        while len(selected) < len(inputs) and pending and sum(outcomes.values()) < budget:
            count = min((len(inputs) - len(selected)) // n, len(pending), budget - sum(outcomes.values()))
            group_rows = [pending.pop() for _ in range(count)]
            prompts = [row["prompt"] for row in group_rows for _ in range(n)]
            prompt_ids, images, fields = self._tokenize_prompts(prompts)
            completion_ids, logprobs = self._generate_single_turn(prompt_ids, images, fields)
            texts = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
            if len(completion_ids) != len(prompts) or (logprobs is not None and len(logprobs) != len(prompts)):
                raise RuntimeError("DAPO generation returned incomplete prompt groups")
            for index, row in enumerate(group_rows):
                group = slice(index * n, (index + 1) * n)
                status, rewards = self.execution.score_group(
                    row["sample_id"], texts[group], completion_ids[group], end_ids, self.state.global_step,
                )
                outcomes[status] += 1
                if status == "selected":
                    selected.extend(dict(row) for _ in range(n))
                    rollout["prompt_ids"].extend(prompt_ids[group])
                    rollout["completion_ids"].extend(completion_ids[group])
                    rollout["rollout_reward"].extend(rewards)
                    if logprobs is not None:
                        if rollout["logprobs"] is None:
                            rollout["logprobs"] = []
                        rollout["logprobs"].extend(logprobs[group])

        attempts = sum(outcomes.values())
        if len(selected) != len(inputs):
            raise RuntimeError(
                f"DAPO could not fill optimizer step {self.state.global_step + 1}: "
                f"{outcomes['selected']}/{target} informative groups after {attempts} attempts "
                f"({dict(outcomes)}); see {self.execution.path}"
            )
        self._log_metric("sqlite/zero_variance_fraction", outcomes["zero_variance"] / attempts)
        self._log_metric("dapo/attempted_groups", attempts)
        self._log_metric("dapo/selected_groups", outcomes["selected"])
        self._log_metric("dapo/truncated_group_fraction", outcomes["truncated"] / attempts)
        self.rollout = rollout
        try:
            return super()._generate_and_score_completions(selected)
        finally:
            self.rollout = None
