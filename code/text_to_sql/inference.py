import json
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from .common import read_jsonl, sha256_file, write_json, write_jsonl
from .database import QueryResult, database_path, matches_reference, read_reference, run_query, write_reference
from .prepare import reference_path
from .prompts import DRAFT_SYSTEM, draft_messages, draft_sql


def load_tokenizer(project):
    tokenizer = AutoTokenizer.from_pretrained(project.path("model"), local_files_only=True)
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(project, adapter=None, *, trainable=False):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Qwen generation and training require a CUDA GPU with BF16 support")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        project.path("model"), local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": torch.cuda.current_device()},
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    return model.train() if trainable else model.eval()


def render_prompt(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def load_schemas(project):
    path = project.path("artifacts") / "splits" / "schemas.json"
    return json.loads(path.read_text(encoding="utf-8"))


def sampling_options(project):
    settings = project.config["generation"]
    return {"do_sample": True, "temperature": settings["temperature"], "top_p": settings["top_p"], "top_k": 0}


def generate(model, tokenizer, prompts, *, max_new_tokens, max_prompt_tokens, sampling,
             batch_token_budget=None, group_by_length=False):
    batch_token_budget = max_prompt_tokens if batch_token_budget is None else batch_token_budget
    token_lengths = [len(ids) for ids in tokenizer(prompts, add_special_tokens=False).input_ids]
    if max(token_lengths) > max_prompt_tokens:
        raise ValueError(f"Prompt length {max(token_lengths)} exceeds configured limit {max_prompt_tokens}")
    order = list(range(len(prompts)))
    if group_by_length:
        order.sort(key=token_lengths.__getitem__)
    responses = [None] * len(prompts)
    start = 0
    while start < len(prompts):
        end = start + 1
        longest = token_lengths[order[start]]
        while end < len(prompts):
            next_longest = max(longest, token_lengths[order[end]])
            if (next_longest + max_new_tokens) * (end + 1 - start) > batch_token_budget:
                break
            longest = next_longest
            end += 1
        indices = order[start:end]
        batch = [prompts[index] for index in indices]
        for index, response in zip(indices, generate_batch(model, tokenizer, batch, max_new_tokens, sampling),
                                   strict=True):
            responses[index] = response
        start = end
    return responses


def generate_batch(model, tokenizer, prompts, max_new_tokens, sampling):
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    prompt_lengths = encoded.attention_mask.sum(dim=1).tolist()
    encoded = encoded.to(model.device)
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    started = time.monotonic()
    with torch.inference_mode():
        output = model.generate(
            **encoded, **sampling, max_new_tokens=max_new_tokens, use_cache=True, pad_token_id=tokenizer.pad_token_id,
        )
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    elapsed = time.monotonic() - started
    generated_ids = output[:, encoded.input_ids.shape[1]:].tolist()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    responses = []
    for prompt_length, tokens in zip(prompt_lengths, generated_ids, strict=True):
        stop = next((i + 1 for i, token in enumerate(tokens) if token in eos_ids), None)
        finish_reason = "stop" if stop is not None or len(tokens) < max_new_tokens else "length"
        tokens = tokens[:stop]
        responses.append({
            "response": tokenizer.decode(tokens, skip_special_tokens=True),
            "prompt_tokens": prompt_length,
            "generated_tokens": len(tokens),
            "generation_max_new_tokens": max_new_tokens,
            "finish_reason": finish_reason,
            "generation_seconds": elapsed / len(prompts),
        })
    return responses


def reference_rows(project, split, row):
    path = reference_path(project, row["sample_id"])
    if path.is_file():
        return read_reference(path)
    if split != "final":
        raise FileNotFoundError(path)
    result = run_query(
        database_path(project.database_root(split), row["db_id"]), row["SQL"],
        timeout=project.config["sqlite"]["timeout_seconds"], preview_rows=0,
    )
    if result.status != "ok":
        raise RuntimeError(f"Gold SQL {row['sample_id']} failed: {result.status} {result.error}")
    write_reference(path, result)
    return result.rows


def draft_dir(project, split):
    return project.path("artifacts") / "drafts" / "top-p" / split


def draft_contract(project, split):
    settings = project.config["generation"]
    return {
        "model_revision": project.config["model"]["revision"],
        "split_sha256": sha256_file(project.split(split)),
        "schema_sha256": sha256_file(project.path("artifacts") / "splits" / "schemas.json"),
        "draft_system": DRAFT_SYSTEM,
        "enable_thinking": False, "decoding": "top_p",
        "sampling": sampling_options(project), "sampling_seed": project.config["split"]["seed"],
        "max_new_tokens": settings["draft_max_new_tokens"],
        "max_prompt_tokens": settings["max_prompt_tokens"],
        "sqlite": project.config["sqlite"],
    }


def read_draft_shard(path, expected, settings):
    old_limit = settings["max_new_tokens"]
    if old_limit > expected["max_new_tokens"] or settings != {**expected, "max_new_tokens": old_limit}:
        raise ValueError(f"Draft cache settings have changed: {path}")
    drafts = {}
    for row in read_jsonl(path):
        sample_id = row["sample_id"]
        if sample_id in drafts:
            raise ValueError(f"Duplicate frozen draft {sample_id}")
        limit = row.setdefault("generation_max_new_tokens", old_limit)
        if limit > expected["max_new_tokens"]:
            raise ValueError(f"Draft {sample_id} used a greater token limit than configured")
        # Historical rows did not record EOS. Only rows below the old cap are safe to reuse.
        row.setdefault("finish_reason", "legacy_limit" if row["generated_tokens"] >= limit else "stop")
        drafts[sample_id] = row
    return drafts


def needs_longer_draft(row, limit):
    return row["finish_reason"] in {"length", "legacy_limit"} and row["generation_max_new_tokens"] < limit


def load_drafts(project, split):
    directory = draft_dir(project, split)
    expected = draft_contract(project, split)
    drafts = {}
    for path in sorted(directory.glob("*.jsonl")):
        contract = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        for sample_id, row in read_draft_shard(path, expected, contract["settings"]).items():
            if sample_id in drafts:
                raise ValueError(f"Duplicate frozen draft {sample_id}")
            drafts[sample_id] = row
    return {sample_id: row for sample_id, row in drafts.items()
            if not needs_longer_draft(row, expected["max_new_tokens"])}


def score_draft(project, split, row, response):
    sql = None
    if response["finish_reason"] == "length":
        result = QueryResult("truncated", 0.0, "Generation reached the token limit before EOS")
    else:
        sql = draft_sql(response["response"])
        db = database_path(project.database_root(split), row["db_id"])
        sqlite_settings = project.config["sqlite"]
        result = run_query(
            db, sql, timeout=sqlite_settings["timeout_seconds"],
            preview_rows=sqlite_settings["preview_rows"],
        )
    if result.status == "infrastructure":
        raise RuntimeError(f"Draft query {row['sample_id']} hit an infrastructure error: {result.error}")
    return {
        "sample_id": row["sample_id"], "db_id": row["db_id"], "sql": sql, **response,
        "feedback": result.feedback(), "execution_seconds": result.seconds,
        "correct": result.status == "ok" and matches_reference(result, reference_rows(project, split, row)),
    }


def generate_drafts(project, split, limit, shards, shard_index, batch_size,
                    batch_token_budget=None, group_by_length=False):
    all_rows = read_jsonl(project.split(split))
    rows = all_rows[:limit][shard_index::shards]
    if not rows:
        raise ValueError("Draft shard has no rows")
    directory = draft_dir(project, split)
    path = directory / f"shard-{shard_index:02d}-of-{shards:02d}.jsonl"
    meta_path = path.with_suffix(".json")
    settings = draft_contract(project, split)
    shard = {"shard_index": shard_index, "shards": shards}
    if meta_path.exists():
        actual = json.loads(meta_path.read_text(encoding="utf-8"))
        old_settings = actual["settings"]
        if actual != {**shard, "settings": old_settings}:
            raise ValueError(f"Incompatible frozen-draft cache at {meta_path}")
        existing = read_draft_shard(path, settings, old_settings) if path.exists() else {}
    else:
        if path.exists():
            raise FileNotFoundError(f"Missing frozen-draft metadata at {meta_path}")
        write_json(meta_path, {**shard, "settings": settings})
        existing = {}
    pending = []
    for row in rows:
        cached = existing.get(row["sample_id"])
        if cached is None or needs_longer_draft(cached, settings["max_new_tokens"]):
            pending.append(row)
    if not pending:
        return path

    schemas = load_schemas(project)
    tokenizer = load_tokenizer(project)
    model = load_model(project)
    torch.manual_seed(settings["sampling_seed"])
    with ThreadPoolExecutor(max_workers=4) as executor:
        for index in range(0, len(pending), batch_size):
            batch = pending[index:index + batch_size]
            prompts = [render_prompt(tokenizer, draft_messages(row, schemas[row["db_id"]])) for row in batch]
            responses = generate(
                model, tokenizer, prompts, max_new_tokens=settings["max_new_tokens"],
                max_prompt_tokens=settings["max_prompt_tokens"],
                sampling=settings["sampling"],
                batch_token_budget=batch_token_budget,
                group_by_length=group_by_length,
            )
            scores = [
                executor.submit(score_draft, project, split, row, response)
                for row, response in zip(batch, responses, strict=True)
            ]
            for future in scores:
                score = future.result()
                existing[score["sample_id"]] = score
            write_jsonl(path, (existing[row["sample_id"]] for row in all_rows if row["sample_id"] in existing))
            print(f"{split} {shard_index}/{shards}: {len(existing)} frozen drafts", flush=True)
    return path
