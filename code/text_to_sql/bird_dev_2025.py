import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

from .common import BIRD_DEV_DATABASES, LEGACY_DEV_DATABASES, read_jsonl, sha256_file, write_json, write_jsonl
from .database import QueryResult, database_path, matches_reference, read_reference, run_query
from .evaluate import evaluation_metrics, official_ex, ratio
from .opd_teacher import opd_teacher_settings
from .prompts import DRAFT_SYSTEM, REVISION_SYSTEM, draft_messages, draft_sql, revision_messages
from .scoring import score_revision


NAME = "bird-dev-2025-11-06"
QUESTION_COUNT = 1534
SHARDS = 2


def load_benchmark(project, output):
    baseline = project.path("artifacts") / NAME
    output = Path(output)
    if output.resolve() == baseline.resolve():
        raise ValueError("Choose an output directory separate from the frozen benchmark")
    summary = json.loads((baseline / "summary.json").read_text())
    data = project.root / "data" / NAME / "dev_sqlite.json"
    source = json.loads((data.parent / "manifest.json").read_text())
    frozen_path = baseline / "draft" / "predictions.jsonl"
    frozen = read_jsonl(frozen_path)
    rows = sorted(json.loads(data.read_text()), key=lambda row: row["question_id"])
    if (source != summary["source"] or sha256_file(data) != source["sha256"]
            or len(rows) != QUESTION_COUNT or len(frozen) != QUESTION_COUNT):
        raise ValueError("BIRD question file or frozen draft benchmark differs from the pinned evaluation")
    baseline_ex = summary["methods"]["draft"]["official_execution_accuracy"]
    if (sum(row["draft_correct"] for row in frozen) != baseline_ex["numerator"]
            or baseline_ex["denominator"] != QUESTION_COUNT):
        raise ValueError("Frozen drafts do not reproduce the saved baseline accuracy")
    for index, (row, prior) in enumerate(zip(rows, frozen, strict=True)):
        if (row["question_id"], row["db_id"], prior["sample_id"]) != (
            index, prior["db_id"], f"bird-dev-20251106-{index:04d}",
        ) or prior["question_id"] != index or prior["action"] != "DRAFT":
            raise ValueError(f"BIRD questions and frozen drafts are misaligned at row {index}")

    inference = summary["inference"]
    database_root = str(project.path("dev_databases").relative_to(project.root))
    recorded_root = summary["database_root"]
    same_databases = database_root == recorded_root or (
        database_root == BIRD_DEV_DATABASES and recorded_root == LEGACY_DEV_DATABASES
    )
    if (inference["model_revision"] != project.config["model"]["revision"]
            or inference["generation"] != project.config["generation"]
            or inference["draft_system"] != DRAFT_SYSTEM
            or inference["revision_system"] != REVISION_SYSTEM
            or inference["backend_version"] != version("vllm")
            or inference["shards"] != SHARDS
            or inference["sampling_seed"] != project.config["split"]["seed"]
            or summary["candidate_sqlite_timeout_seconds"] != project.config["sqlite"]["timeout_seconds"]
            or not same_databases):
        raise ValueError("Use the same model, runtime and scoring configuration as the frozen BIRD benchmark")
    schema_path = project.path("artifacts") / "splits" / "schemas.json"
    contract = {
        "benchmark": summary["benchmark"], "size": QUESTION_COUNT, "source": source, "inference": inference,
        "frozen_drafts_sha256": sha256_file(frozen_path), "schema_sha256": sha256_file(schema_path),
        "candidate_sqlite_timeout_seconds": summary["candidate_sqlite_timeout_seconds"],
    }
    return baseline, summary, rows, frozen, contract


def evaluate_bird_dev_2025(project, output, dapo_adapter, opd_adapter, shard, *, teacher_manifest=None):
    baseline, summary, rows, frozen, contract = load_benchmark(project, output)
    teacher = opd_teacher_settings(project, teacher_manifest)
    opd_name = teacher.get("evaluation_name", "opd-qwen36-27b")
    opd_algorithm = "opd_shared_token_reverse_kl" if teacher.get("alignment") == "shared_token_bytes" else "opd_reverse_kl"
    if teacher_manifest:
        contract["opd_teacher"] = {"model": teacher["teacher_model"], "revision": teacher["teacher_revision"],
                                   "algorithm": opd_algorithm, "metadata_sha256": teacher["teacher_sha256"]}
    adapters = {}
    if dapo_adapter is not None:
        adapters["dapo-binary-coverage"] = Path(dapo_adapter)
    adapters[opd_name] = Path(opd_adapter)
    contract["adapter_sha256"] = {}
    total = project.config["split"]["grpo"]
    expected_ids = {row["sample_id"] for row in read_jsonl(project.split("grpo"))}
    for name, adapter in adapters.items():
        training_run = adapter
        if name == opd_name and adapter.name.startswith("checkpoint-"):
            state = json.loads((adapter / "trainer_state.json").read_text())
            if state["epoch"] < 1 or adapter.name != f"checkpoint-{state['global_step']}":
                raise ValueError("The OPD checkpoint must cover at least one full epoch")
            training_run = adapter.parent
        metrics = json.loads((training_run / "metrics.json").read_text())
        run = json.loads((training_run / "run_config.json").read_text())
        complete = metrics.get("status") == "completed" and metrics.get("effective_update")
        if name == "dapo-binary-coverage":
            complete = (
                complete and metrics.get("coverage_complete") and metrics.get("coverage_target") == total
                and metrics.get("attempted_unique_samples") == total
                and set(metrics["attempted_sample_ids"]) == expected_ids
                and run.get("algorithm") == "dapo" and run.get("keep_bonus") == 0
            )
        else:
            complete = (complete and metrics.get("trained_unique_samples") == total
                        and run.get("algorithm") == opd_algorithm
                        and run.get("teacher") == teacher["teacher_model"]
                        and run.get("teacher_revision") == teacher["teacher_revision"]
                        and run.get("teacher_sha256") == teacher["teacher_sha256"])
        if not complete or set(run["sample_ids"]) != expected_ids or len(expected_ids) != total:
            raise ValueError(f"The full stage training must be completed before evaluating {name}")
        contract["adapter_sha256"][name] = sha256_file(adapter / "adapter_model.safetensors")

    output = Path(output)
    if shard is not None:
        return run_shard(project, baseline, output, adapters, contract, shard, rows[shard::SHARDS], frozen[shard::SHARDS])

    return summarize(output, summary, frozen, contract, adapters)


def evaluate_bird_teacher(project, output, shard, *, model, revision, teacher_path, hashes):
    baseline, summary, rows, frozen, contract = load_benchmark(project, output)
    output = Path(output)
    teacher_path = Path(teacher_path).resolve()
    for filename, expected in hashes.items():
        if sha256_file(teacher_path / filename) != expected:
            raise ValueError(f"Teacher snapshot does not match the recorded digest for {filename}")
    contract["teacher"] = {"model": model, "revision": revision, "metadata_sha256": hashes}
    contract["teacher_inference"] = {"dtype": "bfloat16", "enable_thinking": False, "generation_config": "vllm"}
    methods = {"teacher-revision": None, "teacher-direct": None}
    if shard is not None:
        return run_shard(
            project, baseline, output, methods, contract, shard, rows[shard::SHARDS], frozen[shard::SHARDS],
            teacher_path=teacher_path,
        )
    return summarize(output, summary, frozen, contract, methods)


def summarize(output, summary, frozen, contract, methods):
    comparisons = {}
    for part in range(SHARDS):
        path = output / "shards" / str(part) / "run_config.json"
        if json.loads(path.read_text()) != contract:
            raise ValueError(f"BIRD shard {part} has a different run configuration")
    for name in methods:
        records = sorted(
            [record for part in range(SHARDS)
             for record in read_jsonl(output / "shards" / str(part) / f"{name}.jsonl")],
            key=lambda record: record["question_id"],
        )
        if [row["sample_id"] for row in records] != [row["sample_id"] for row in frozen]:
            raise ValueError(f"BIRD shard results for {name} must cover all 1,534 questions once")
        fields = ("draft_sql", "draft_feedback", "draft_correct", "reference_status")
        if name != "teacher-direct" and any(
            any(row[k] != base[k] for k in fields) for row, base in zip(records, frozen, strict=True)
        ):
            raise ValueError(f"Frozen drafts changed during {name} evaluation")
        metrics = evaluation_metrics(records)
        if name == "teacher-direct":
            for key in ("repair_rate", "executable_wrong_repair_rate", "regression_rate"):
                del metrics[key]
        metrics["official_execution_accuracy"] = metrics["execution_accuracy"]
        metrics["by_difficulty"] = {}
        for difficulty in ("simple", "moderate", "challenging"):
            subset = [row for row in records if row["difficulty"] == difficulty]
            metrics["by_difficulty"][difficulty] = ratio(sum(row["official_ex"] for row in subset), len(subset))
        metrics["reference_timeout_question_ids"] = [
            row["question_id"] for row in records if row["reference_status"] != "ok"
        ]
        metrics["local_official_disagreement_ids"] = [
            row["question_id"] for row in records if bool(row["official_ex"]) != row["final_local_correct"]
        ]
        if "adapter_sha256" in contract:
            metrics["adapter_sha256"] = contract["adapter_sha256"][name]
        write_jsonl(output / name / "predictions.jsonl", records)
        write_json(output / name / "metrics.json", metrics)
        comparisons[name] = metrics
    result = {**contract, "baseline_methods": summary["methods"], "methods": comparisons}
    write_json(output / "summary.json", result)
    return result


def score_prediction(project, reference_root, row, frozen, response, seconds, max_tokens):
    db = database_path(project.path("dev_databases"), row["db_id"])
    available = frozen["reference_status"] == "ok"
    reference = reference_root / f"{frozen['sample_id']}.json"
    draft = {
        "sql": frozen["draft_sql"], "correct": frozen["draft_local_correct"], "feedback": frozen["draft_feedback"],
    }
    verdict = score_revision(
        db, draft, response["response"], lambda: read_reference(reference) if available else set(),
        project.config["sqlite"]["timeout_seconds"], truncated=response["finish_reason"] == "length",
    )
    if verdict.status == "infrastructure":
        raise RuntimeError(f"SQLite failed on {frozen['sample_id']}: {verdict.error}")
    if verdict.action == "KEEP":
        official = int(frozen["draft_correct"])
    else:
        official = official_ex(project, db, verdict.sql, row["SQL"], row["question_id"]) if available and verdict.sql else 0
    return {
        **frozen, "action": verdict.action, "final_sql": verdict.sql, "final_correct": bool(official),
        "official_ex": official, "final_local_correct": bool(available and verdict.correct),
        "final_status": verdict.status, "final_error": verdict.error, "rewrite_execution_seconds": verdict.seconds,
        "revision_response": response["response"], "revision_prompt_tokens": response["prompt_tokens"],
        "revision_generated_tokens": response["generated_tokens"], "revision_finish_reason": response["finish_reason"],
        "revision_generation_max_new_tokens": max_tokens, "revision_generation_seconds": seconds,
    }


def score_direct_prediction(project, reference_root, row, frozen, response, seconds, max_tokens):
    timeout = project.config["sqlite"]["timeout_seconds"]
    db = database_path(project.path("dev_databases"), row["db_id"])
    sql = None if response["finish_reason"] == "length" else draft_sql(response["response"])
    result = (
        QueryResult("truncated", 0.0, "Generation reached the token limit before EOS")
        if sql is None
        else run_query(db, sql, timeout=timeout, preview_rows=project.config["sqlite"]["preview_rows"])
    )
    if result.status == "infrastructure":
        raise RuntimeError(f"SQLite failed on {frozen['sample_id']}: {result.error}")
    available = frozen["reference_status"] == "ok"
    reference = reference_root / f"{frozen['sample_id']}.json"
    official = official_ex(project, db, sql, row["SQL"], row["question_id"]) if available and sql else 0
    local_correct = available and matches_reference(result, read_reference(reference))
    return {
        **frozen, "action": "DRAFT", "draft_sql": sql, "draft_correct": bool(official),
        "draft_local_correct": local_correct,
        "draft_status": result.status, "draft_feedback": result.feedback(), "draft_response": response["response"],
        "draft_prompt_tokens": response["prompt_tokens"], "draft_generated_tokens": response["generated_tokens"],
        "draft_finish_reason": response["finish_reason"], "draft_generation_max_new_tokens": max_tokens,
        "draft_generation_seconds": seconds, "draft_execution_seconds": result.seconds,
        "final_sql": sql, "final_correct": bool(official), "official_ex": official,
        "final_local_correct": local_correct,
        "final_status": result.status, "final_error": result.error, "rewrite_execution_seconds": 0.0,
    }


def run_shard(project, baseline, output, adapters, contract, shard, rows, frozen, *, teacher_path=None):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    from .inference import load_schemas, load_tokenizer, render_prompt

    directory = output / "shards" / str(shard)
    config_path = directory / "run_config.json"
    if config_path.is_file():
        if json.loads(config_path.read_text()) != contract:
            raise ValueError(f"BIRD shard {shard} has a different run configuration")
    else:
        if directory.exists() and any(directory.iterdir()):
            raise ValueError(f"BIRD shard {shard} is missing its run configuration")
        write_json(config_path, contract)

    reference_root = baseline / "references"
    for row in frozen:
        if row["reference_status"] == "ok" and not (reference_root / f"{row['sample_id']}.json").is_file():
            raise FileNotFoundError(f"Missing BIRD reference cache for {row['sample_id']}")
    settings = project.config["generation"]
    seed = contract["inference"]["sampling_seed"]
    if teacher_path is None:
        tokenizer = load_tokenizer(project)
        engine_options = {"enable_lora": True, "max_lora_rank": 16, "max_loras": 3, "max_cpu_loras": 3}
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(teacher_path, local_files_only=True)
        engine_options = {"generation_config": "vllm"}
    schemas = load_schemas(project)
    llm = LLM(
        model=str(teacher_path or project.path("model")), dtype="bfloat16", max_model_len=9216,
        gpu_memory_utilization=0.85 if teacher_path else 0.72,
        max_num_seqs=128, language_model_only=True, seed=seed, **engine_options,
    )
    batch_size = contract["inference"]["batch_per_engine"]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        for index, (name, adapter) in enumerate(adapters.items(), 1):
            lora = LoRARequest(name, index, str(adapter.resolve())) if adapter else None
            direct = name == "teacher-direct"
            max_tokens = settings["draft_max_new_tokens" if direct else "revision_max_new_tokens"]
            scorer = score_direct_prediction if direct else score_prediction
            prompts = []
            sampling = []
            for row, draft in zip(rows, frozen, strict=True):
                schema = schemas[row["db_id"]]
                messages = draft_messages(row, schema) if direct else revision_messages(
                    row, schema, {"sql": draft["draft_sql"], "feedback": draft["draft_feedback"]},
                )
                ids = tokenizer.encode(render_prompt(tokenizer, messages), add_special_tokens=False)
                if len(ids) > settings["max_prompt_tokens"]:
                    raise ValueError(f"BIRD prompt exceeds the configured input budget for {draft['sample_id']}")
                prompts.append(TokensPrompt(prompt_token_ids=ids))
                sampling.append(SamplingParams(
                    temperature=settings["temperature"], top_p=settings["top_p"], max_tokens=max_tokens,
                    seed=seed + row["question_id"],
                ))
            path = directory / f"{name}.jsonl"
            results = read_jsonl(path) if path.is_file() else []
            if [row["sample_id"] for row in results] != [row["sample_id"] for row in frozen[:len(results)]]:
                raise ValueError(f"Invalid BIRD resume prefix for {name}")
            pending = []
            for start in range(len(results), len(rows), batch_size):
                end = min(start + batch_size, len(rows))
                generation_time = monotonic()
                predictions = llm.generate(prompts[start:end], sampling[start:end], lora_request=lora, use_tqdm=False)
                seconds = (monotonic() - generation_time) / (end - start)
                pending.append([
                    pool.submit(scorer, project, reference_root, row, prior, {
                        "response": prediction.outputs[0].text, "prompt_tokens": len(prediction.prompt_token_ids),
                        "generated_tokens": len(prediction.outputs[0].token_ids),
                        "finish_reason": prediction.outputs[0].finish_reason,
                    }, seconds, max_tokens)
                    for row, prior, prediction in zip(rows[start:end], frozen[start:end], predictions, strict=True)
                ])
            for batch in pending:
                results.extend(future.result() for future in batch)
                write_jsonl(path, results)
                print(f"BIRD shard {shard} {name}: {len(results)}/{len(rows)} scored", flush=True)
    return {"shard": shard, "questions": len(rows), "output": str(directory)}
