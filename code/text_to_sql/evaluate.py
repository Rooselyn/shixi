import importlib
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

from .common import read_jsonl, sha256_file, write_json, write_jsonl
from .database import connect_read_only, database_path, matches_reference, read_reference, run_query
from .prepare import reference_path
from .prompts import REVISION_SYSTEM, revision_messages
from .scoring import score_revision


@lru_cache(maxsize=1)
def official_module(path):
    sys.path.insert(0, str(path))
    try:
        return importlib.import_module("evaluation_ex"), importlib.import_module("evaluation_utils")
    finally:
        sys.path.pop(0)


def official_ex(project, db, candidate, reference, index):
    module, utils = official_module(project.path("official_evaluator"))
    timeout = project.config["sqlite"]["timeout_seconds"]
    deadline = time.monotonic() + timeout

    def scoring_connection(_dialect, path):
        connection = connect_read_only(path)
        connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        return connection

    with patch.object(utils, "connect_db", scoring_connection):
        # Give the SQLite interruption time to return before the thread watchdog fires.
        return module.execute_model(candidate, reference, str(db), index, timeout + 1.0, "SQLite")["res"]


def compare_official_cases(project, split, records, rows):
    root = project.database_root(split)
    for index, (record, row) in enumerate(zip(records, rows, strict=True)):
        if record["sample_id"] != row["sample_id"]:
            raise ValueError("Evaluation sample IDs do not match the pinned split")
        sql = record["final_sql"]
        record["official_ex"] = official_ex(
            project, database_path(root, row["db_id"]), sql or "SELECT", row["SQL"], index
        )
        record["official_invalid_placeholder"] = not bool(sql)
    return records


def check_cpu(project, limit):
    timeout = project.config["sqlite"]["timeout_seconds"]
    root = project.database_root("validation")
    rows = read_jsonl(project.split("validation"))[:limit]
    records = []
    for index, row in enumerate(rows):
        db = database_path(root, row["db_id"])
        gold = read_reference(reference_path(project, row["sample_id"]))
        candidates = {
            "gold": row["SQL"],
            "other_result": "SELECT 'sqlite-spot-check-52ed935e'",
            "invalid": "SELECT",
        }
        for case, sql in candidates.items():
            local = run_query(db, sql, timeout=timeout)
            expected = int(matches_reference(local, gold))
            official = official_ex(project, db, sql, row["SQL"], index)
            records.append({
                "sample_id": row["sample_id"], "db_id": row["db_id"], "case": case,
                "local_status": local.status, "local_ex": expected, "official_ex": official,
            })
    with tempfile.TemporaryDirectory(dir=project.root / ".tmp") as tmp_name:
        fixture = Path(tmp_name) / "fixture.sqlite"
        with sqlite3.connect(fixture) as conn:
            conn.execute("CREATE TABLE t (v INTEGER)")
            conn.executemany("INSERT INTO t VALUES (?)", [(2,), (1,), (2,)])
        rows_a = run_query(fixture, "SELECT v FROM t ORDER BY v DESC", timeout=1)
        rows_b = run_query(fixture, "SELECT DISTINCT v FROM t ORDER BY v", timeout=1)
        read_only = run_query(fixture, "DELETE FROM t", timeout=1)
        slow = run_query(
            fixture,
            "WITH RECURSIVE seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq WHERE n<10000000) "
            "SELECT sum(n) FROM seq",
            timeout=0.01,
        )
    tests = {
        "row_order_and_duplicates_ignored": matches_reference(rows_a, rows_b.rows)
        and rows_a.row_count == 3 and rows_b.row_count == 2,
        "read_only_statement_enforced": read_only.status == "blocked",
        "query_timeout": slow.status == "timeout",
    }
    stats = {
        "validation_rows": len(rows), "paired_cases": len(records),
        "matches": sum(row["local_ex"] == row["official_ex"] for row in records),
        "correct_cases": sum(row["official_ex"] == 1 for row in records),
        "fixture_tests": tests,
    }
    output = project.path("artifacts") / "cpu_check"
    write_jsonl(output / "cases.jsonl", records)
    write_json(output / "metrics.json", stats)
    if not records or stats["matches"] != len(records) or not all(tests.values()):
        raise RuntimeError(f"SQLite check failed: {output / 'metrics.json'}")
    return stats


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


def evaluation_metrics(records):
    initial_wrong = [row for row in records if not row["draft_correct"]]
    initial_correct = [row for row in records if row["draft_correct"]]
    executable_wrong = [row for row in initial_wrong if row["draft_status"] == "ok"]
    return {
        "execution_accuracy": ratio(sum(row["final_correct"] for row in records), len(records)),
        "repair_rate": ratio(sum(row["final_correct"] for row in initial_wrong), len(initial_wrong)),
        "executable_wrong_repair_rate": ratio(
            sum(row["final_correct"] for row in executable_wrong), len(executable_wrong)
        ),
        "regression_rate": ratio(sum(not row["final_correct"] for row in initial_correct), len(initial_correct)),
        "actions": dict(Counter(row["action"] for row in records)),
        "final_execution_status": dict(Counter(row["final_status"] for row in records)),
        "draft_generated_tokens": sum(row["draft_generated_tokens"] for row in records),
        "revision_generated_tokens": sum(row["revision_generated_tokens"] for row in records),
        "draft_truncated": sum(row["draft_finish_reason"] in {"length", "legacy_limit"} for row in records),
        "revision_truncated": sum(row["revision_finish_reason"] == "length" for row in records),
        "draft_generation_seconds": sum(row["draft_generation_seconds"] for row in records),
        "revision_generation_seconds": sum(row["revision_generation_seconds"] for row in records),
        "draft_execution_seconds": sum(row["draft_execution_seconds"] for row in records),
        "rewrite_execution_seconds": sum(row["rewrite_execution_seconds"] for row in records),
    }


def evaluate(project, split, variant, output, *, adapter, limit, batch_size, compare_official,
             batch_token_budget=None, group_by_length=False):
    from .inference import load_drafts, reference_rows, sampling_options

    started = time.monotonic()
    rows = read_jsonl(project.split(split))[:limit]
    if not rows or (split == "final" and len(rows) != 500):
        raise ValueError("Final evaluation requires exactly 500 samples; evaluation requires a nonempty split")
    drafts = load_drafts(project, split)
    missing = [row["sample_id"] for row in rows if row["sample_id"] not in drafts]
    if missing:
        raise ValueError(f"{len(missing)} missing or outdated frozen drafts; run drafts --split {split} (first {missing[0]})")
    settings = project.config["generation"]
    root = project.database_root(split)
    is_revision = variant != "draft"
    sampling = sampling_options(project)
    seed = project.config["split"]["seed"]
    if is_revision:
        import torch

        from .inference import generate, load_model, load_schemas, load_tokenizer, render_prompt

        schemas = load_schemas(project)
        tokenizer = load_tokenizer(project)
        model = load_model(project, adapter)
        torch.manual_seed(seed)

    records = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        if is_revision:
            prompts = [
                render_prompt(tokenizer, revision_messages(row, schemas[row["db_id"]], drafts[row["sample_id"]]))
                for row in batch
            ]
            revisions = generate(
                model, tokenizer, prompts, max_new_tokens=settings["revision_max_new_tokens"],
                max_prompt_tokens=settings["max_prompt_tokens"],
                sampling=sampling,
                batch_token_budget=batch_token_budget, group_by_length=group_by_length,
            )
        else:
            revisions = [{
                "response": None, "prompt_tokens": 0, "generated_tokens": 0, "generation_seconds": 0.0,
                "finish_reason": None, "generation_max_new_tokens": None,
            }] * len(batch)
        for row, revision in zip(batch, revisions, strict=True):
            sample_id = row["sample_id"]
            draft = drafts[sample_id]
            db = database_path(root, row["db_id"])
            verdict = score_revision(
                db, draft, revision["response"], lambda: reference_rows(project, split, row),
                project.config["sqlite"]["timeout_seconds"],
                truncated=revision["finish_reason"] == "length",
            )
            record = {
                "sample_id": sample_id, "question_id": row.get("question_id"), "db_id": row["db_id"],
                "draft_sql": draft["sql"], "draft_correct": draft["correct"],
                "draft_status": draft["feedback"]["status"], "draft_feedback": draft["feedback"],
                "draft_prompt_tokens": draft["prompt_tokens"], "draft_generated_tokens": draft["generated_tokens"],
                "draft_finish_reason": draft["finish_reason"],
                "draft_generation_max_new_tokens": draft["generation_max_new_tokens"],
                "draft_generation_seconds": draft["generation_seconds"],
                "draft_execution_seconds": draft["execution_seconds"],
                "action": verdict.action, "final_sql": verdict.sql, "final_correct": verdict.correct,
                "final_status": verdict.status, "final_error": verdict.error,
                "rewrite_execution_seconds": verdict.seconds, "revision_response": revision["response"],
                "revision_prompt_tokens": revision["prompt_tokens"],
                "revision_generated_tokens": revision["generated_tokens"],
                "revision_finish_reason": revision["finish_reason"],
                "revision_generation_max_new_tokens": revision["generation_max_new_tokens"],
                "revision_generation_seconds": revision["generation_seconds"],
            }
            if verdict.status == "infrastructure":
                write_jsonl(Path(output) / "infrastructure_failure.jsonl", [record])
                raise RuntimeError(f"SQLite infrastructure error on {sample_id}: {verdict.error}")
            records.append(record)
        if compare_official or split == "final":
            compare_official_cases(project, split, records[start:], batch)
        write_jsonl(Path(output) / "predictions.jsonl", records)
        print(f"{variant} {split}: {len(records)}/{len(rows)} scored", flush=True)

    metrics = evaluation_metrics(records)
    metadata = {
        "split": split, "variant": variant, "sample_ids": [row["sample_id"] for row in rows],
        "model_revision": project.config["model"]["revision"],
        "adapter_sha256": sha256_file(Path(adapter) / "adapter_model.safetensors") if adapter else None,
        "revision_system": REVISION_SYSTEM if is_revision else None,
        "max_new_tokens": settings["revision_max_new_tokens"] if is_revision else None,
        "batch_size": batch_size if is_revision else None,
        "batch_token_budget": (batch_token_budget or settings["max_prompt_tokens"]) if is_revision else None,
        "group_by_length": group_by_length if is_revision else None,
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(model.device) if is_revision else None,
        "draft_decoding": "top_p", "decoding": "top_p" if is_revision else None,
        "sampling": sampling if is_revision else None, "sampling_seed": seed,
        "enable_thinking": False,
    }
    if compare_official or split == "final":
        disagreements = [row["sample_id"] for row in records if int(row["final_correct"]) != row["official_ex"]]
        metrics["official_execution_accuracy"] = ratio(sum(row["official_ex"] for row in records), len(records))
        metrics["official_disagreement_ids"] = disagreements
    metrics["wall_seconds"] = time.monotonic() - started
    write_json(Path(output) / "metrics.json", {**metadata, **metrics})
    if metrics.get("official_disagreement_ids"):
        raise RuntimeError(f"Official EX disagreements: {metrics['official_disagreement_ids']}")
    return metrics
