import hashlib
import json
import random
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

from .common import read_jsonl, sha256_file, write_json, write_jsonl
from .database import database_path, run_query, schema_for, write_reference


def normalized_question(question):
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def training_records(raw):
    seen = set()
    for source_row, record in enumerate(raw):
        db_id = record["db_id"]
        key = (db_id, normalized_question(record["question"]))
        if key in seen:
            continue
        seen.add(key)
        identity = json.dumps([*key, record["evidence"], record["SQL"]], ensure_ascii=False)
        sample_id = "train-" + hashlib.sha256(identity.encode()).hexdigest()[:24]
        yield {**record, "sample_id": sample_id, "source_row": source_row}


def reference_path(project, sample_id):
    return project.path("artifacts") / "reference" / f"{sample_id}.json"


def reference_query(task):
    path, sql, timeout = task
    return run_query(path, sql, timeout=timeout, preview_rows=0)


def select_verified(project, pool, directory, candidates, count, rejected):
    timeout = project.config["sqlite"]["timeout_seconds"]
    selected = []
    iterator = iter(candidates)
    while len(selected) < count:
        batch = list(islice(iterator, min(64, count - len(selected) + 8)))
        if not batch:
            break
        jobs = [(database_path(directory, row["db_id"]), row["SQL"], timeout) for row in batch]
        for row, result in zip(batch, pool.map(reference_query, jobs), strict=True):
            if result.status == "ok":
                if len(selected) < count:
                    write_reference(reference_path(project, row["sample_id"]), result)
                    selected.append(row)
            else:
                rejected.append({
                    "sample_id": row["sample_id"], "db_id": row["db_id"],
                    "status": result.status, "error": result.error, "seconds": result.seconds,
                })
                if result.status == "infrastructure":
                    raise RuntimeError(f"Reference query infrastructure error: {rejected[-1]}")
    if len(selected) != count:
        raise ValueError(f"Expected {count} runnable rows, found {len(selected)}")
    return selected


def verify_retained_splits(project):
    directory = project.path("artifacts") / "splits"
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file() or not (directory / "schemas.json").is_file():
        raise FileNotFoundError("Provide either the original input files or the retained splits and schema cache")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    retained = {}
    database_ids = set()
    for split in ("sft", "grpo", "validation"):
        path = project.split(split)
        metadata = manifest["splits"][split]
        rows = read_jsonl(path)
        if (len(rows) != project.config["split"][split] or len(rows) != metadata["rows"]
                or sha256_file(path) != metadata["sha256"]):
            raise ValueError(f"Retained split differs from its manifest: {path}")
        for row in rows:
            database_ids.add(row["db_id"])
            reference = reference_path(project, row["sample_id"])
            if not reference.is_file():
                raise FileNotFoundError(f"Missing retained SQLite reference cache: {reference}")
        retained[split] = metadata
    for db_id in sorted(database_ids):
        database_path(project.path("train_databases"), db_id)
    return {"mode": "retained", "seed": manifest["seed"], "splits": retained}


def prepare_splits(project, workers):
    if not all(project.path(name).is_file() for name in ("train_questions", "dev_questions")):
        return verify_retained_splits(project)
    config = project.config["split"]
    raw = read_jsonl(project.path("train_questions"))
    train = list(training_records(raw))
    final = sorted(read_jsonl(project.path("dev_questions")), key=lambda row: row["question_id"])
    if len(raw) != 6601 or [row["question_id"] for row in final] != list(range(500)):
        raise ValueError("Input rows do not match the pinned BIRD releases")
    final = [{**row, "sample_id": f"mini-dev-2026-{row['question_id']:03d}"} for row in final]
    train_ids = {row["db_id"] for row in train}
    final_ids = {row["db_id"] for row in final}
    if train_ids & final_ids:
        raise ValueError(f"Train and final databases overlap: {sorted(train_ids & final_ids)}")

    schemas = {}
    for split, db_ids in (("sft", train_ids), ("final", final_ids)):
        root = project.database_root(split)
        for db_id in sorted(db_ids):
            schemas[db_id] = schema_for(database_path(root, db_id))

    rng = random.Random(config["seed"])
    dbs = sorted(train_ids)
    rng.shuffle(dbs)
    by_database = Counter(row["db_id"] for row in train)
    held_out = set()
    held_out_rows = 0
    for db_id in dbs:
        held_out.add(db_id)
        held_out_rows += by_database[db_id]
        if (len(held_out) >= config["minimum_validation_databases"]
                and held_out_rows >= config["validation"] * 1.5):
            break

    random_candidates = train.copy()
    rng.shuffle(random_candidates)
    training_pool = [row for row in random_candidates if row["db_id"] not in held_out]
    validation_pool = [row for row in random_candidates if row["db_id"] in held_out]
    rejected = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        verified_train = select_verified(
            project, executor, project.path("train_databases"), training_pool,
            config["sft"] + config["grpo"], rejected,
        )
        validation = select_verified(
            project, executor, project.path("train_databases"), validation_pool,
            config["validation"], rejected,
        )

    splits = {
        "sft": verified_train[:config["sft"]],
        "grpo": verified_train[config["sft"]:],
        "validation": validation,
        "final": final,
    }
    ids = [row["sample_id"] for rows in splits.values() for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample ID across splits")
    if any(row["db_id"] in held_out for row in verified_train):
        raise ValueError("A held-out database leaked into training")

    artifacts = project.path("artifacts")
    write_json(artifacts / "splits" / "schemas.json", schemas)
    write_jsonl(artifacts / "splits" / "rejected_references.jsonl", rejected)
    groups = {}
    for name, rows in splits.items():
        path = project.split(name)
        write_jsonl(path, rows)
        groups[name] = {
            "rows": len(rows), "sha256": sha256_file(path),
            "db_distribution": dict(sorted(Counter(row["db_id"] for row in rows).items())),
        }
    manifest = {
        "seed": config["seed"],
        "sources": {name: sha256_file(project.path(name)) for name in ("train_questions", "dev_questions")},
        "deduplicated_rows": len(raw) - len(train),
        "deduplication": "same db_id and Unicode-normalized case-folded question",
        "held_out_databases": sorted(held_out),
        "held_out_pool_rows": held_out_rows,
        "rejected_references": dict(Counter(row["status"] for row in rejected)),
        "splits": groups,
    }
    write_json(artifacts / "splits" / "manifest.json", manifest)
    return manifest
