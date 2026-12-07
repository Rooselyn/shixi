import base64
import json
import math
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from .common import write_json


ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}


@dataclass
class QueryResult:
    status: str
    seconds: float
    error: str = ""
    columns: tuple = ()
    preview: list = field(default_factory=list)
    rows: set = field(default_factory=set)
    row_count: int = 0

    def feedback(self):
        if self.status != "ok":
            return {"status": self.status, "error": self.error[:350]}
        return {
            "status": "ok",
            "columns": self.columns,
            "row_count": self.row_count,
            "preview": [[preview_value(value) for value in row] for row in self.preview],
        }


def preview_value(value):
    if isinstance(value, bytes):
        return f"<blob, {len(value)} bytes>"
    if isinstance(value, str) and len(value) > 120:
        return value[:120] + "…"
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def database_path(root, db_id):
    if not re.fullmatch(r"[A-Za-z0-9_]+", db_id):
        raise ValueError(f"Invalid database ID {db_id!r}")
    path = Path(root) / db_id / f"{db_id}.sqlite"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def allowed_read_action(action, function_name):
    return action in ALLOWED_ACTIONS and (
        action != sqlite3.SQLITE_FUNCTION or (function_name or "").lower() not in BLOCKED_FUNCTIONS
    )


def connect_read_only(path):
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    conn.set_authorizer(
        lambda action, _first, second, _database, _trigger:
        sqlite3.SQLITE_OK if allowed_read_action(action, second) else sqlite3.SQLITE_DENY
    )
    return conn


def schema_for(path):
    with closing(connect_read_only(path)) as conn:
        rows = conn.execute(
            "SELECT sql FROM sqlite_schema WHERE type IN ('table', 'view') "
            "AND substr(name, 1, 7) <> 'sqlite_' AND sql IS NOT NULL ORDER BY name"
        ).fetchall()
    if not rows:
        raise ValueError(f"No table schema found in {path}")
    return "\n\n".join(sql.rstrip(";") + ";" for (sql,) in rows)


def run_query(path, sql, *, timeout, preview_rows=4):
    started = time.monotonic()
    deadline = started + timeout
    timed_out = False
    blocked = False

    def progress():
        nonlocal timed_out
        timed_out = time.monotonic() >= deadline
        return int(timed_out)

    def authorizer(action, _first, second, _database, _trigger):
        nonlocal blocked
        blocked = not allowed_read_action(action, second)
        return sqlite3.SQLITE_DENY if blocked else sqlite3.SQLITE_OK

    if not sql or not sql.strip():
        return QueryResult("invalid", 0.0, "Missing SQL")
    try:
        conn = connect_read_only(path)
    except (OSError, sqlite3.Error) as exc:
        return QueryResult("infrastructure", time.monotonic() - started, str(exc))

    rows, preview, count = set(), [], 0
    try:
        with closing(conn):
            conn.set_authorizer(authorizer)
            conn.set_progress_handler(progress, 1000)
            cursor = conn.execute(sql)
            if cursor.description is None:
                return QueryResult("blocked", time.monotonic() - started, "Expected a read query")
            columns = tuple(column[0] for column in cursor.description)
            while batch := cursor.fetchmany(2048):
                count += len(batch)
                preview.extend(batch[: max(0, preview_rows - len(preview))])
                rows.update(batch)
                if progress():
                    return QueryResult("timeout", time.monotonic() - started, "Query timed out")
    except sqlite3.Error as exc:
        error_code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
        infrastructure_errors = {
            sqlite3.SQLITE_IOERR, sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB,
            sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_NOMEM, sqlite3.SQLITE_FULL,
        }
        status = "error"
        if timed_out:
            status = "timeout"
        elif blocked:
            status = "blocked"
        elif error_code in infrastructure_errors:
            status = "infrastructure"
        return QueryResult(status, time.monotonic() - started, str(exc))
    return QueryResult("ok", time.monotonic() - started, columns=columns, preview=preview,
                       rows=rows, row_count=count)


def matches_reference(result, reference_rows):
    return result.status == "ok" and result.rows == reference_rows


def encode_cell(value):
    if isinstance(value, bytes):
        return {"bytes": base64.b64encode(value).decode("ascii")}
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": repr(value)}
    return value


def decode_cell(value):
    if isinstance(value, dict):
        return base64.b64decode(value["bytes"]) if "bytes" in value else float(value["float"])
    return value


def write_reference(path, result):
    rows = [[encode_cell(value) for value in row] for row in result.rows]
    rows.sort(key=lambda row: json.dumps(row, ensure_ascii=False, sort_keys=True))
    write_json(path, {"rows": rows, "row_count": result.row_count})


def read_reference(path):
    with Path(path).open(encoding="utf-8") as file:
        data = json.load(file)
    return {tuple(decode_cell(value) for value in row) for row in data["rows"]}
