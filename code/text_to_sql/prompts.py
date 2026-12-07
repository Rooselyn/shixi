import json
import re


DRAFT_SYSTEM = (
    "You translate questions into SQLite queries. Return exactly one read-only SQL query "
    "without Markdown, reasoning, or commentary. Use only the given database schema."
)
REVISION_SYSTEM = (
    "You review one draft SQLite query against the question, schema, optional evidence, "
    "and execution feedback. Decide if its result answers the question. "
    "If it is correct, reply exactly KEEP. Otherwise, reply REWRITE on the first line "
    "and exactly one replacement read-only SQLite query on the following lines. "
    "Do not use Markdown or explain your choice."
)
ACTION_PATTERN = re.compile(r"REWRITE[ \t]*\r?\n(?P<sql>.+)", re.DOTALL)
SQL_FENCE = re.compile(r"```(?:sql|sqlite)?[ \t]*\r?\n(?P<sql>.*?)\r?\n```", re.DOTALL | re.IGNORECASE)


def question_context(row, schema):
    evidence = row["evidence"] or "(none)"
    return f"SQLite schema\n{schema}\n\nQuestion\n{row['question']}\n\nEvidence\n{evidence}"


def draft_messages(row, schema):
    return [
        {"role": "system", "content": DRAFT_SYSTEM},
        {"role": "user", "content": question_context(row, schema)},
    ]


def revision_messages(row, schema, draft):
    feedback = json.dumps(draft["feedback"], ensure_ascii=False)
    text = (
        f"{question_context(row, schema)}\n\nDraft SQL\n{draft['sql'] or '(unavailable)'}"
        f"\n\nExecution feedback\n{feedback}"
    )
    return [{"role": "system", "content": REVISION_SYSTEM}, {"role": "user", "content": text}]


def draft_sql(text):
    text = text.strip()
    fenced = SQL_FENCE.fullmatch(text)
    return fenced["sql"].strip() if fenced else text


def revision_action(text):
    text = text.strip()
    if text == "KEEP":
        return "KEEP", None
    matched = ACTION_PATTERN.fullmatch(text)
    if matched:
        sql = matched["sql"].strip()
        if sql and "```" not in sql:
            return "REWRITE", sql
    return "INVALID", None
