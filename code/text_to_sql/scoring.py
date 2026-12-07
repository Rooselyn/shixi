from dataclasses import dataclass

from .database import matches_reference, run_query
from .prompts import revision_action


@dataclass
class Verdict:
    action: str
    sql: str | None
    correct: bool
    status: str
    error: str
    seconds: float


def score_revision(db, draft, response, get_reference, timeout, *, truncated=False):
    if truncated:
        return Verdict("INVALID", None, False, "truncated", "Generation reached the token limit before EOS", 0.0)
    action, replacement = ("DRAFT", None) if response is None else revision_action(response)
    if action in {"KEEP", "DRAFT"}:
        feedback = draft["feedback"]
        return Verdict(action, draft["sql"], draft["correct"], feedback["status"],
                       feedback.get("error", ""), 0.0)
    if action == "INVALID":
        return Verdict(action, None, False, "invalid_format", "Expected KEEP or REWRITE", 0.0)
    result = run_query(db, replacement, timeout=timeout, preview_rows=0)
    correct = result.status == "ok" and matches_reference(result, get_reference())
    return Verdict(action, replacement, correct, result.status, result.error, result.seconds)
