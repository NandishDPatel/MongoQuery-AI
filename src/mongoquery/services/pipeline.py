"""Glue between the UI and the agents: time each step and turn failures into messages for the user.

Every function returns a dict with "ok". On success the step's output is under "value"; on failure
"error" holds a message and "raw" the model's reply, if there was one.
"""

import time
from typing import Any, Callable

from pymongo.database import Database

from mongoquery.db import run_plan
from mongoquery.llm import LLMError
from mongoquery.llm.usage import track
from mongoquery.query import PlanError, to_shell_query


def run_step(fn: Callable, *args, **kwargs) -> dict[str, Any]:
    """Run one step. The result always has "usage": the tokens spent, including on failed attempts."""
    started = time.perf_counter()
    with track() as usage:
        try:
            value = fn(*args, **kwargs)
        except LLMError as e:
            result = {"ok": False, "error": str(e), "raw": ""}
        except PlanError as e:
            result = {"ok": False, "error": f"The model's reply couldn't be used: {e}", "raw": e.raw}
        else:
            result = {"ok": True, "value": value}
    return {**result, "usage": usage.as_dict(), "seconds": round(time.perf_counter() - started, 1)}


def execute(db: Database, plan: dict[str, Any]) -> dict[str, Any]:
    """Run a checked plan read-only. Returns {"ok", "count" | "documents"+"truncated", "seconds"} or an error."""
    started = time.perf_counter()
    try:
        result = run_plan(db, plan)
    except Exception as e:  # anything MongoDB rejects: bad operator, timeout, type errors
        return {"ok": False, "error": f"MongoDB rejected the query: {e}"}
    return {"ok": True, **result, "seconds": round(time.perf_counter() - started, 1)}


def with_clarifications(question: str, clarifications: list[dict] | None, must_decide: bool = False) -> str:
    """The question plus the user's answers to earlier clarifying questions (Normal mode)."""
    text = question
    for c in clarifications or []:
        text += f"\nYou asked: {c['question']}\nThe user answered: {c['answer']}"
    if must_decide:
        text += "\nThe user asked you to decide: do not ask a clarifying question; choose the most likely meaning " \
                "and say which in the explanation."
    return text


def shell_query(plan: dict[str, Any]) -> str:
    return to_shell_query(plan) if plan.get("collection") else ""
