"""The four agents. Each is one LLM call with its own prompt, and returns plain data the UI can show and the
user can edit before the next step runs.

    1. understand_intent   question (+ answers to earlier clarifying questions) -> task, assumptions, or a question back
    2. choose_collections  task -> collections, with a reason for each
    3. choose_fields       task + chosen collections -> field paths per collection
    4. write_query         task + (chosen schema or full schema) -> checked query plan

Quick mode uses only write_query, with the user's question and the full schema.
"""

from typing import Any

from mongoquery.metadata import (
    Selection,
    collection_names,
    collection_schema,
    collections_summary,
    database_header,
    expand_paths,
    full_schema_for_llm,
    schema_for_llm,
)
from mongoquery.query import PlanError, parse_plan, plan_to_json, unknown_fields

from .client import ask_json
from .prompts import (
    COLLECTIONS_PROMPT,
    COLUMNS_PROMPT,
    INTENT_ASK_RULE,
    INTENT_DECIDE_RULE,
    INTENT_PROMPT,
    QUERY_PROMPT,
    fill,
)

INTENT_STATUSES = {"clear", "needs_clarification", "out_of_scope"}


def _strings(value) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


# ---------- 1. intent ----------

def understand_intent(question: str, llm, clarifications: list[dict] | None = None,
                      must_decide: bool = False) -> dict[str, Any]:
    """clarifications: earlier rounds, [{"question": ..., "answer": ...}]. must_decide forbids asking again."""
    system = fill(
        INTENT_PROMPT,
        database=database_header(),
        collections=collections_summary(),
        decide_rule=INTENT_DECIDE_RULE if must_decide else INTENT_ASK_RULE,
    )
    user = f"Question: {question}"
    for c in clarifications or []:
        user += f"\nYou asked: {c['question']}\nThe user answered: {c['answer']}"

    data, raw = ask_json(llm, system, user)
    status = data.get("status")
    if status not in INTENT_STATUSES:
        raise PlanError(f"Unexpected intent status {status!r}.", raw)
    if status == "needs_clarification" and (must_decide or not str(data.get("clarifying_question") or "").strip()):
        status = "clear"
    intent = {
        "status": status,
        "task": str(data.get("task") or "").strip() or question,
        "assumptions": _strings(data.get("assumptions")),
        "clarifying_question": str(data.get("clarifying_question") or "").strip(),
        "options": _strings(data.get("options"))[:4],
        "reason": str(data.get("reason") or "").strip(),
    }
    return intent


def task_text(task: str, assumptions: list[str]) -> str:
    """The task as the later agents see it."""
    if not assumptions:
        return task
    return task + "\nAssumptions:\n" + "\n".join(f"- {a}" for a in assumptions)


# ---------- 2. collections ----------

def choose_collections(task: str, llm, candidates: list[str] | None = None) -> list[dict[str, str]]:
    """Returns [{"name": ..., "reason": ...}] with only known collections, in metadata order.
    candidates: the collections to show the model (a search shortlist); None means all of them.
    An empty list means the model found no collection for the task; the user can still pick some."""
    data, _ = ask_json(llm, fill(COLLECTIONS_PROMPT, collections=collections_summary(candidates)), f"Task: {task}")
    known = [n for n in collection_names() if candidates is None or n in candidates]
    picked = {}
    for item in data.get("collections") or []:
        if isinstance(item, dict) and item.get("name") in known:
            picked[item["name"]] = str(item.get("reason") or "").strip()
        elif isinstance(item, str) and item in known:
            picked[item] = ""
    return [{"name": n, "reason": picked[n]} for n in known if n in picked]


# ---------- 3. columns ----------

def choose_fields(task: str, collections: list[str], llm, extra_context: str = "") -> tuple[Selection, str]:
    """Returns ({collection: set of leaf paths}, notes). Unknown paths are dropped; parents are expanded."""
    schema = "\n\n".join(collection_schema(name) for name in collections)
    user = f"Task: {task}"
    if extra_context.strip():
        user += f"\nAdditional context from the user: {extra_context.strip()}"
    data, raw = ask_json(llm, fill(COLUMNS_PROMPT, schema=schema), user)
    chosen = data.get("fields") or {}
    if not isinstance(chosen, dict):
        raise PlanError("'fields' must map collection names to lists of fields.", raw)
    selection = {name: expand_paths(name, _strings(chosen.get(name))) for name in collections}
    return selection, str(data.get("notes") or "").strip()


# ---------- 4. query ----------

def _write(llm, schema: str, user: str, collections: list[str], allowed: Selection | None) -> tuple[dict, list[str], dict]:
    data, raw = ask_json(llm, fill(QUERY_PROMPT, schema=schema), user)
    plan = parse_plan(raw, collections)
    fields = None if allowed is None or plan["collection"] is None else allowed.get(plan["collection"])
    return plan, unknown_fields(plan, fields), data


def examples_text(examples: list[dict]) -> str:
    lines = ["Verified queries for similar questions:"]
    for ex in examples:
        lines += [f"Question: {ex['question']}", plan_to_json(ex["plan"])]
    return "\n".join(lines)


def write_query(request: str, llm, selection: Selection | None = None,
                previous: dict | None = None, error: str = "", examples: list[dict] | None = None) -> dict[str, Any]:
    """Write a checked query plan.

    request: the user's question (Normal mode) or the task from the earlier steps (Hybrid mode).
    selection: collections and fields to show the model; None means the whole schema.
    previous + error: a query that failed, so the model can fix it.
    examples: verified similar questions and their queries, shown to the model as guidance.
    Fields outside `selection` are flagged; the model gets one chance to fix them.

    Returns {"plan", "warnings" (unknown fields), "attempts", "clarifying_question", "options"}.
    A clarifying question comes with a plan whose collection is None.
    """
    schema = full_schema_for_llm() if selection is None else schema_for_llm(selection)
    collections = collection_names() if selection is None else list(selection)
    user = f"Question: {request}"
    if examples:
        user = examples_text(examples) + "\n\n" + user
    if previous is not None:
        user += f"\n\nThis query failed:\n{plan_to_json(previous)}\nError: {error}\nReturn a corrected query."

    plan, unknown, data = _write(llm, schema, user, collections, selection)
    attempts = 1
    if unknown:
        retry = (f"{user}\n\nYour previous answer used fields that are not in the schema: {', '.join(unknown)}.\n"
                 f"Previous answer:\n{plan_to_json(plan)}\nUse only fields from the schema and answer again.")
        plan, unknown, data = _write(llm, schema, retry, collections, selection)
        attempts = 2
    question = str(data.get("clarifying_question") or "").strip() if plan["collection"] is None else ""
    return {"plan": plan, "warnings": unknown, "attempts": attempts, "clarifying_question": question,
            "options": _strings(data.get("options"))[:4] if question else []}
