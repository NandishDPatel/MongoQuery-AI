"""Query plans: the JSON the query writer returns, checked and made ready to run.

A plan is a dict:
    collection   name, or None if the question can't be answered from the database
    operation    "find", "count" or "aggregate"
    filter, projection, sort, limit, skip   for find / count
    pipeline     list of stages, for aggregate
    explanation  one sentence for the user

Dates come from the model as Extended JSON, {"$date": "2018-01-01T00:00:00Z"}, and are turned
into datetime objects so MongoDB compares them as dates.

Two kinds of problem are reported:
- PlanError: unusable or unsafe (bad JSON, unknown collection, write stages, server-side code). Never run.
- warnings: fields the schema doesn't describe. Probably a mistake, so the writer is asked to fix them,
  but the query is still safe to run.
"""

import json
from datetime import datetime, timezone
from typing import Any

from mongoquery.metadata import collection_names, path_is_described

OPERATIONS = {"find", "count", "aggregate"}
# Server-side JavaScript and stages that write: never allowed.
FORBIDDEN_OPERATORS = {"$where", "$function", "$accumulator", "$out", "$merge"}
# Stages after which documents no longer have the collection's own shape.
RESHAPING_STAGES = {"$group", "$project", "$replaceRoot", "$replaceWith", "$facet", "$bucket", "$bucketAuto",
                    "$count", "$sortByCount", "$lookup", "$addFields", "$set", "$unset", "$graphLookup"}


class PlanError(ValueError):
    """The model's reply can't be turned into a safe query. Keeps the raw reply for debugging."""

    def __init__(self, message: str, raw: str = ""):
        super().__init__(message)
        self.raw = raw


# ---------- parsing ----------

def repair_brackets(text: str) -> str:
    """Fix the most common way models break long nested JSON: a stray closing bracket (or a missing one).
    Closers that don't match the open bracket are dropped; brackets still open at the end are closed.
    Text inside strings is left alone."""
    out, stack, in_string, escaped = [], [], False, False
    for ch in text:
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if not stack or stack[-1] != ("{" if ch == "}" else "["):
                continue  # stray closer
            stack.pop()
        out.append(ch)
    if in_string:
        out.append('"')
    out += ["}" if ch == "{" else "]" for ch in reversed(stack)]
    return "".join(out)


def extract_json(text: str) -> dict:
    """The JSON object in a model reply (markdown fences and chatter around it are ignored).
    Slightly broken JSON is repaired with repair_brackets; the result is still fully checked by the caller."""
    start = text.find("{")
    if start < 0:
        raise PlanError("The model did not return a JSON object.", text)
    end = max(text.rfind("}"), text.rfind("]"), text.rfind('"')) + 1
    candidate = text[start:end]
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as e:
        try:
            data = json.loads(repair_brackets(candidate))
        except json.JSONDecodeError:
            raise PlanError(f"The model returned invalid JSON: {e}", text) from e
    if not isinstance(data, dict):
        raise PlanError("The model did not return a JSON object.", text)
    return data


def _parse_date(value: str) -> datetime:
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as e:
        raise PlanError(f"Invalid date {value!r}; use ISO format like 2018-01-01T00:00:00Z.") from e
    # Olist timestamps are stored as naive datetimes (no time zone): compare like with like.
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def convert_dates(value: Any) -> Any:
    """Replace every {"$date": "..."} with a datetime, recursively."""
    if isinstance(value, dict):
        if set(value) == {"$date"} and isinstance(value["$date"], str):
            return _parse_date(value["$date"])
        return {k: convert_dates(v) for k, v in value.items()}
    if isinstance(value, list):
        return [convert_dates(v) for v in value]
    return value


def _find_forbidden(value: Any) -> str | None:
    if isinstance(value, dict):
        for key, inner in value.items():
            if key in FORBIDDEN_OPERATORS:
                return key
            if found := _find_forbidden(inner):
                return found
    elif isinstance(value, list):
        for inner in value:
            if found := _find_forbidden(inner):
                return found
    return None


def _non_negative_int(value: Any, name: str, raw: str) -> int:
    if value in (None, ""):
        return 0
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise PlanError(f"'{name}' must be a non-negative number, got {value!r}", raw)
    return int(value)


def parse_plan(text: str, collections: list[str] | None = None) -> dict[str, Any]:
    """Parse and check the model's JSON reply. Raises PlanError if it is unusable or unsafe."""
    collections = collection_names() if collections is None else collections
    data = extract_json(text)

    collection = data.get("collection")
    if collection is not None and collection not in collections:
        raise PlanError(f"Unknown collection {collection!r}.", text)

    operation = data.get("operation") or "find"
    if operation not in OPERATIONS:
        raise PlanError(f"Unsupported operation {operation!r}.", text)

    plan = {
        "collection": collection,
        "operation": operation,
        "filter": data.get("filter") or {},
        "projection": data.get("projection") or {},
        "sort": data.get("sort") or {},
        "limit": _non_negative_int(data.get("limit"), "limit", text),
        "skip": _non_negative_int(data.get("skip"), "skip", text),
        "pipeline": data.get("pipeline") or [],
        "explanation": str(data.get("explanation") or "").strip(),
    }
    for key in ("filter", "projection", "sort"):
        if not isinstance(plan[key], dict):
            raise PlanError(f"'{key}' must be a JSON object.", text)
    if any(direction not in (1, -1) for direction in plan["sort"].values()):
        raise PlanError("Sort directions must be 1 or -1.", text)
    if not isinstance(plan["pipeline"], list) or not all(isinstance(s, dict) and len(s) == 1 for s in plan["pipeline"]):
        raise PlanError("'pipeline' must be a list of stages, each an object with one key.", text)
    if operation == "aggregate" and collection is not None and not plan["pipeline"]:
        raise PlanError("An aggregate query needs a pipeline.", text)
    if forbidden := _find_forbidden([plan["filter"], plan["pipeline"]]):
        raise PlanError(f"Operator {forbidden} is not allowed: queries are read-only.", text)
    for stage in plan["pipeline"]:
        if "$lookup" in stage and stage["$lookup"].get("from") not in collections:
            raise PlanError(f"$lookup from unknown collection {stage['$lookup'].get('from')!r}.", text)

    try:
        plan["filter"] = convert_dates(plan["filter"])
        plan["pipeline"] = convert_dates(plan["pipeline"])
    except PlanError as e:
        raise PlanError(str(e), text) from e
    return plan


def plan_to_json(plan: dict[str, Any]) -> str:
    """The plan as the model writes it: JSON with dates in {"$date": ...} form. parse_plan reads it back."""
    keys = ("collection", "operation", "filter", "projection", "sort", "limit", "skip", "pipeline", "explanation")

    def dates(value):
        if isinstance(value, datetime):
            return {"$date": value.isoformat(timespec="seconds") + "Z"}
        raise TypeError(f"Not JSON serializable: {value!r}")

    return json.dumps({k: plan[k] for k in keys if k in plan}, default=dates, ensure_ascii=False)


# ---------- field checks ----------

def _match_paths(condition: Any) -> list[str]:
    """Field paths used as keys in a query filter, e.g. {"$or": [{"a.b": 1}]} -> ["a.b"]."""
    paths = []
    if isinstance(condition, dict):
        for key, value in condition.items():
            if key in ("$and", "$or", "$nor") and isinstance(value, list):
                for part in value:
                    paths += _match_paths(part)
            elif key == "$expr":
                paths += _expression_paths(value)
            elif not key.startswith("$"):
                paths.append(key)
    return paths


def _expression_paths(value: Any) -> list[str]:
    """Field references inside an expression: strings like "$items.price" (not "$$variables")."""
    if isinstance(value, str):
        return [value[1:]] if value.startswith("$") and not value.startswith("$$") and len(value) > 1 else []
    if isinstance(value, dict):
        return [p for v in value.values() for p in _expression_paths(v)]
    if isinstance(value, list):
        return [p for v in value for p in _expression_paths(v)]
    return []


def referenced_paths(plan: dict[str, Any]) -> list[str]:
    """Paths of the queried collection that the plan reads. For pipelines, only stages that still see
    the collection's own documents are checked (up to and including the first reshaping stage)."""
    if plan["operation"] != "aggregate":
        return _match_paths(plan["filter"]) + list(plan["projection"]) + list(plan["sort"])

    paths = []
    for stage in plan["pipeline"]:
        (name, body), = stage.items()
        if name == "$match":
            paths += _match_paths(body)
        elif name == "$sort" and isinstance(body, dict):
            paths += list(body)
        elif name == "$lookup":
            if body.get("localField"):
                paths.append(body["localField"])
        elif name in ("$project", "$addFields", "$set"):
            paths += _expression_paths(body)
        else:
            paths += _expression_paths(body)
        if name in RESHAPING_STAGES:
            break
    return paths


def unknown_fields(plan: dict[str, Any], selection: set[str] | None = None) -> list[str]:
    """Fields the plan uses that the schema (or the chosen columns) doesn't include."""
    if plan["collection"] is None:
        return []
    seen = []
    for path in referenced_paths(plan):
        if path not in seen and not path_is_described(plan["collection"], path, selection):
            seen.append(path)
    return seen
