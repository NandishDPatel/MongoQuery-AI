"""Render a plan as a mongosh command the user can copy, e.g. db.orders.find({...}).sort({...}).limit(5)."""

import json
from datetime import datetime
from typing import Any


def to_js(value: Any) -> str:
    """JSON, except datetimes become ISODate("...")."""
    if isinstance(value, datetime):
        return f'ISODate("{value.isoformat(timespec="seconds")}Z")'
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(k)}: {to_js(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(to_js(v) for v in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def _pretty_pipeline(pipeline: list) -> str:
    if not pipeline:
        return "[]"
    return "[\n" + ",\n".join(f"  {to_js(stage)}" for stage in pipeline) + "\n]"


def to_shell_query(plan: dict[str, Any]) -> str:
    name = plan["collection"]
    target = f"db.{name}" if name.isidentifier() else f"db.getCollection({json.dumps(name)})"

    if plan["operation"] == "count":
        return f"{target}.countDocuments({to_js(plan['filter'])})"
    if plan["operation"] == "aggregate":
        return f"{target}.aggregate({_pretty_pipeline(plan['pipeline'])})"

    args = to_js(plan["filter"]) + (f", {to_js(plan['projection'])}" if plan["projection"] else "")
    query = f"{target}.find({args})"
    if plan["sort"]:
        query += f".sort({to_js(plan['sort'])})"
    if plan["skip"]:
        query += f".skip({plan['skip']})"
    if plan["limit"]:
        query += f".limit({plan['limit']})"
    return query
