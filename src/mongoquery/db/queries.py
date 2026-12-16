"""Run query plans against MongoDB, read-only and with a cap on how much comes back."""

from typing import Any

from bson import Decimal128, ObjectId
from pymongo.collection import Collection
from pymongo.database import Database

# Results are capped so a broad question can't pull a whole collection into the browser.
MAX_RESULTS = 100
# Stop runaway queries (e.g. an unindexed scan with a heavy $group) on the server.
MAX_TIME_MS = 30_000


def _clean(value: Any) -> Any:
    """Make documents display-friendly: ObjectId and Decimal128 become plain values."""
    if isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, Decimal128):
        return float(value.to_decimal())
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _cap(limit: int) -> int:
    return min(limit, MAX_RESULTS) if limit > 0 else MAX_RESULTS


def run_find_query(collection: Collection, plan: dict[str, Any]) -> tuple[list[dict], bool]:
    """find() from a plan. Returns (documents, truncated); truncated means more than MAX_RESULTS matched."""
    limit = plan.get("limit") or 0
    cap = _cap(limit)
    cursor = collection.find(plan.get("filter") or {}, plan.get("projection") or None)
    if plan.get("sort"):
        cursor = cursor.sort(list(plan["sort"].items()))
    if plan.get("skip", 0) > 0:
        cursor = cursor.skip(plan["skip"])
    # Fetch one extra document to know whether the cap cut anything off.
    documents = list(cursor.limit(cap + 1).max_time_ms(MAX_TIME_MS))
    truncated = len(documents) > cap and (limit == 0 or limit > MAX_RESULTS)
    return [_clean(d) for d in documents[:cap]], truncated


def run_aggregate_query(collection: Collection, plan: dict[str, Any]) -> tuple[list[dict], bool]:
    """aggregate() from a plan, with a $limit appended so at most MAX_RESULTS (+1 to detect truncation) return."""
    pipeline = list(plan["pipeline"]) + [{"$limit": MAX_RESULTS + 1}]
    documents = list(collection.aggregate(pipeline, maxTimeMS=MAX_TIME_MS, allowDiskUse=True))
    return [_clean(d) for d in documents[:MAX_RESULTS]], len(documents) > MAX_RESULTS


def count_documents(collection: Collection, filter_dict: dict | None = None) -> int:
    return collection.count_documents(filter_dict or {}, maxTimeMS=MAX_TIME_MS)


def run_plan(db: Database, plan: dict[str, Any]) -> dict[str, Any]:
    """Run a plan. Returns {"count": n} or {"documents": [...], "truncated": bool}."""
    collection = db[plan["collection"]]
    if plan["operation"] == "count":
        return {"count": count_documents(collection, plan["filter"])}
    runner = run_aggregate_query if plan["operation"] == "aggregate" else run_find_query
    documents, truncated = runner(collection, plan)
    return {"documents": documents, "truncated": truncated}


def collection_counts(db: Database) -> dict[str, int]:
    """Document count for every collection in the database, sorted by name."""
    return {name: db[name].estimated_document_count() for name in sorted(db.list_collection_names())}
