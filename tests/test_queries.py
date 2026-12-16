from datetime import datetime

import mongomock
import pytest

from mongoquery.db.queries import MAX_RESULTS, run_plan


def plan(**overrides):
    base = {"collection": "items", "operation": "find", "filter": {}, "projection": {},
            "sort": {}, "limit": 0, "skip": 0, "pipeline": []}
    base.update(overrides)
    return base


@pytest.fixture
def db():
    database = mongomock.MongoClient().db
    database.items.insert_many([
        {"n": i, "group": "even" if i % 2 == 0 else "odd", "at": datetime(2018, 1, 1 + i % 28)}
        for i in range(MAX_RESULTS + 20)
    ])
    return database


def test_find_caps_results_and_reports_truncation(db):
    result = run_plan(db, plan())
    assert len(result["documents"]) == MAX_RESULTS and result["truncated"]


def test_explicit_small_limit_is_not_truncation(db):
    result = run_plan(db, plan(limit=5, sort={"n": -1}))
    assert [d["n"] for d in result["documents"]] == [119, 118, 117, 116, 115] and not result["truncated"]


def test_ids_are_strings(db):
    assert isinstance(run_plan(db, plan(limit=1))["documents"][0]["_id"], str)


def test_count_with_a_date_filter(db):
    assert run_plan(db, plan(operation="count", filter={"at": {"$gte": datetime(2018, 1, 27)}})) == {"count": 8}


def test_aggregate_groups(db):
    result = run_plan(db, plan(operation="aggregate", pipeline=[
        {"$group": {"_id": "$group", "total": {"$sum": "$n"}}}, {"$sort": {"_id": 1}},
    ]))
    assert result == {"documents": [{"_id": "even", "total": 3540}, {"_id": "odd", "total": 3600}], "truncated": False}


def test_aggregate_is_capped(db):
    result = run_plan(db, plan(operation="aggregate", pipeline=[{"$match": {}}]))
    assert len(result["documents"]) == MAX_RESULTS and result["truncated"]
