import json
from datetime import datetime

import pytest

from mongoquery.query import PlanError, parse_plan, to_shell_query, unknown_fields

COLLECTIONS = ["orders", "customers"]


def reply(**overrides):
    plan = {"collection": "orders", "operation": "find", "filter": {}, "projection": {},
            "sort": {}, "limit": 0, "skip": 0, "pipeline": [], "explanation": "x"}
    plan.update(overrides)
    return json.dumps(plan)


def test_parses_a_full_find():
    plan = parse_plan(reply(filter={"status": "delivered"}, sort={"payment_total": -1}, limit=5), COLLECTIONS)
    assert plan["filter"] == {"status": "delivered"}
    assert plan["sort"] == {"payment_total": -1} and plan["limit"] == 5


def test_fills_defaults_and_drops_unknown_keys():
    plan = parse_plan('{"collection": "customers", "filter": {"order_count": 2}, "extra": 1}', COLLECTIONS)
    assert plan == {"collection": "customers", "operation": "find", "filter": {"order_count": 2},
                    "projection": {}, "sort": {}, "limit": 0, "skip": 0, "pipeline": [], "explanation": ""}


def test_extracts_json_wrapped_in_markdown():
    assert parse_plan("Sure:\n```json\n" + reply(operation="count") + "\n```", COLLECTIONS)["operation"] == "count"


def test_null_collection_means_unanswerable():
    assert parse_plan(reply(collection=None), COLLECTIONS)["collection"] is None


def test_converts_extended_json_dates_everywhere():
    plan = parse_plan(reply(
        operation="aggregate",
        filter={"purchased_at": {"$gte": {"$date": "2018-01-01T00:00:00Z"}}},
        pipeline=[{"$match": {"purchased_at": {"$lt": {"$date": "2018-02-01"}}}}],
    ), COLLECTIONS)
    assert plan["filter"]["purchased_at"]["$gte"] == datetime(2018, 1, 1)
    assert plan["pipeline"][0]["$match"]["purchased_at"]["$lt"] == datetime(2018, 2, 1)


def test_time_zones_are_converted_to_utc():
    plan = parse_plan(reply(filter={"purchased_at": {"$gte": {"$date": "2018-01-01T03:00:00+03:00"}}}), COLLECTIONS)
    assert plan["filter"]["purchased_at"]["$gte"] == datetime(2018, 1, 1)


@pytest.mark.parametrize(
    "text",
    [
        "no json here",
        "{not valid json}",
        reply(collection="payroll"),
        reply(operation="delete"),
        reply(operation="aggregate", pipeline=[]),
        reply(operation="aggregate", pipeline=[{"$match": {}, "$limit": 1}]),
        reply(operation="aggregate", pipeline=[{"$out": "copy"}]),
        reply(operation="aggregate", pipeline=[{"$merge": {"into": "x"}}]),
        reply(operation="aggregate", pipeline=[{"$lookup": {"from": "secrets", "as": "x"}}]),
        reply(limit=-1),
        reply(sort={"payment_total": "desc"}),
        reply(filter=["not", "an", "object"]),
        reply(filter={"$where": "this.x > 3"}),
        reply(filter={"$or": [{"x": 4}, {"$function": {"body": "x"}}]}),
        reply(filter={"purchased_at": {"$date": "last tuesday"}}),
    ],
)
def test_rejects_unusable_or_unsafe_replies(text):
    with pytest.raises(PlanError) as e:
        parse_plan(text, COLLECTIONS)
    assert e.value.raw == text


def test_unknown_fields_in_find():
    plan = parse_plan(reply(filter={"status": "delivered", "price": {"$gt": 5}},
                            projection={"order_id": 1, "customer.state": 1, "_id": 0}), COLLECTIONS)
    assert unknown_fields(plan) == ["price"]


def test_unknown_fields_follow_the_pipeline_until_it_reshapes():
    plan = parse_plan(reply(operation="aggregate", pipeline=[
        {"$match": {"$or": [{"status": "delivered"}, {"is_lat": True}]}},
        {"$unwind": "$items"},
        {"$group": {"_id": "$items.category", "revenue": {"$sum": "$items.prize"}}},
        {"$sort": {"revenue": -1}},  # after $group: output fields, not checked
    ]), COLLECTIONS)
    assert unknown_fields(plan) == ["is_lat", "items.prize"]


def test_unknown_fields_respect_the_chosen_columns():
    plan = parse_plan(reply(filter={"status": "delivered", "customer.state": "SP"}), COLLECTIONS)
    assert unknown_fields(plan, {"status", "order_id"}) == ["customer.state"]
    assert unknown_fields(plan, {"status", "customer.state"}) == []


def test_shell_query_for_find_and_count():
    plan = parse_plan(reply(filter={"purchased_at": {"$gte": {"$date": "2018-01-01T00:00:00Z"}}},
                            projection={"order_id": 1}, sort={"payment_total": -1}, limit=5), COLLECTIONS)
    assert to_shell_query(plan) == (
        'db.orders.find({"purchased_at": {"$gte": ISODate("2018-01-01T00:00:00Z")}}, {"order_id": 1})'
        '.sort({"payment_total": -1}).limit(5)'
    )
    assert to_shell_query({**plan, "operation": "count"}).startswith("db.orders.countDocuments({")


def test_shell_query_for_aggregate():
    plan = parse_plan(reply(operation="aggregate", pipeline=[{"$match": {"status": "delivered"}}, {"$count": "n"}]),
                      COLLECTIONS)
    assert to_shell_query(plan) == 'db.orders.aggregate([\n  {"$match": {"status": "delivered"}},\n  {"$count": "n"}\n])'


def test_repairs_a_stray_closing_brace_inside_a_pipeline():
    # Real failure from the model: one "}" too many after a nested date, and the final "}" missing.
    broken = ('{"collection":"orders","operation":"aggregate","pipeline":[{"$match":{"purchased_at":'
              '{"$gte":{"$date":"2017-01-01T00:00:00Z"}}}}},{"$count":"n"}],"explanation":"x"')
    plan = parse_plan(broken, COLLECTIONS)
    assert plan["pipeline"][1] == {"$count": "n"}
    assert plan["pipeline"][0]["$match"]["purchased_at"]["$gte"] == datetime(2017, 1, 1)


def test_repair_leaves_brackets_inside_strings_alone():
    plan = parse_plan(reply(filter={"comment": {"$regex": 'a}[b"', "$options": "i"}}), COLLECTIONS)
    assert plan["filter"]["comment"]["$regex"] == 'a}[b"'


def test_repair_brackets_skips_string_contents():
    from mongoquery.query.plan import repair_brackets
    broken = '{"a": [{"text": "x}]\\"{"}}], "b": [1, 2}'
    assert json.loads(repair_brackets(broken)) == {"a": [{"text": 'x}]"{'}], "b": [1, 2]}
