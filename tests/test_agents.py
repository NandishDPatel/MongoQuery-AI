"""The agents with a scripted fake LLM: what goes in, what comes out, and how bad replies are handled."""

import pytest

from mongoquery.llm import LLMError, choose_collections, choose_fields, understand_intent, write_query
from mongoquery.query import PlanError
from mongoquery.services import run_step

from fakes import FakeLLM


def query(**overrides):
    plan = {"collection": "orders", "operation": "count", "filter": {"status": "delivered"}, "explanation": "x"}
    plan.update(overrides)
    return plan


def test_intent_clear():
    llm = FakeLLM({"status": "clear", "task": "Count delivered orders.", "assumptions": ["all time"]})
    intent = understand_intent("how many delivered orders?", llm)
    assert intent["status"] == "clear" and intent["task"] == "Count delivered orders."
    assert intent["assumptions"] == ["all time"]
    assert "Database: Olist" in llm.calls[0][0]  # the prompt carries the database description


def test_intent_passes_earlier_answers_and_cannot_ask_when_told_to_decide():
    llm = FakeLLM({"status": "needs_clarification", "clarifying_question": "City or state?", "options": ["City"]})
    intent = understand_intent("orders from rio", llm, [{"question": "City or state?", "answer": "the state"}],
                               must_decide=True)
    assert intent["status"] == "clear"  # asking again is not allowed
    assert "The user answered: the state" in llm.calls[0][1]
    assert "MUST NOT" in llm.calls[0][0]


def test_intent_rejects_unknown_status():
    with pytest.raises(PlanError):
        understand_intent("x", FakeLLM({"status": "maybe"}))


def test_collections_keep_known_names_in_metadata_order():
    llm = FakeLLM({"collections": [{"name": "reviews", "reason": "comments"}, {"name": "payroll"},
                                   {"name": "orders", "reason": "dates"}]})
    assert choose_collections("task", llm) == [{"name": "orders", "reason": "dates"},
                                               {"name": "reviews", "reason": "comments"}]


def test_collections_drops_unknown_names():
    assert choose_collections("task", FakeLLM({"collections": [{"name": "payroll"}]})) == []


def test_fields_expand_parents_and_drop_unknown_paths():
    llm = FakeLLM({"fields": {"orders": ["status", "payments", "nonsense"]}, "notes": "n"})
    selection, notes = choose_fields("task", ["orders"], llm)
    assert selection["orders"] == {"status", "payments.sequence", "payments.type", "payments.installments",
                                   "payments.value"}
    assert notes == "n"


def test_fields_receive_extra_context():
    llm = FakeLLM({"fields": {"orders": ["status"]}})
    choose_fields("task", ["orders"], llm, extra_context="only 2018")
    assert "only 2018" in llm.calls[0][1]


def test_write_query_with_the_full_schema():
    llm = FakeLLM(query())
    result = write_query("how many delivered orders?", llm)
    assert result["plan"]["filter"] == {"status": "delivered"} and result["warnings"] == [] and result["attempts"] == 1
    assert "## Collection geolocation" in llm.calls[0][0]


def test_write_query_with_a_selection_sends_only_the_chosen_fields():
    llm = FakeLLM(query())
    write_query("task", llm, {"orders": {"order_id", "status"}})
    system = llm.calls[0][0]
    assert "- status (string)" in system and "- payment_total" not in system and "## Collection reviews" not in system


def test_write_query_retries_once_when_fields_are_unknown():
    llm = FakeLLM(query(filter={"state": "SP"}), query(filter={"customer.state": "SP"}))
    result = write_query("orders from SP", llm)
    assert result["attempts"] == 2 and result["warnings"] == []
    assert "not in the schema: state" in llm.calls[1][1]


def test_write_query_keeps_warnings_if_the_retry_is_still_wrong():
    llm = FakeLLM(query(filter={"state": "SP"}), query(filter={"state": "SP"}))
    assert write_query("orders from SP", llm)["warnings"] == ["state"]


def test_write_query_outside_the_selection_is_a_warning():
    llm = FakeLLM(query(filter={"is_late": True}), query(filter={"is_late": True}))
    result = write_query("late", llm, {"orders": {"order_id", "status"}})
    assert result["warnings"] == ["is_late"]


def test_write_query_rejects_collections_outside_the_selection():
    with pytest.raises(PlanError):
        write_query("task", FakeLLM(query(collection="reviews")), {"orders": {"order_id"}})


def test_fix_sends_the_failed_query_and_error_back():
    llm = FakeLLM(query())
    failed = {"collection": "orders", "operation": "count", "filter": {"x": 1}}
    write_query("q", llm, previous=failed, error="bad operator")
    assert '"filter": {"x": 1}' in llm.calls[0][1] and "Error: bad operator" in llm.calls[0][1]


def test_run_step_turns_rate_limits_into_a_friendly_error():
    step = run_step(write_query, "q", FakeLLM(Exception("Error code: 429 rate limit reached")))
    assert not step["ok"] and "rate limit" in step["error"]


def test_daily_limit_says_how_long_to_wait():
    from mongoquery.llm.client import rate_limit_message
    daily = ("Error code: 429 - Rate limit reached for model `openai/gpt-oss-120b` on tokens per day (TPD): "
             "Limit 200000, Used 198101, Requested 3222. Please try again in 9m31.536s. Need more tokens?")
    message = rate_limit_message(daily, "openai/gpt-oss-120b")
    assert "daily limit" in message and "9m 32s" in message and "few seconds" not in message
    minute = "429 Rate limit reached on tokens per minute (TPM). Please try again in 577ms."
    assert rate_limit_message(minute, "m") == "The language model is busy (Groq rate limit). Try again in about 1s."
    assert "few seconds" in rate_limit_message("429 rate limit", "m")


def test_llm_error_type():
    with pytest.raises(LLMError):
        understand_intent("x", FakeLLM(Exception("connection reset")))


def test_invalid_json_from_the_provider_is_retried_with_a_hint():
    llm = FakeLLM(Exception("Error code: 400 - json_validate_failed"), query())
    assert write_query("q", llm)["plan"]["operation"] == "count"
    assert "not valid JSON" in llm.calls[1][1]


def test_unparseable_reply_is_retried_once_then_reported():
    step = run_step(write_query, "q", FakeLLM("oops", "still oops"))
    assert not step["ok"] and step["raw"] == "still oops"


class RejectedJSON(Exception):
    body = {"error": {"code": "json_validate_failed",
                      "failed_generation": '{"collection": "orders", "operation": "count", "filter": {}}}'}}

    def __str__(self):
        return "Error code: 400 - json_validate_failed"


def test_output_rejected_by_the_provider_is_repaired_without_another_call():
    llm = FakeLLM(RejectedJSON())
    assert write_query("q", llm)["plan"]["operation"] == "count"
    assert len(llm.calls) == 1
