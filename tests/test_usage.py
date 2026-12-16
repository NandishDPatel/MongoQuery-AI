from mongoquery.llm import write_query
from mongoquery.llm.usage import merge_usage, record_call, track
from mongoquery.services import run_step

from fakes import FakeLLM

COUNT = {"collection": "orders", "operation": "count", "filter": {}, "explanation": "x"}


def test_calls_are_counted_per_model_with_nested_meters():
    with track() as outer:
        record_call("big", {"prompt_tokens": 100, "completion_tokens": 30,
                            "completion_tokens_details": {"reasoning_tokens": 10}})
        with track() as inner:
            record_call("small", {"prompt_tokens": 40, "completion_tokens": 5})
    assert inner.total.as_dict() == {"calls": 1, "input_tokens": 40, "output_tokens": 5, "reasoning_tokens": 0,
                                     "estimated_calls": 0, "total_tokens": 45}
    assert outer.as_dict()["total"]["total_tokens"] == 175
    assert set(outer.by_model) == {"big", "small"}


def test_calls_outside_a_meter_are_ignored():
    record_call("big", {"prompt_tokens": 1})  # no meter open: nothing to do, no error


def test_failed_calls_count_as_calls_without_tokens():
    with track() as usage:
        record_call("big", None)
    assert usage.total.calls == 1 and usage.total.total_tokens == 0


def test_run_step_reports_usage_including_retries():
    llm = FakeLLM({**COUNT, "filter": {"nope": 1}}, COUNT, prompt_tokens=1000, completion_tokens=50)
    step = run_step(write_query, "q", llm)
    assert step["ok"] and step["usage"]["total"] == {"calls": 2, "input_tokens": 2000, "output_tokens": 100,
                                                     "reasoning_tokens": 10, "estimated_calls": 0,
                                                     "total_tokens": 2100}


def test_rate_limited_calls_cost_nothing():
    step = run_step(write_query, "q", FakeLLM(Exception("Error code: 429 rate limit")))
    assert not step["ok"] and step["usage"]["total"]["calls"] == 0


def test_rejected_json_is_estimated():
    class Rejected(Exception):
        def __str__(self):
            return "json_validate_failed"
    step = run_step(write_query, "q", FakeLLM(Rejected(), COUNT))
    assert step["usage"]["total"]["estimated_calls"] == 1 and step["usage"]["total"]["calls"] == 2


def test_run_step_reports_usage_on_failure_too():
    step = run_step(write_query, "q", FakeLLM("not json", "still not json"))
    assert not step["ok"] and step["usage"]["total"]["calls"] == 2


def test_merge_usage_adds_steps():
    a = {"by_model": {"m": {"calls": 1, "input_tokens": 10, "output_tokens": 2, "reasoning_tokens": 1}}}
    b = {"by_model": {"m": {"calls": 2, "input_tokens": 5, "output_tokens": 1, "reasoning_tokens": 0},
                      "n": {"calls": 1, "input_tokens": 1, "output_tokens": 1, "reasoning_tokens": 0}}}
    merged = merge_usage(a, None, b)
    assert merged["total"]["calls"] == 4 and merged["by_model"]["m"]["input_tokens"] == 15


def test_rejected_calls_are_estimated_not_zero():
    with track() as usage:
        record_call("big", None, prompt_text="x" * 4000)
    total = usage.total.as_dict()
    assert total["input_tokens"] == 1000 and total["estimated_calls"] == 1
