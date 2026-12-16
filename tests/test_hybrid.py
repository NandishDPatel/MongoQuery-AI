"""Hybrid mode's local parts: memory (same / similar questions) and the collection shortlist. No LLM calls."""

import json

import pytest

from mongoquery.llm import choose_collections, write_query
from mongoquery.metadata import collection_names
from mongoquery.retrieval import CollectionShortlist, ExampleStore, content_words
from mongoquery.retrieval.shortlist import SHORTLIST_MARGIN
from mongoquery.services.hybrid import check_memory

from fakes import FakeEmbedder, FakeLLM

SEED = [
    {"question": "Revenue by customer state in 2018",
     "plan": {"collection": "orders", "operation": "aggregate", "pipeline": [
         {"$group": {"_id": "$customer.state", "revenue": {"$sum": "$payment_total"}}}], "explanation": "x"}},
    {"question": "How many orders were canceled?",
     "plan": {"collection": "orders", "operation": "count", "filter": {"status": "canceled"}, "explanation": "x"}},
]
COUNT = {"collection": "orders", "operation": "count", "filter": {"status": "delivered"}, "explanation": "x"}


@pytest.fixture
def store(tmp_path):
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps(SEED))
    return ExampleStore(FakeEmbedder(), seed, tmp_path / "learned.json")


def test_content_words_ignore_filler_and_plurals():
    assert content_words("Show me the top 10 sellers by revenue") == content_words("top 10 seller revenue")
    assert content_words("Sellers in RJ") != content_words("Sellers in SP")
    assert content_words("orders in 2017") != content_words("orders in 2018")


def test_same_question_is_found_in_memory(store):
    memory = check_memory("how many orders were canceled", store)
    assert memory["exact"]["plan"]["filter"] == {"status": "canceled"}
    # The exact hit is not offered a second time as a "similar" question.
    assert all(o["question"] != "How many orders were canceled?" for o in memory["similar"])


def test_similar_question_is_offered_not_reused_silently(store, monkeypatch):
    # The fake embedder's word overlap scores paraphrases lower than a real model does.
    monkeypatch.setattr("mongoquery.services.hybrid.SIMILAR_OFFER", 0.7)
    memory = check_memory("Revenue by customer state in 2017", store)
    assert memory["exact"] is None  # a different year is never the same question
    assert memory["similar"][0]["question"] == "Revenue by customer state in 2018"
    assert memory["examples"][0]["question"] == "Revenue by customer state in 2018"


def test_unrelated_question_gets_nothing_from_memory(store):
    memory = check_memory("what is the weather in Lisbon", store)
    assert memory["exact"] is None and memory["similar"] == [] and memory["examples"] == []


def test_saved_answer_becomes_a_memory_hit(store):
    assert store.add("Orders from Rio", COUNT)
    assert not store.add("orders from rio", COUNT)  # same question: not added twice
    assert check_memory("Show me orders from Rio", store)["exact"]["plan"] == COUNT
    assert json.loads(store.learned_file.read_text())[0]["question"] == "Orders from Rio"


def test_examples_are_shown_to_the_query_writer(store):
    llm = FakeLLM(COUNT)
    write_query("Revenue by customer state in 2017", llm, examples=[store.examples[0]])
    assert "Verified queries for similar questions" in llm.calls[0][1]
    assert "Revenue by customer state in 2018" in llm.calls[0][1]


def test_shortlist_keeps_relevant_collections_without_a_fixed_number():
    shortlist = CollectionShortlist(FakeEmbedder())
    found = shortlist.shortlist("latitude and longitude coordinates of a zip code")
    assert found.collections[0] == "geolocation"
    assert set(found.scores) == set(collection_names())
    assert len(found.collections) >= 1
    # Everything within the margin of the best score is kept, in score order.
    best = max(found.scores.values())
    assert found.collections == sorted((n for n, s in found.scores.items() if s >= best - SHORTLIST_MARGIN),
                                       key=found.scores.get, reverse=True)


def test_collections_agent_only_reads_the_shortlist():
    llm = FakeLLM({"collections": [{"name": "orders", "reason": "r"}, {"name": "sellers", "reason": "s"}]})
    picked = choose_collections("task", llm, candidates=["orders", "reviews"])
    assert picked == [{"name": "orders", "reason": "r"}]  # sellers was not a candidate
    assert "## orders" in llm.calls[0][0] and "## sellers" not in llm.calls[0][0]


def test_collections_agent_may_pick_many_or_none():
    every = [{"name": n, "reason": "needed"} for n in collection_names()]
    assert len(choose_collections("task", FakeLLM({"collections": every}))) == len(collection_names())
    assert choose_collections("weather", FakeLLM({"collections": []})) == []
