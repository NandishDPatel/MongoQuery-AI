"""data/metadata must be well-formed: every listed collection has a file, and every field is fully described."""

import pytest

from mongoquery.config import METADATA_DIR
from mongoquery.metadata import collection_names, load_collection_metadata, load_database_metadata, schema_for_llm

TYPES = {"string", "int", "double", "bool", "date", "array", "object"}


def check_fields(fields, where):
    names = [f["name"] for f in fields]
    assert len(names) == len(set(names)), f"{where}: duplicate field names"
    for f in fields:
        path = f"{where}.{f['name']}"
        assert f["type"] in TYPES, f"{path}: unknown type {f['type']}"
        assert f["description"].strip(), f"{path}: empty description"
        if f["type"] == "object":
            check_fields(f["fields"], path)
        if f["type"] == "array":
            items = f["items"]
            assert items["type"] in TYPES, f"{path}[]: unknown type"
            if items["type"] == "object":
                check_fields(items["fields"], f"{path}[]")


def resolve(fields, dotted):
    """True if a dotted path such as items.product_id is a described field."""
    head, _, rest = dotted.partition(".")
    field = next((f for f in fields if f["name"] == head), None)
    if field is None:
        return False
    if not rest:
        return True
    children = field.get("fields") or field.get("items", {}).get("fields") or []
    return resolve(children, rest)


def test_every_metadata_file_is_listed():
    listed = {c["metadata_file"] for c in load_database_metadata()["collections"]}
    on_disk = {p.name for p in METADATA_DIR.glob("*.json")} - {"database.json"}
    assert listed == on_disk


@pytest.mark.parametrize("collection", collection_names())
def test_collection_metadata_is_well_formed(collection):
    meta = load_collection_metadata(collection)
    assert meta["collection"] == collection
    assert meta["database"] == load_database_metadata()["database"]
    check_fields(meta["fields"], collection)
    assert resolve(meta["fields"], meta["primary_key"])
    assert meta["example_questions"]


@pytest.mark.parametrize("collection", collection_names())
def test_relationships_point_at_described_fields(collection):
    meta = load_collection_metadata(collection)
    for r in meta["relationships"]:
        assert resolve(meta["fields"], r["field"]), f"{collection}: {r['field']} not described"
        target, _, path = r["references"].partition(".")
        assert target in collection_names(), f"{collection}: unknown collection {target}"
        assert resolve(load_collection_metadata(target)["fields"], path), f"{r['references']} not described"


def test_schema_prompt_stays_small():
    # The whole schema goes into every LLM call; Groq's free tier allows ~8k tokens a minute.
    assert len(schema_for_llm()) / 4 < 4000


def test_required_paths_keep_keys_and_links_between_chosen_collections():
    from mongoquery.metadata import required_paths
    assert required_paths(["orders"]) == {"orders": {"order_id"}}
    assert required_paths(["orders", "reviews"]) == {"orders": {"order_id", "review.review_id"},
                                                     "reviews": {"review_id", "order_id"}}


def test_selected_schema_keeps_parents_of_chosen_fields():
    from mongoquery.metadata import schema_for_llm
    text = schema_for_llm({"orders": {"items.price"}})
    assert "- items (array of objects)" in text and "- items.price (double)" in text
    assert "- items.freight_value" not in text and "- status" not in text


def test_long_lists_are_only_sent_when_a_chosen_field_needs_them():
    from mongoquery.metadata import schema_for_llm
    assert "Valid names:" not in schema_for_llm({"orders": {"delivery_days"}})
    assert "Valid names:" in schema_for_llm({"orders": {"items.category"}})
    assert "SP = São Paulo" in schema_for_llm({"orders": {"customer.state"}})
    assert "SP = São Paulo" in schema_for_llm()  # the full schema keeps everything
