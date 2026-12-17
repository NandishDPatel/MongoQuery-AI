from mongoquery.ui.chat import _facet_sections, _to_table

PLAN = {"operation": "aggregate", "projection": {}}


def test_facet_results_are_split_into_sections():
    docs = [{"top_sellers": [{"seller_id": "a", "distinct_states": 26}], "bottom_sellers": [{"seller_id": "b"}]}]
    assert list(_facet_sections(docs)) == ["top_sellers", "bottom_sellers"]


def test_ordinary_results_are_not_sections():
    assert _facet_sections([{"state": "SP", "orders": 3}]) is None
    assert _facet_sections([{"a": [1, 2]}]) is None
    assert _facet_sections([{"x": [{}]}, {"x": [{}]}]) is None


def test_table_keeps_group_ids_for_aggregations_and_joins_plain_lists():
    df = _to_table([{"_id": "SP", "types": ["boleto", "voucher"]}], PLAN)
    assert df.to_dict("records") == [{"_id": "SP", "types": "boleto, voucher"}]
