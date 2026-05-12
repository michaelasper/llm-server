from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import write_jsonl

from benchmarks.utils import (
    as_dict,
    as_list,
    as_list_of_dicts,
    dedupe,
    dedupe_simple,
    dedupe_tuple,
    excerpt,
    excerpt_strict,
    first_record,
    last_record,
    mapping_or_empty,
    number_list,
    optional_float,
    optional_int,
    optional_int_strict,
    optional_string,
    optional_string_coerce,
    percentile,
    read_jsonl,
    require_mapping,
    safe_path_component,
    string_list,
    string_list_strict,
    string_tuple,
    text,
)


def test_read_jsonl_nonexistent_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        read_jsonl(tmp_path / "nope.jsonl")


def test_read_jsonl_empty_file_returns_empty(tmp_path: Path):
    p = tmp_path / "empty.jsonl"
    p.write_text("", encoding="utf-8")
    assert read_jsonl(p) == []


def test_read_jsonl_only_blank_lines_returns_empty(tmp_path: Path):
    p = tmp_path / "blanks.jsonl"
    p.write_text("\n\n   \n\n", encoding="utf-8")
    assert read_jsonl(p) == []


def test_read_jsonl_single_valid_object(tmp_path: Path):
    p = tmp_path / "one.jsonl"
    write_jsonl(p, [{"record_type": "alpha", "value": 1}])
    result = read_jsonl(p)
    assert len(result) == 1
    assert result[0]["record_type"] == "alpha"


def test_read_jsonl_multiple_valid_objects(tmp_path: Path):
    p = tmp_path / "multi.jsonl"
    write_jsonl(p, [{"record_type": "a"}, {"record_type": "b"}, {"record_type": "c"}])
    result = read_jsonl(p)
    assert len(result) == 3
    assert [r["record_type"] for r in result] == ["a", "b", "c"]


def test_read_jsonl_invalid_json_line_skipped(tmp_path: Path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"ok": true}\nnot json\n{"also": true}\n', encoding="utf-8")
    result = read_jsonl(p)
    assert len(result) == 2


def test_read_jsonl_non_dict_values_skipped(tmp_path: Path):
    p = tmp_path / "nondict.jsonl"
    lines = [
        json.dumps([1, 2, 3]),
        json.dumps(42),
        json.dumps("hello"),
        json.dumps(None),
        json.dumps(True),
        json.dumps({"record_type": "kept"}),
    ]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = read_jsonl(p)
    assert len(result) == 1
    assert result[0]["record_type"] == "kept"


def test_read_jsonl_blank_whitespace_lines_skipped(tmp_path: Path):
    p = tmp_path / "mixed.jsonl"
    p.write_text('{"a":1}\n   \n{"b":2}\n\n', encoding="utf-8")
    result = read_jsonl(p)
    assert len(result) == 2


def test_read_jsonl_unicode_content(tmp_path: Path):
    p = tmp_path / "unicode.jsonl"
    write_jsonl(p, [{"emoji": "🎉", "text": "日本語テスト"}])
    result = read_jsonl(p)
    assert result[0]["emoji"] == "🎉"
    assert result[0]["text"] == "日本語テスト"


def test_read_jsonl_no_trailing_newline(tmp_path: Path):
    p = tmp_path / "notrail.jsonl"
    p.write_text('{"x": 1}\n{"x": 2}', encoding="utf-8")
    result = read_jsonl(p)
    assert len(result) == 2


def test_first_record_empty_list_returns_none():
    assert first_record([], "anything") is None


def test_first_record_no_match_returns_none():
    records = [{"record_type": "alpha"}, {"record_type": "beta"}]
    assert first_record(records, "gamma") is None


def test_first_record_single_match():
    records = [{"record_type": "alpha", "val": 1}]
    assert first_record(records, "alpha") == {"record_type": "alpha", "val": 1}


def test_first_record_multiple_matches_returns_first():
    records = [
        {"record_type": "alpha", "val": 1},
        {"record_type": "beta"},
        {"record_type": "alpha", "val": 2},
    ]
    result = first_record(records, "alpha")
    assert result["val"] == 1


def test_first_record_records_without_record_type_key():
    records = [{"name": "no_type"}, {"record_type": "alpha"}]
    assert first_record(records, "alpha") == {"record_type": "alpha"}


def test_first_record_empty_string_record_type_match():
    records = [{"record_type": "", "val": "blank"}, {"record_type": "alpha"}]
    result = first_record(records, "")
    assert result["val"] == "blank"


def test_last_record_empty_list_returns_none():
    assert last_record([], "anything") is None


def test_last_record_no_match_returns_none():
    records = [{"record_type": "alpha"}, {"record_type": "beta"}]
    assert last_record(records, "gamma") is None


def test_last_record_single_match():
    records = [{"record_type": "alpha", "val": 1}]
    assert last_record(records, "alpha") == {"record_type": "alpha", "val": 1}


def test_last_record_multiple_matches_returns_last():
    records = [
        {"record_type": "alpha", "val": 1},
        {"record_type": "beta"},
        {"record_type": "alpha", "val": 2},
    ]
    result = last_record(records, "alpha")
    assert result["val"] == 2


def test_require_mapping_valid_dict():
    assert require_mapping({"a": 1}, "test") == {"a": 1}


def test_require_mapping_none_raises():
    with pytest.raises(ValueError, match="test_label"):
        require_mapping(None, "test_label")


def test_require_mapping_list_raises():
    with pytest.raises(ValueError):
        require_mapping([1, 2], "mylist")


def test_require_mapping_str_raises():
    with pytest.raises(ValueError):
        require_mapping("hello", "mystr")


def test_require_mapping_int_raises():
    with pytest.raises(ValueError):
        require_mapping(42, "myint")


def test_require_mapping_tuple_raises():
    with pytest.raises(ValueError):
        require_mapping((1, 2), "mytuple")


def test_require_mapping_empty_dict():
    assert require_mapping({}, "empty") == {}


def test_require_mapping_error_message_contains_label():
    with pytest.raises(ValueError, match="my_special_label must be a mapping"):
        require_mapping(None, "my_special_label")


def test_as_dict_valid_dict():
    assert as_dict({"x": 1}) == {"x": 1}


def test_as_dict_none_returns_empty():
    assert as_dict(None) == {}


def test_as_dict_list_returns_empty():
    assert as_dict([1, 2]) == {}


def test_as_dict_empty_dict():
    assert as_dict({}) == {}


def test_as_list_of_dicts_list_of_dicts():
    assert as_list_of_dicts([{"a": 1}, {"b": 2}]) == [{"a": 1}, {"b": 2}]


def test_as_list_of_dicts_mixed_filters_to_dicts():
    result = as_list_of_dicts([{"a": 1}, "string", 42, {"b": 2}, None])
    assert result == [{"a": 1}, {"b": 2}]


def test_as_list_of_dicts_not_list_returns_empty():
    assert as_list_of_dicts("not a list") == []


def test_as_list_of_dicts_none_returns_empty():
    assert as_list_of_dicts(None) == []


def test_as_list_of_dicts_empty_list():
    assert as_list_of_dicts([]) == []


def test_as_list_returns_list():
    assert as_list([1, 2, 3]) == [1, 2, 3]


def test_as_list_tuple_returns_empty():
    assert as_list((1, 2)) == []


def test_as_list_none_returns_empty():
    assert as_list(None) == []


def test_string_list_ints_stringified():
    assert string_list([1, 2, 3]) == ["1", "2", "3"]


def test_string_list_mixed_types_stringified():
    assert string_list([1, "hello", True, None]) == ["1", "hello", "True", "None"]


def test_string_list_not_list_returns_empty():
    assert string_list("hello") == []


def test_string_list_strict_list_of_strings():
    assert string_list_strict(["a", "b", "c"]) == ["a", "b", "c"]


def test_string_list_strict_mixed_filters_to_strings():
    assert string_list_strict(["a", 1, True, None, "b"]) == ["a", "b"]


def test_string_list_strict_not_list_returns_empty():
    assert string_list_strict("hello") == []


def test_number_list_ints_become_floats():
    assert number_list([1, 2, 3]) == [1.0, 2.0, 3.0]


def test_number_list_floats_preserved():
    assert number_list([1.5, 2.7]) == [1.5, 2.7]


def test_number_list_bools_excluded():
    assert number_list([True, False, 1, 0]) == [1.0, 0.0]


def test_number_list_mixed_filters():
    result = number_list([1, "two", 3.0, True, None, 4.5])
    assert result == [1.0, 3.0, 4.5]


def test_number_list_not_list_returns_empty():
    assert number_list("hello") == []


def test_text_none_returns_empty():
    assert text(None) == ""


def test_text_string_returned():
    assert text("hello") == "hello"


def test_text_int_becomes_string():
    assert text(42) == "42"


def test_text_empty_string_returned():
    assert text("") == ""


def test_optional_string_string_returned():
    assert optional_string("hello") == "hello"


def test_optional_string_none_returns_none():
    assert optional_string(None) is None


def test_optional_string_int_returns_none():
    assert optional_string(42) is None


def test_optional_string_empty_string_returned():
    assert optional_string("") == ""


def test_optional_string_coerce_none_returns_none():
    assert optional_string_coerce(None) is None


def test_optional_string_coerce_string_returned():
    assert optional_string_coerce("hello") == "hello"


def test_optional_string_coerce_int_becomes_string():
    assert optional_string_coerce(42) == "42"


def test_optional_string_coerce_bool_becomes_string():
    assert optional_string_coerce(True) == "True"
    assert optional_string_coerce(False) == "False"


def test_optional_int_none_returns_none():
    assert optional_int(None) is None


def test_optional_int_int_returned():
    assert optional_int(42) == 42


def test_optional_int_string_int_parsed():
    assert optional_int("42") == 42


def test_optional_int_float_truncated():
    assert optional_int(3.7) == 3


def test_optional_int_non_numeric_string_returns_none():
    assert optional_int("hello") is None


def test_optional_int_empty_string_returns_none():
    assert optional_int("") is None


def test_optional_int_strict_none_returns_none():
    assert optional_int_strict(None) is None


def test_optional_int_strict_int_returned():
    assert optional_int_strict(42) == 42


def test_optional_int_strict_string_int_parsed():
    assert optional_int_strict("42") == 42


def test_optional_int_strict_non_numeric_raises():
    with pytest.raises(ValueError):
        optional_int_strict("hello")


def test_optional_float_none_returns_none():
    assert optional_float(None) is None


def test_optional_float_float_returned():
    assert optional_float(3.14) == 3.14


def test_optional_float_int_becomes_float():
    assert optional_float(42) == 42.0


def test_optional_float_string_float_parsed():
    assert optional_float("3.14") == 3.14


def test_optional_float_non_numeric_returns_none():
    assert optional_float("hello") is None


def test_string_tuple_none_returns_empty():
    assert string_tuple(None) == ()


def test_string_tuple_single_string():
    assert string_tuple("hello") == ("hello",)


def test_string_tuple_list_becomes_tuple():
    assert string_tuple(["a", "b", "c"]) == ("a", "b", "c")


def test_string_tuple_not_list_tuple_string_returns_empty():
    assert string_tuple(42) == ()
    assert string_tuple({"a": 1}) == ()


def test_string_tuple_empty_list():
    assert string_tuple([]) == ()


def test_dedupe_empty_list():
    assert dedupe([]) == []


def test_dedupe_duplicates_removed_order_preserved():
    assert dedupe(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_dedupe_none_values_skipped():
    assert dedupe(["a", None, "b"]) == ["a", "b"]


def test_dedupe_empty_strings_skipped():
    assert dedupe(["a", "", "b"]) == ["a", "b"]


def test_dedupe_mixed_types_same_str_deduped():
    assert dedupe([1, "1", 2]) == ["1", "2"]


def test_dedupe_simple_empty_list():
    assert dedupe_simple([]) == []


def test_dedupe_simple_duplicates_removed():
    assert dedupe_simple(["a", "b", "a", "c"]) == ["a", "b", "c"]


def test_dedupe_simple_preserves_types():
    assert dedupe_simple([1, "1", 2, 1]) == [1, "1", 2]


def test_dedupe_simple_none_kept():
    assert dedupe_simple([None, "a", None]) == [None, "a"]


def test_dedupe_tuple_empty():
    assert dedupe_tuple(()) == ()


def test_dedupe_tuple_duplicates_removed():
    assert dedupe_tuple(("a", "b", "a", "c")) == ("a", "b", "c")


def test_dedupe_tuple_order_preserved():
    assert dedupe_tuple(("x", "y", "z", "y")) == ("x", "y", "z")


def test_excerpt_none_returns_empty():
    assert excerpt(None) == ""


def test_excerpt_short_string():
    assert excerpt("hello") == "hello"


def test_excerpt_long_string_truncated():
    result = excerpt("a" * 400)
    assert result.endswith("...")
    assert len(result) == 360


def test_excerpt_whitespace_collapsed():
    assert excerpt("hello   world\n\nfoo") == "hello world foo"


def test_excerpt_custom_limit():
    result = excerpt("a" * 50, limit=20)
    assert result.endswith("...")
    assert len(result) == 20


def test_excerpt_exact_limit_no_truncation():
    s = "a" * 360
    assert excerpt(s) == s


def test_excerpt_strict_none_returns_empty():
    assert excerpt_strict(None) == ""


def test_excerpt_strict_non_string_returns_empty():
    assert excerpt_strict(42) == ""


def test_excerpt_strict_valid_string():
    assert excerpt_strict("hello world") == "hello world"


def test_excerpt_strict_long_string_truncated():
    result = excerpt_strict("a" * 600)
    assert result.endswith("...")
    assert len(result) == 500


def test_percentile_empty_returns_zero():
    assert percentile([], 0.5) == 0.0


def test_percentile_single_value_any_pct():
    assert percentile([42.0], 0.0) == 42.0
    assert percentile([42.0], 0.5) == 42.0
    assert percentile([42.0], 1.0) == 42.0


def test_percentile_pct_zero_returns_min():
    assert percentile([1.0, 5.0, 10.0], 0.0) == 1.0


def test_percentile_pct_one_returns_max():
    assert percentile([1.0, 5.0, 10.0], 1.0) == 10.0


def test_percentile_pct_half_two_values():
    result = percentile([1.0, 3.0], 0.5)
    assert result == 2.0


def test_percentile_unsorted_input():
    result = percentile([10.0, 1.0, 5.0], 0.5)
    assert result == 5.0


def test_percentile_rounded_to_three_decimals():
    result = percentile([1.0, 2.0], 0.33)
    assert result == round(1.0 + (1.0 * 0.33), 3)


def test_safe_path_component_alphanumeric_unchanged():
    assert safe_path_component("hello123") == "hello123"


def test_safe_path_component_spaces_become_underscores():
    assert safe_path_component("hello world") == "hello_world"


def test_safe_path_component_dots_dashes_underscores_kept():
    assert safe_path_component("my-file_v2.0") == "my-file_v2.0"


def test_safe_path_component_leading_trailing_stripped():
    assert safe_path_component("...hello___") == "hello"


def test_safe_path_component_all_special_returns_unknown():
    assert safe_path_component("@#$%") == "unknown"


def test_safe_path_component_empty_returns_unknown():
    assert safe_path_component("") == "unknown"


def test_mapping_or_empty_dict():
    assert mapping_or_empty({"a": 1}) == {"a": 1}


def test_mapping_or_empty_none():
    assert mapping_or_empty(None) == {}


def test_mapping_or_empty_non_dict():
    assert mapping_or_empty("hello") == {}
    assert mapping_or_empty([1, 2]) == {}
    assert mapping_or_empty(42) == {}


def test_integration_read_jsonl_then_first_record(tmp_path: Path):
    p = tmp_path / "pipeline.jsonl"
    write_jsonl(p, [
        {"record_type": "alpha", "val": 1},
        {"record_type": "beta", "val": 2},
        {"record_type": "alpha", "val": 3},
    ])
    records = read_jsonl(p)
    result = first_record(records, "alpha")
    assert result["val"] == 1


def test_integration_read_jsonl_then_last_record(tmp_path: Path):
    p = tmp_path / "pipeline.jsonl"
    write_jsonl(p, [
        {"record_type": "alpha", "val": 1},
        {"record_type": "beta", "val": 2},
        {"record_type": "alpha", "val": 3},
    ])
    records = read_jsonl(p)
    result = last_record(records, "alpha")
    assert result["val"] == 3
