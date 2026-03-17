"""Tests for apps.brain.parsing — JSON extraction, float coercion, Jaccard similarity."""
from __future__ import annotations

import pytest

from apps.brain.parsing import coerce_float, jaccard_word_similarity, parse_json_response


class TestParseJsonResponse:
    """Tests for parse_json_response — extracting JSON from LLM output."""

    def test_valid_json_object(self) -> None:
        """Pure JSON string parses correctly."""
        result = parse_json_response('{"key": "value", "num": 42}')
        assert result == {'key': 'value', 'num': 42}

    def test_json_with_preamble_text(self) -> None:
        """JSON preceded by LLM preamble text is extracted."""
        text = 'Here is my analysis:\n{"score": 0.8, "reason": "good"}'
        result = parse_json_response(text)
        assert result == {'score': 0.8, 'reason': 'good'}

    def test_json_in_markdown_fences(self) -> None:
        """JSON wrapped in markdown code fences is extracted."""
        text = '```json\n{"mood": "happy"}\n```'
        result = parse_json_response(text)
        assert result == {'mood': 'happy'}

    def test_json_with_trailing_text(self) -> None:
        """JSON followed by trailing commentary is extracted."""
        text = 'Result: {"done": true} -- that is my answer.'
        result = parse_json_response(text)
        assert result == {'done': True}

    def test_empty_string_returns_none(self) -> None:
        """Empty string yields None."""
        assert parse_json_response('') is None

    def test_garbage_text_returns_none(self) -> None:
        """Non-JSON garbage returns None."""
        assert parse_json_response('this is not json at all') is None

    def test_none_raises(self) -> None:
        """None input raises AttributeError — function expects str."""
        with pytest.raises(AttributeError):
            parse_json_response(None)  # type: ignore[arg-type]

    def test_nested_braces_extracts_outermost(self) -> None:
        """Nested objects are parsed correctly — outermost object is returned."""
        text = '{"outer": {"inner": 1}}'
        result = parse_json_response(text)
        assert result == {'outer': {'inner': 1}}

    def test_nested_object(self) -> None:
        """Nested JSON object is parsed correctly."""
        result = parse_json_response('{"outer": {"inner": "value"}}')
        assert result == {'outer': {'inner': 'value'}}

    def test_deeply_nested(self) -> None:
        """Deeply nested JSON object is parsed correctly."""
        result = parse_json_response('{"a": {"b": {"c": 1}}}')
        assert result == {'a': {'b': {'c': 1}}}

    def test_nested_with_surrounding_text(self) -> None:
        """Nested JSON embedded in LLM prose is extracted."""
        text = 'Here is the result: {"dimensions": {"valence": 0.5, "arousal": 0.3}} done'
        result = parse_json_response(text)
        assert result == {'dimensions': {'valence': 0.5, 'arousal': 0.3}}

    def test_nested_array_of_objects(self) -> None:
        """JSON with nested array of objects is parsed correctly."""
        result = parse_json_response('{"items": [{"name": "a"}, {"name": "b"}]}')
        assert result == {'items': [{'name': 'a'}, {'name': 'b'}]}

    def test_flat_still_works(self) -> None:
        """Flat JSON still works after fix — regression guard."""
        result = parse_json_response('{"key": "value"}')
        assert result == {'key': 'value'}

    def test_whitespace_only_returns_none(self) -> None:
        """Whitespace-only input returns None."""
        assert parse_json_response('   \n\t  ') is None

    @pytest.mark.parametrize('val', [0, 42, [], False])
    def test_non_string_inputs_raise(self, val) -> None:
        """Non-string inputs raise AttributeError — function expects str."""
        with pytest.raises(AttributeError):
            parse_json_response(val)  # type: ignore[arg-type]


class TestCoerceFloat:
    """Tests for coerce_float — safe float coercion with clamping."""

    def test_normal_float(self) -> None:
        """Float within range passes through."""
        assert coerce_float(0.5, default=0.0) == 0.5

    def test_string_float(self) -> None:
        """Numeric string is coerced to float."""
        assert coerce_float('0.5', default=0.0) == 0.5

    def test_integer_input(self) -> None:
        """Integer is coerced to float."""
        assert coerce_float(1, default=0.0) == 1.0

    def test_clamp_above_hi(self) -> None:
        """Values above hi are clamped to hi."""
        assert coerce_float(5.0, default=0.0, hi=1.0) == 1.0

    def test_clamp_below_lo(self) -> None:
        """Values below lo are clamped to lo."""
        assert coerce_float(-3.0, default=0.5, lo=0.0) == 0.0

    def test_invalid_string_returns_default(self) -> None:
        """Unparseable string returns default."""
        assert coerce_float('not_a_number', default=0.42) == 0.42

    def test_none_returns_default(self) -> None:
        """None returns default."""
        assert coerce_float(None, default=0.7) == 0.7

    def test_custom_range(self) -> None:
        """Custom lo/hi range clamps correctly."""
        assert coerce_float(50, default=0.0, lo=10.0, hi=100.0) == 50.0
        assert coerce_float(5, default=0.0, lo=10.0, hi=100.0) == 10.0
        assert coerce_float(200, default=0.0, lo=10.0, hi=100.0) == 100.0

    def test_boundary_values(self) -> None:
        """Exact boundary values are not clamped."""
        assert coerce_float(0.0, default=0.5) == 0.0
        assert coerce_float(1.0, default=0.5) == 1.0


class TestJaccardWordSimilarity:
    """Tests for jaccard_word_similarity — word-set Jaccard index."""

    def test_identical_strings(self) -> None:
        """Identical strings have similarity 1.0."""
        assert jaccard_word_similarity('hello world', 'hello world') == 1.0

    def test_disjoint_strings(self) -> None:
        """Completely different words have similarity 0.0."""
        assert jaccard_word_similarity('hello world', 'foo bar') == 0.0

    def test_partial_overlap(self) -> None:
        """Partial overlap gives expected Jaccard score."""
        # words_a = {'the', 'cat', 'sat'}, words_b = {'the', 'dog', 'sat'}
        # intersection = {'the', 'sat'} = 2, union = {'the', 'cat', 'sat', 'dog'} = 4
        result = jaccard_word_similarity('the cat sat', 'the dog sat')
        assert result == pytest.approx(0.5)

    def test_empty_first_string(self) -> None:
        """Empty first string returns 0.0."""
        assert jaccard_word_similarity('', 'hello') == 0.0

    def test_empty_second_string(self) -> None:
        """Empty second string returns 0.0."""
        assert jaccard_word_similarity('hello', '') == 0.0

    def test_both_empty(self) -> None:
        """Both empty strings returns 0.0."""
        assert jaccard_word_similarity('', '') == 0.0

    def test_case_insensitivity(self) -> None:
        """Comparison is case-insensitive."""
        assert jaccard_word_similarity('Hello World', 'hello world') == 1.0

    def test_duplicate_words_ignored(self) -> None:
        """Duplicate words in input don't affect result (set-based)."""
        assert jaccard_word_similarity('hello hello hello', 'hello') == 1.0
