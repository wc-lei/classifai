"""Regression tests for built-in hooks and dataclass helpers."""

from __future__ import annotations

import pytest

from classifai.exceptions import HookError
from classifai.indexers import (
    CapitalisationStandardisingHook,
    DeduplicationHook,
    VectorStoreSearchInput,
    VectorStoreSearchOutput,
)
from classifai.indexers.hooks import RagHook


def make_search_output():
    """Create a two-row search output fixture."""
    return VectorStoreSearchOutput(
        {
            "query_id": ["1", "1"],
            "query_text": ["q", "q"],
            "doc_label": ["a", "b"],
            "doc_text": ["t1", "t2"],
            "rank": [1, 2],
            "score": [0.9, 0.8],
        }
    )


def test_deduplication_hook_invalid_method_raises_hook_error():
    """Invalid aggregation methods should raise HookError, not AttributeError."""
    with pytest.raises(HookError, match="Invalid method for DeduplicationHook"):
        DeduplicationHook(score_aggregation_method="invalid")


def test_rag_default_parser_preserves_specific_hook_errors():
    """Parser validation errors should not be rewritten by the generic handler."""
    output = make_search_output()

    with pytest.raises(HookError, match="JSON as a list"):
        RagHook._default_parse_LLM_response(output, "{}")

    with pytest.raises(HookError, match="length does not match"):
        RagHook._default_parse_LLM_response(output, "[]")


def test_capitalisation_hook_does_not_mutate_colname():
    """A string colname should remain a string after calling the hook."""
    hook = CapitalisationStandardisingHook(method="lower", colname="query")
    query = VectorStoreSearchInput({"id": ["1"], "query": ["HELLO WORLD"]})

    result = hook(query)

    assert hook.colname == "query"
    assert result["query"].tolist() == ["hello world"]
