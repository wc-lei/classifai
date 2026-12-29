"""Tests for request-size limits on server request models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from classifai.servers.pydantic_models import (
    EmbedRequestSet,
    ReverseSearchRequestSet,
    SearchRequestSet,
)


def test_search_request_entries_limit():
    """Search requests with more than the maximum entries should fail validation."""
    entries = [{"id": str(i), "query": "query"} for i in range(1001)]

    with pytest.raises(ValidationError):
        SearchRequestSet(entries=entries)


def test_reverse_search_request_entries_limit():
    """Reverse-search requests with more than the maximum entries should fail validation."""
    entries = [{"id": str(i), "doc_label": "7523"} for i in range(1001)]

    with pytest.raises(ValidationError):
        ReverseSearchRequestSet(entries=entries)


def test_embed_request_entries_limit():
    """Embed requests with more than the maximum entries should fail validation."""
    entries = [{"id": str(i), "text": "text"} for i in range(1001)]

    with pytest.raises(ValidationError):
        EmbedRequestSet(entries=entries)
