"""Tests for the built-in search UI and server-side input caps."""

from __future__ import annotations

from typing import ClassVar

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from classifai.indexers.base import VectorStoreBase
from classifai.servers import get_server
from classifai.servers.pydantic_models import MAX_QUERY_LENGTH, SearchRequestEntry
from classifai.servers.ui import render_search_ui


class DummyStore(VectorStoreBase):
    """Minimal store used to verify server UI wiring without external calls."""

    supports_embed = False
    supports_reverse_search = False
    meta_data: ClassVar[dict] = {}
    hooks: ClassVar[dict] = {}
    batch_size = 128

    def search(self, query, n_results=10, batch_size=None):
        raise NotImplementedError


def test_render_search_ui_escapes_endpoint_names():
    """Endpoint names must be escaped in HTML and safely embedded in JavaScript."""
    html = render_search_ui(["isco08_large", '<script>"x"</script>'], 500)

    assert 'maxlength="500"' in html
    assert "ISCO-08 Occupation Search" in html
    assert "<title>ISCO-08 Occupation Search</title>" in html
    assert "https://github.com/datasciencecampus/classifai" in html
    assert "powered by Qdrant" in html
    assert "https://qdrant.tech/" in html
    assert "qdrant-brandmark-primary.svg" in html
    assert "isco08_large" in html
    assert '<script>"x"</script>' not in html
    assert "&lt;script&gt;" in html
    assert '"<\\/script>"' in html


def test_root_serves_search_ui():
    """The server root should serve the HTML search UI."""
    app = get_server([DummyStore()], ["demo"])

    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert f'maxlength="{MAX_QUERY_LENGTH}"' in response.text
    assert "Search" in response.text


def test_healthz_endpoint():
    """The liveness endpoint should return ok."""
    app = get_server([DummyStore()], ["demo"])

    with TestClient(app) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_search_query_length_is_capped_by_pydantic():
    """Search queries longer than MAX_QUERY_LENGTH should fail model validation."""
    SearchRequestEntry(id="1", query="a" * MAX_QUERY_LENGTH)
    with pytest.raises(ValidationError):
        SearchRequestEntry(id="1", query="a" * (MAX_QUERY_LENGTH + 1))


def test_search_endpoint_rejects_overlong_query():
    """The FastAPI search endpoint should return 422 for an overlong query."""
    app = get_server([DummyStore()], ["demo"])

    with TestClient(app) as client:
        response = client.post(
            "/demo/search",
            json={"entries": [{"id": "1", "query": "a" * (MAX_QUERY_LENGTH + 1)}]},
        )

    assert response.status_code == 422
