"""Tests for the Qdrant deployment ASGI app factory."""

from __future__ import annotations

from unittest.mock import patch

from classifai.servers.qdrant_app import create_app


def test_create_app_builds_qdrant_store_from_env(monkeypatch):
    """create_app should read endpoint/quiet settings from env and register the store."""
    monkeypatch.setenv("QDRANT_ENDPOINT_NAME", "isco08_large")
    monkeypatch.setenv("QUIET_MODE", "true")

    with (
        patch("classifai.servers.qdrant_app.OpenRouterVectoriser") as mock_vectoriser_cls,
        patch("classifai.servers.qdrant_app.QdrantVectorStore") as mock_store_cls,
        patch("classifai.servers.qdrant_app.get_server") as mock_get_server,
    ):
        mock_store = mock_store_cls.from_env.return_value

        result = create_app()

        mock_vectoriser_cls.assert_called_once_with()
        mock_store_cls.from_env.assert_called_once_with(
            vectoriser=mock_vectoriser_cls.return_value,
            quiet_mode=True,
        )
        mock_get_server.assert_called_once_with(
            vector_stores=[mock_store],
            endpoint_names=["isco08_large"],
        )
        assert result is mock_get_server.return_value


def test_create_app_respects_quiet_mode_false(monkeypatch):
    """QUIET_MODE=false should disable quiet mode."""
    monkeypatch.setenv("QDRANT_COLLECTION", "custom_collection")
    monkeypatch.delenv("QDRANT_ENDPOINT_NAME", raising=False)
    monkeypatch.setenv("QUIET_MODE", "false")

    with (
        patch("classifai.servers.qdrant_app.OpenRouterVectoriser"),
        patch("classifai.servers.qdrant_app.QdrantVectorStore") as mock_store_cls,
        patch("classifai.servers.qdrant_app.get_server") as mock_get_server,
    ):
        create_app()

        mock_store_cls.from_env.assert_called_once()
        assert mock_store_cls.from_env.call_args.kwargs["quiet_mode"] is False
        mock_get_server.assert_called_once_with(
            vector_stores=[mock_store_cls.from_env.return_value],
            endpoint_names=["custom_collection"],
        )
