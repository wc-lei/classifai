"""ASGI application factory for the ClassifAI Qdrant deployment container."""

from __future__ import annotations

import os

from fastapi import FastAPI

from ..indexers import QdrantVectorStore
from ..vectorisers import OpenRouterVectoriser
from .main import get_server


def create_app() -> FastAPI:
    """Create the FastAPI application from environment configuration.

    Used by the production container command:

    ``uvicorn classifai.servers.qdrant_app:create_app --factory ...``

    Returns:
        FastAPI: Configured application exposing the Qdrant search API and UI.
    """
    endpoint_name = (
        (os.environ.get("QDRANT_ENDPOINT_NAME") or "").strip()
        or (os.environ.get("QDRANT_COLLECTION") or "").strip()
        or "isco08_large"
    )
    quiet_mode = os.environ.get("QUIET_MODE", "true").strip().lower() not in {"0", "false", "no", "off"}

    vectoriser = OpenRouterVectoriser()
    vector_store = QdrantVectorStore.from_env(vectoriser=vectoriser, quiet_mode=quiet_mode)
    return get_server(vector_stores=[vector_store], endpoint_names=[endpoint_name])
