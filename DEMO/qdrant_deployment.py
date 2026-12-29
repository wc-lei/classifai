"""Deployment example: serve an existing Qdrant collection with OpenRouter query embeddings.

Run from the repository root after filling the environment variables documented
in ``.env.template`` (or injecting them via your deployment platform):

    uv run --extra qdrant --extra openrouter python DEMO/qdrant_deployment.py
"""

from __future__ import annotations

import logging
import os

from classifai.indexers import QdrantVectorStore
from classifai.servers import run_server
from classifai.vectorisers import OpenRouterVectoriser

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    """Read an integer environment variable with a fallback default."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as e:
        raise SystemExit(f"{name} must be an integer.") from e


def main() -> None:
    """Build the Qdrant-backed store and start the ClassifAI FastAPI server."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    host = os.environ.get("API_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = _env_int("API_PORT", 8000)
    log_level = os.environ.get("API_LOG_LEVEL", "warning").strip() or "warning"
    endpoint_name = (
        os.environ.get("QDRANT_ENDPOINT_NAME") or os.environ.get("QDRANT_COLLECTION") or "isco08_large"
    ).strip()

    vectoriser = OpenRouterVectoriser()
    vector_store = QdrantVectorStore.from_env(vectoriser=vectoriser)

    logger.info("ClassifAI Qdrant deployment")
    logger.info("UI:   http://%s:%s/", host, port)
    logger.info("Docs: http://%s:%s/docs", host, port)
    logger.info("API:  POST /%s/search", endpoint_name)

    run_server(
        vector_stores=[vector_store],
        endpoint_names=[endpoint_name],
        port=port,
        host_ip=host,
        log_level=log_level,
    )


if __name__ == "__main__":
    main()
