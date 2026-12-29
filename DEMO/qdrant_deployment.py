"""Deployment example: serve an existing Qdrant collection with OpenRouter query embeddings.

Run from the repository root after filling the environment variables documented
in ``.env.template`` (or injecting them via your deployment platform). A local
``.env`` file in the current working directory or repository root is loaded
automatically without overriding variables already set in the process environment:

    uv run --extra qdrant --extra openrouter python DEMO/qdrant_deployment.py
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from classifai.indexers import QdrantVectorStore
from classifai.servers import run_server
from classifai.vectorisers import OpenRouterVectoriser

logger = logging.getLogger(__name__)

_MIN_QUOTED_VALUE_LENGTH = 2


def _load_dotenv(env_file: Path | None = None) -> None:  # noqa: C901
    """Load KEY=VALUE entries from a local .env file without overriding existing env vars."""
    paths = (
        [env_file]
        if env_file is not None
        else [
            Path.cwd() / ".env",
            Path(__file__).resolve().parent.parent / ".env",
        ]
    )
    seen: set[Path] = set()
    for path in paths:
        if path is None:
            continue
        resolved = path.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            lines = resolved.read_text(encoding="utf-8-sig").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].lstrip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if not key or not all(char.isalnum() or char == "_" for char in key):
                continue
            value = value.strip()
            if len(value) >= _MIN_QUOTED_VALUE_LENGTH and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            elif " #" in value:
                value = value.split(" #", 1)[0].rstrip()
            os.environ.setdefault(key, value)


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
    _load_dotenv()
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
