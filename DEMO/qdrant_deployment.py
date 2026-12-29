"""Deployment example: serve an existing Qdrant collection with OpenRouter query embeddings.

Run from the repository root after filling the environment variables documented
in ``.env.template`` (or injecting them via your deployment platform). The
repository-root ``.env`` file is loaded automatically without overriding
variables already set in the process environment:

    uv run --extra qdrant --extra openrouter python DEMO/qdrant_deployment.py
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_MIN_QUOTED_VALUE_LENGTH = 2
_ALLOWED_ENV_PREFIXES = ("QDRANT_", "OPENROUTER_", "API_")
_ALLOWED_ENV_KEYS = frozenset({"SERVER_MAX_QUERY_LENGTH"})


def _is_allowed_env_key(key: str) -> bool:
    """Return whether an environment variable name is safe for this deployment script."""
    return key in _ALLOWED_ENV_KEYS or key.startswith(_ALLOWED_ENV_PREFIXES)


def _load_dotenv(env_file: Path | None = None) -> Path | None:  # noqa: C901
    """Load allowed KEY=VALUE entries from a local .env file.

    Defaults to the repository-root ``.env`` (anchored to this script), never the
    current working directory. Existing process environment variables take precedence.

    Returns:
        Path | None: The env file path that was loaded, or None when no file exists.
    """
    path = env_file if env_file is not None else Path(__file__).resolve().parent.parent / ".env"
    resolved = path.resolve()
    if not resolved.is_file():
        return None
    try:
        lines = resolved.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return None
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
        if not _is_allowed_env_key(key):
            continue
        value = value.strip()
        if len(value) >= _MIN_QUOTED_VALUE_LENGTH and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        os.environ.setdefault(key, value)
    return resolved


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
    loaded_env = _load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    if loaded_env is not None:
        logger.info("Loaded environment variables from %s", loaded_env)

    host = os.environ.get("API_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = _env_int("API_PORT", 8000)
    log_level = os.environ.get("API_LOG_LEVEL", "warning").strip() or "warning"
    endpoint_name = (
        os.environ.get("QDRANT_ENDPOINT_NAME") or os.environ.get("QDRANT_COLLECTION") or "isco08_large"
    ).strip()

    # Import after loading .env so import-time settings (e.g. SERVER_MAX_QUERY_LENGTH) see it.
    from classifai.indexers import QdrantVectorStore
    from classifai.servers import run_server
    from classifai.vectorisers import OpenRouterVectoriser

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
