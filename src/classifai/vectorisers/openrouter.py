"""OpenRouter-backed client-side text embedding vectoriser."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from classifai._optional import check_deps
from classifai.exceptions import ConfigurationError, ExternalServiceError, VectorisationError

from .base import VectoriserBase

_EXPECTED_ARRAY_DIMENSIONS = 2


class OpenRouterVectoriser(VectoriserBase):
    """Generate embeddings client-side through an OpenRouter embeddings endpoint.

    Configuration is read from constructor arguments first and then from
    environment variables (``OPENROUTER_API_KEY``, ``OPENROUTER_BASE_URL``,
    ``OPENROUTER_EMBEDDING_MODEL``, ``OPENROUTER_EMBEDDING_PATH``,
    ``OPENROUTER_TIMEOUT``, ``OPENROUTER_EMBEDDING_DIMENSIONS`` and optional
    JSON values for ``OPENROUTER_EMBEDDING_EXTRA_BODY`` and
    ``OPENROUTER_EXTRA_HEADERS``).
    """

    def __init__(  # noqa: C901, PLR0913, PLR0915
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        embeddings_path: str | None = None,
        timeout: float | None = None,
        dimensions: int | None = None,
        extra_body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ):
        """Initialise the OpenRouter vectoriser.

        Args:
            model_name (str | None): Embedding model identifier. Defaults to
                ``OPENROUTER_EMBEDDING_MODEL``.
            api_key (str | None): OpenRouter API key. Defaults to
                ``OPENROUTER_API_KEY``.
            base_url (str | None): API base URL. Defaults to
                ``OPENROUTER_BASE_URL`` or ``https://openrouter.ai/api/v1``.
            embeddings_path (str | None): Path appended to the base URL.
                Defaults to ``OPENROUTER_EMBEDDING_PATH`` or ``/embeddings``.
            timeout (float | None): HTTP timeout in seconds. Defaults to
                ``OPENROUTER_TIMEOUT`` or 60.
            dimensions (int | None): Optional embedding dimensions parameter.
                Defaults to ``OPENROUTER_EMBEDDING_DIMENSIONS`` when set.
            extra_body (dict | None): Extra JSON fields merged into the request
                body. Defaults to ``OPENROUTER_EMBEDDING_EXTRA_BODY`` JSON.
            extra_headers (dict | None): Extra HTTP headers. Defaults to
                ``OPENROUTER_EXTRA_HEADERS`` JSON.

        Raises:
            OptionalDependencyError: If httpx is not installed.
            ConfigurationError: If required settings are missing or invalid.
        """
        check_deps(["httpx"], extra="openrouter")
        import httpx  # type: ignore

        model_name = model_name if model_name is not None else os.environ.get("OPENROUTER_EMBEDDING_MODEL")
        api_key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY")
        base_url = (
            base_url if base_url is not None else os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        )
        embeddings_path = (
            embeddings_path
            if embeddings_path is not None
            else os.environ.get("OPENROUTER_EMBEDDING_PATH", "/embeddings")
        )
        timeout = timeout if timeout is not None else _parse_timeout(os.environ.get("OPENROUTER_TIMEOUT", "60"))
        dimensions = (
            dimensions
            if dimensions is not None
            else _parse_optional_int(
                "OPENROUTER_EMBEDDING_DIMENSIONS", os.environ.get("OPENROUTER_EMBEDDING_DIMENSIONS")
            )
        )
        extra_body = (
            dict(extra_body)
            if isinstance(extra_body, dict)
            else extra_body
            if extra_body is not None
            else _parse_json_object(
                "OPENROUTER_EMBEDDING_EXTRA_BODY", os.environ.get("OPENROUTER_EMBEDDING_EXTRA_BODY")
            )
        )
        extra_headers = (
            dict(extra_headers)
            if isinstance(extra_headers, dict)
            else extra_headers
            if extra_headers is not None
            else _parse_json_object("OPENROUTER_EXTRA_HEADERS", os.environ.get("OPENROUTER_EXTRA_HEADERS"))
        )

        if not isinstance(model_name, str) or not model_name.strip():
            raise ConfigurationError(
                "OpenRouter embedding model name is required.",
                context={"vectoriser": "openrouter", "env_var": "OPENROUTER_EMBEDDING_MODEL"},
            )
        if not isinstance(api_key, str) or not api_key.strip():
            raise ConfigurationError(
                "OpenRouter API key is required.",
                context={"vectoriser": "openrouter", "env_var": "OPENROUTER_API_KEY"},
            )
        api_key = api_key.strip()
        if _contains_disallowed_key_chars(api_key):
            raise ConfigurationError(
                "OpenRouter API key must not contain whitespace or control characters.",
                context={"vectoriser": "openrouter", "env_var": "OPENROUTER_API_KEY"},
            )
        if not isinstance(base_url, str) or not base_url.strip().startswith(("http://", "https://")):
            raise ConfigurationError(
                "OpenRouter base_url must start with http:// or https://.",
                context={"vectoriser": "openrouter"},
            )
        if not isinstance(embeddings_path, str) or not embeddings_path.strip():
            raise ConfigurationError(
                "OpenRouter embeddings_path must be a non-empty string.",
                context={"vectoriser": "openrouter"},
            )
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ConfigurationError(
                "OpenRouter timeout must be a positive number.",
                context={"vectoriser": "openrouter", "timeout": timeout},
            )
        if dimensions is not None and (
            isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions < 1
        ):
            raise ConfigurationError(
                "OpenRouter embedding dimensions must be an integer >= 1 when set.",
                context={"vectoriser": "openrouter", "dimensions": dimensions},
            )
        if not isinstance(extra_body, dict):
            raise ConfigurationError("extra_body must be a dict.", context={"vectoriser": "openrouter"})
        if not isinstance(extra_headers, dict):
            raise ConfigurationError("extra_headers must be a dict.", context={"vectoriser": "openrouter"})

        self.model_name = model_name.strip()
        self.base_url = base_url.strip().rstrip("/")
        embeddings_path = embeddings_path.strip()
        self.embeddings_path = embeddings_path if embeddings_path.startswith("/") else f"/{embeddings_path}"
        self.endpoint_url = f"{self.base_url}{self.embeddings_path}"
        self.timeout = float(timeout)
        self.dimensions = dimensions
        self.extra_body = extra_body
        self._api_key = api_key

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        site_url = os.environ.get("OPENROUTER_HTTP_REFERER")
        app_title = os.environ.get("OPENROUTER_APP_TITLE")
        if site_url:
            headers["HTTP-Referer"] = site_url
        if app_title:
            headers["X-Title"] = app_title
        headers.update({str(key): str(value) for key, value in extra_headers.items()})

        try:
            self.client = httpx.Client(timeout=self.timeout, headers=headers)
        except Exception as e:
            raise ConfigurationError(
                "Failed to initialise OpenRouter HTTP client.",
                context={
                    "vectoriser": "openrouter",
                    "cause_type": type(e).__name__,
                    "cause_message": self._redact(str(e)),
                },
            ) from None

    def _redact(self, message: str) -> str:
        """Remove the API key and its escaped representations from an error message."""
        api_key = self._api_key
        if not api_key:
            return str(message)
        escaped = api_key.replace("\\", "\\\\").replace('"', '\\"')
        variants = {
            api_key,
            repr(api_key),
            repr(api_key)[1:-1],
            escaped,
        }
        redacted = str(message)
        for variant in sorted((variant for variant in variants if variant), key=len, reverse=True):
            redacted = redacted.replace(variant, "***")
        return redacted

    def transform(self, texts: str | list[str]) -> np.ndarray:  # noqa: C901, PLR0912
        """Transform input text(s) into embeddings using the OpenRouter endpoint.

        Args:
            texts (str | list[str]): A single string or list of strings.

        Returns:
            numpy.ndarray: A 2D array of embeddings with one row per input text.

        Raises:
            ExternalServiceError: If the HTTP request fails.
            VectorisationError: If the response cannot be parsed into embeddings.
        """
        if isinstance(texts, str):
            texts = [texts]
        if not isinstance(texts, list):
            texts = list(texts)
        if not texts:
            width = self.dimensions or 0
            return np.empty((0, width), dtype=np.float32)

        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": texts,
        }
        payload.update(self.extra_body)
        if self.dimensions is not None:
            payload["dimensions"] = self.dimensions

        try:
            response = self.client.post(self.endpoint_url, json=payload)
            response.raise_for_status()
        except Exception as e:
            status_code = getattr(locals().get("response"), "status_code", None)
            raise ExternalServiceError(
                "OpenRouter embedding request failed.",
                context={
                    "vectoriser": "openrouter",
                    "model": self.model_name,
                    "n_texts": len(texts),
                    "status_code": status_code,
                    "cause_type": type(e).__name__,
                    "cause_message": self._redact(str(e)),
                },
            ) from None

        try:
            body = response.json()
        except Exception as e:
            raise VectorisationError(
                "OpenRouter response could not be parsed as JSON.",
                context={
                    "vectoriser": "openrouter",
                    "model": self.model_name,
                    "n_texts": len(texts),
                    "cause_type": type(e).__name__,
                    "cause_message": self._redact(str(e)),
                },
            ) from None

        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            raise VectorisationError(
                "OpenRouter returned an unexpected number of embeddings.",
                context={
                    "vectoriser": "openrouter",
                    "model": self.model_name,
                    "expected": len(texts),
                    "got": len(data) if isinstance(data, list) else None,
                },
            )

        if all(isinstance(item, dict) and isinstance(item.get("index"), int) for item in data):
            data = sorted(data, key=lambda item: item["index"])

        embeddings: list[list[float]] = []
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
                raise VectorisationError(
                    "OpenRouter returned an embedding entry with an unexpected format.",
                    context={"vectoriser": "openrouter", "model": self.model_name},
                )
            embeddings.append(item["embedding"])

        try:
            result = np.asarray(embeddings, dtype=np.float32)
        except Exception as e:
            raise VectorisationError(
                "Failed to convert OpenRouter embeddings to a numeric array.",
                context={
                    "vectoriser": "openrouter",
                    "model": self.model_name,
                    "n_texts": len(texts),
                    "cause_type": type(e).__name__,
                    "cause_message": self._redact(str(e)),
                },
            ) from e

        if result.ndim != _EXPECTED_ARRAY_DIMENSIONS:
            raise VectorisationError(
                "OpenRouter returned embeddings with an unexpected shape.",
                context={
                    "vectoriser": "openrouter",
                    "model": self.model_name,
                    "n_texts": len(texts),
                    "shape": list(result.shape),
                },
            )
        if self.dimensions is not None and result.shape[1] != self.dimensions:
            raise VectorisationError(
                "OpenRouter returned embeddings with an unexpected dimension.",
                context={
                    "vectoriser": "openrouter",
                    "model": self.model_name,
                    "expected_dimension": self.dimensions,
                    "actual_dimension": result.shape[1],
                },
            )
        return result

    def close(self) -> None:
        """Close the underlying HTTP client."""
        close = getattr(self.client, "close", None)
        if callable(close):
            close()


def _contains_disallowed_key_chars(value: str) -> bool:
    """Return True if a credential contains whitespace or control characters."""
    return any(char.isspace() or not char.isprintable() for char in value)


def _parse_timeout(raw: str) -> float:
    """Parse and validate a timeout environment value."""
    try:
        timeout = float(raw)
    except (TypeError, ValueError) as e:
        raise ConfigurationError(
            "OPENROUTER_TIMEOUT must be a number.",
            context={"vectoriser": "openrouter", "OPENROUTER_TIMEOUT": raw},
        ) from e
    return timeout


def _parse_optional_int(name: str, raw: str | None) -> int | None:
    """Parse an optional integer environment value."""
    if raw is None or not str(raw).strip():
        return None
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError) as e:
        raise ConfigurationError(
            f"{name} must be an integer when set.",
            context={"vectoriser": "openrouter", name: raw},
        ) from e
    return value


def _parse_json_object(name: str, raw: str | None) -> dict[str, Any]:
    """Parse an optional JSON object environment value."""
    if raw is None or not str(raw).strip():
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as e:
        raise ConfigurationError(
            f"{name} must be valid JSON object text.",
            context={
                "vectoriser": "openrouter",
                "env_var": name,
                "error_position": getattr(e, "pos", None),
            },
        ) from None
    if not isinstance(value, dict):
        raise ConfigurationError(
            f"{name} must decode to a JSON object.",
            context={"vectoriser": "openrouter", "env_var": name, "decoded_type": type(value).__name__},
        )
    return value
