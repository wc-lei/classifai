"""Unit tests for OpenRouterVectoriser."""

from __future__ import annotations

from unittest.mock import Mock, patch

import numpy as np
import pytest

from classifai.exceptions import ConfigurationError, ExternalServiceError, VectorisationError
from classifai.vectorisers import OpenRouterVectoriser


@pytest.fixture(autouse=True)
def clear_openrouter_env(monkeypatch):
    """Ensure host environment variables do not affect tests."""
    for name in list(__import__("os").environ):
        if name.startswith("OPENROUTER_"):
            monkeypatch.delenv(name, raising=False)


def make_response(payload):
    """Create a mock httpx response."""
    response = Mock()
    response.status_code = 200
    response.raise_for_status.return_value = None
    response.json.return_value = payload
    return response


def make_vectoriser():
    """Build a vectoriser with a mocked HTTP client."""
    with (
        patch("classifai.vectorisers.openrouter.check_deps"),
        patch("httpx.Client") as mock_client_cls,
    ):
        vectoriser = OpenRouterVectoriser(
            model_name="google/gemini-embedding-test",
            api_key="fake-openrouter-key",  # pragma: allowlist secret
            base_url="https://openrouter.example/api/v1",
            extra_body={},
            extra_headers={},
        )
    return vectoriser, mock_client_cls


class TestOpenRouterVectoriserInitialization:
    """Initialization and validation tests."""

    @patch("classifai.vectorisers.openrouter.check_deps")
    def test_init_missing_dependencies_raises_error(self, mock_check_deps):
        """Missing httpx should surface the error from check_deps."""
        mock_check_deps.side_effect = ImportError("httpx not installed")

        with pytest.raises(ImportError):
            OpenRouterVectoriser(model_name="model", api_key="key")

        mock_check_deps.assert_called_once_with(["httpx"], extra="openrouter")

    @patch("classifai.vectorisers.openrouter.check_deps")
    def test_init_missing_required_config_raises_configuration_error(self, mock_check_deps):
        """Missing model or API key should raise ConfigurationError."""
        with pytest.raises(ConfigurationError, match="model name is required"):
            OpenRouterVectoriser(model_name=None, api_key="key")
        with pytest.raises(ConfigurationError, match="API key is required"):
            OpenRouterVectoriser(model_name="model", api_key=None)
        with pytest.raises(ConfigurationError, match="must not contain whitespace"):
            OpenRouterVectoriser(model_name="model", api_key="bad key")
        with pytest.raises(ConfigurationError, match="must not contain whitespace"):
            OpenRouterVectoriser(model_name="model", api_key="bad\nkey")

    @patch("classifai.vectorisers.openrouter.check_deps")
    @patch("httpx.Client")
    def test_init_strips_api_key_whitespace(self, mock_client_cls, mock_check_deps):
        """Leading/trailing API key whitespace should be stripped before use."""
        OpenRouterVectoriser(model_name="model", api_key="  key  ")

        _, call_kwargs = mock_client_cls.call_args
        assert call_kwargs["headers"]["Authorization"] == "Bearer key"

    @patch("classifai.vectorisers.openrouter.check_deps")
    @patch("httpx.Client")
    def test_invalid_json_env_does_not_include_raw_value_in_context(
        self, mock_client_cls, mock_check_deps, monkeypatch
    ):
        """JSON parse errors should not leak the raw env value or chain the parser exception."""
        monkeypatch.setenv("OPENROUTER_EMBEDDING_EXTRA_BODY", '{"token": "secret-value"')

        with pytest.raises(ConfigurationError) as exc_info:
            OpenRouterVectoriser(model_name="model", api_key="key")

        error = exc_info.value
        assert "secret-value" not in str(error)
        assert "secret-value" not in repr(error.context)
        assert error.__cause__ is None

    def test_init_reads_environment_values(self, monkeypatch):
        """Constructor should read OpenRouter settings from environment variables."""
        monkeypatch.setenv("OPENROUTER_EMBEDDING_MODEL", "env/model")
        monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
        monkeypatch.setenv("OPENROUTER_BASE_URL", "https://env.example/api/v1")
        monkeypatch.setenv("OPENROUTER_EMBEDDING_PATH", "/embeddings")
        monkeypatch.setenv("OPENROUTER_TIMEOUT", "12.5")
        monkeypatch.setenv("OPENROUTER_EMBEDDING_DIMENSIONS", "3072")
        monkeypatch.setenv("OPENROUTER_EMBEDDING_EXTRA_BODY", '{"task_type": "RETRIEVAL_QUERY"}')

        with (
            patch("classifai.vectorisers.openrouter.check_deps"),
            patch("httpx.Client") as mock_client_cls,
        ):
            vectoriser = OpenRouterVectoriser()

        assert vectoriser.model_name == "env/model"
        assert vectoriser.endpoint_url == "https://env.example/api/v1/embeddings"
        assert vectoriser.timeout == 12.5
        assert vectoriser.dimensions == 3072
        assert vectoriser.extra_body == {"task_type": "RETRIEVAL_QUERY"}
        _, call_kwargs = mock_client_cls.call_args
        assert call_kwargs["headers"]["Authorization"] == "Bearer env-key"

    @patch("classifai.vectorisers.openrouter.check_deps")
    @patch("httpx.Client")
    def test_init_invalid_configuration_raises(self, mock_client_cls, mock_check_deps):
        """Invalid timeout, dimensions, base URL, and JSON values should be rejected."""
        with pytest.raises(ConfigurationError):
            OpenRouterVectoriser(model_name="m", api_key="k", base_url="ftp://example")
        with pytest.raises(ConfigurationError):
            OpenRouterVectoriser(model_name="m", api_key="k", timeout="not-a-number")
        with pytest.raises(ConfigurationError):
            OpenRouterVectoriser(model_name="m", api_key="k", dimensions=0)
        with pytest.raises(ConfigurationError):
            OpenRouterVectoriser(model_name="m", api_key="k", extra_body="not-a-dict")


class TestOpenRouterVectoriserTransform:
    """Transform behaviour tests."""

    def test_transform_single_string(self):
        """A single string should be sent as a one-item input list."""
        vectoriser, mock_client_cls = make_vectoriser()
        mock_client = mock_client_cls.return_value
        mock_client.post.return_value = make_response({"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]})

        result = vectoriser.transform("hello world")

        assert isinstance(result, np.ndarray)
        assert result.shape == (1, 3)
        assert result.dtype == np.float32
        _, call_kwargs = mock_client.post.call_args
        assert call_kwargs["json"]["model"] == "google/gemini-embedding-test"
        assert call_kwargs["json"]["input"] == ["hello world"]

    def test_transform_sorts_results_by_index(self):
        """Response entries should be ordered by their index field."""
        vectoriser, mock_client_cls = make_vectoriser()
        mock_client = mock_client_cls.return_value
        mock_client.post.return_value = make_response(
            {
                "data": [
                    {"index": 1, "embedding": [0.4, 0.5]},
                    {"index": 0, "embedding": [0.1, 0.2]},
                ]
            }
        )

        result = vectoriser.transform(["first", "second"])

        np.testing.assert_allclose(result, np.array([[0.1, 0.2], [0.4, 0.5]], dtype=np.float32))

    def test_transform_includes_dimensions_and_extra_body(self):
        """Configured dimensions and extra body fields should be sent in the request."""
        with (
            patch("classifai.vectorisers.openrouter.check_deps"),
            patch("httpx.Client") as mock_client_cls,
        ):
            vectoriser = OpenRouterVectoriser(
                model_name="model",
                api_key="key",
                extra_body={"task_type": "RETRIEVAL_QUERY"},
                extra_headers={},
                dimensions=3,
            )
        mock_client = mock_client_cls.return_value
        mock_client.post.return_value = make_response({"data": [{"embedding": [0.1, 0.2, 0.3]}]})

        vectoriser.transform(["hello"])

        _, call_kwargs = mock_client.post.call_args
        assert call_kwargs["json"]["dimensions"] == 3
        assert call_kwargs["json"]["task_type"] == "RETRIEVAL_QUERY"

    def test_transform_empty_input(self):
        """An empty input should return an empty 2D array without an API request."""
        vectoriser, mock_client_cls = make_vectoriser()

        result = vectoriser.transform([])

        assert result.shape == (0, 0)
        mock_client_cls.return_value.post.assert_not_called()

    def test_transform_http_failure_raises_external_service_error(self):
        """HTTP failures should be wrapped in ExternalServiceError without leaking the key."""
        vectoriser, mock_client_cls = make_vectoriser()
        mock_client = mock_client_cls.return_value
        mock_client.post.side_effect = RuntimeError("network failed with fake-openrouter-key")

        with pytest.raises(ExternalServiceError) as exc_info:
            vectoriser.transform(["hello"])

        assert "fake-openrouter-key" not in str(exc_info.value)
        assert "***" in str(exc_info.value)

    def test_transform_invalid_json_raises_vectorisation_error(self):
        """Non-JSON response bodies should raise VectorisationError."""
        vectoriser, mock_client_cls = make_vectoriser()
        response = make_response({})
        response.json.side_effect = ValueError("invalid JSON")
        mock_client_cls.return_value.post.return_value = response

        with pytest.raises(VectorisationError, match="could not be parsed as JSON"):
            vectoriser.transform(["hello"])

    def test_transform_wrong_number_of_embeddings(self):
        """Mismatched response length should raise VectorisationError."""
        vectoriser, mock_client_cls = make_vectoriser()
        mock_client_cls.return_value.post.return_value = make_response(
            {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}
        )

        with pytest.raises(VectorisationError, match="unexpected number of embeddings"):
            vectoriser.transform(["one", "two"])

    def test_transform_malformed_embedding_entry(self):
        """Missing embedding arrays should raise VectorisationError."""
        vectoriser, mock_client_cls = make_vectoriser()
        mock_client_cls.return_value.post.return_value = make_response({"data": [{"index": 0}]})

        with pytest.raises(VectorisationError, match="unexpected format"):
            vectoriser.transform(["hello"])

    def test_transform_dimension_mismatch(self):
        """Configured expected dimension should be enforced."""
        with (
            patch("classifai.vectorisers.openrouter.check_deps"),
            patch("httpx.Client") as mock_client_cls,
        ):
            vectoriser = OpenRouterVectoriser(model_name="model", api_key="key", dimensions=4)
        mock_client_cls.return_value.post.return_value = make_response(
            {"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]}
        )

        with pytest.raises(VectorisationError, match="unexpected dimension"):
            vectoriser.transform(["hello"])
