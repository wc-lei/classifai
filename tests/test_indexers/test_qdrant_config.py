"""Unit tests for QdrantConfig and QdrantPayloadMapping."""

from __future__ import annotations

import pytest

from classifai.exceptions import ConfigurationError, DataValidationError
from classifai.indexers import QdrantConfig, QdrantPayloadMapping


@pytest.fixture(autouse=True)
def clear_qdrant_env(monkeypatch):
    """Ensure host environment variables do not affect tests."""
    for name in list(__import__("os").environ):
        if name.startswith("QDRANT_"):
            monkeypatch.delenv(name, raising=False)


def test_default_payload_mapping():
    """Default mapping should match the expected flat ISCO payload fields."""
    mapping = QdrantPayloadMapping()

    assert mapping.label_field == "code"
    assert mapping.text_field == "combined"
    assert mapping.metadata_fields == {"__id__": "__id__", "title": "title", "level": "level"}


def test_payload_mapping_rejects_reserved_and_invalid_fields():
    """Invalid mappings should be rejected."""
    with pytest.raises(DataValidationError):
        QdrantPayloadMapping(label_field="")
    with pytest.raises(DataValidationError):
        QdrantPayloadMapping(label_field="same", text_field="same")
    with pytest.raises(DataValidationError):
        QdrantPayloadMapping(metadata_fields={"doc_label": "label"})
    with pytest.raises(DataValidationError):
        QdrantPayloadMapping(metadata_fields={"": "field"})


def test_config_repr_hides_api_key():
    """API key should never be shown in repr output."""
    config = QdrantConfig(url="https://example.qdrant.io", api_key="super-secret-key")

    assert "super-secret-key" not in repr(config)
    assert "super-secret-key" not in str(config)


def test_config_validation_errors():
    """Invalid connection settings should raise ConfigurationError."""
    with pytest.raises(ConfigurationError):
        QdrantConfig(url="", api_key="key")
    with pytest.raises(ConfigurationError):
        QdrantConfig(url="example.qdrant.io", api_key="key")
    with pytest.raises(ConfigurationError):
        QdrantConfig(url="https://example.qdrant.io", api_key="")
    with pytest.raises(ConfigurationError):
        QdrantConfig(url="https://example.qdrant.io", api_key="bad key")
    with pytest.raises(ConfigurationError):
        QdrantConfig(url="https://example.qdrant.io", api_key="bad\nkey")
    with pytest.raises(ConfigurationError):
        QdrantConfig(url="https://example.qdrant.io", api_key="key", timeout=0)
    with pytest.raises(ConfigurationError):
        QdrantConfig(url="https://example.qdrant.io", api_key="key", prefer_grpc="yes")
    with pytest.raises(ConfigurationError):
        QdrantConfig(url="https://example.qdrant.io", api_key="key", max_n_results=0)


def test_config_strips_api_key_whitespace():
    """Leading/trailing whitespace around the API key should be stripped."""
    assert QdrantConfig(url="https://example.qdrant.io", api_key="  key  ").api_key == "key"


def test_config_from_env(monkeypatch):
    """Configuration should be loaded from environment variables."""
    monkeypatch.setenv("QDRANT_URL", "https://cluster.qdrant.io")
    monkeypatch.setenv("QDRANT_API_KEY", "readonly-key")
    monkeypatch.setenv("QDRANT_COLLECTION", "isco08_large")
    monkeypatch.setenv("QDRANT_VECTOR_NAME", "combined_embedding")
    monkeypatch.setenv("QDRANT_TIMEOUT", "12.5")
    monkeypatch.setenv("QDRANT_PREFER_GRPC", "true")
    monkeypatch.setenv("QDRANT_MAX_N_RESULTS", "50")
    monkeypatch.setenv("QDRANT_LABEL_FIELD", "code")
    monkeypatch.setenv("QDRANT_TEXT_FIELD", "combined")
    monkeypatch.setenv("QDRANT_METADATA_FIELDS", "__id__, title=title, level=level")

    config = QdrantConfig.from_env()

    assert config.url == "https://cluster.qdrant.io"
    assert config.api_key == "readonly-key"
    assert config.collection_name == "isco08_large"
    assert config.vector_name == "combined_embedding"
    assert config.timeout == 12.5
    assert config.prefer_grpc is True
    assert config.max_n_results == 50
    assert config.payload_mapping.metadata_fields == {"__id__": "__id__", "title": "title", "level": "level"}


def test_config_from_env_missing_required_variables():
    """Missing required Qdrant environment variables should raise ConfigurationError."""
    with pytest.raises(ConfigurationError, match="Missing required Qdrant environment variables"):
        QdrantConfig.from_env()


def test_config_from_env_invalid_values(monkeypatch):
    """Invalid environment values should raise ConfigurationError."""
    monkeypatch.setenv("QDRANT_URL", "https://cluster.qdrant.io")
    monkeypatch.setenv("QDRANT_API_KEY", "readonly-key")
    monkeypatch.setenv("QDRANT_TIMEOUT", "not-a-number")
    with pytest.raises(ConfigurationError, match="QDRANT_TIMEOUT"):
        QdrantConfig.from_env()

    monkeypatch.setenv("QDRANT_TIMEOUT", "30")
    monkeypatch.setenv("QDRANT_PREFER_GRPC", "maybe")
    with pytest.raises(ConfigurationError, match="QDRANT_PREFER_GRPC"):
        QdrantConfig.from_env()

    monkeypatch.setenv("QDRANT_PREFER_GRPC", "false")
    monkeypatch.setenv("QDRANT_METADATA_FIELDS", "=missing")
    with pytest.raises(ConfigurationError, match="QDRANT_METADATA_FIELDS"):
        QdrantConfig.from_env()

    monkeypatch.setenv("QDRANT_METADATA_FIELDS", "__id__")
    monkeypatch.setenv("QDRANT_MAX_N_RESULTS", "not-an-int")
    with pytest.raises(ConfigurationError, match="QDRANT_MAX_N_RESULTS"):
        QdrantConfig.from_env()
