"""Unit tests for the Qdrant-backed vector store."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from classifai.evaluation.main import Evaluation
from classifai.exceptions import (
    ConfigurationError,
    DataValidationError,
    ExternalServiceError,
    VectorisationError,
)
from classifai.indexers import (
    CapitalisationStandardisingHook,
    QdrantConfig,
    QdrantPayloadMapping,
    QdrantVectorStore,
    VectorStoreEmbedInput,
    VectorStoreReverseSearchInput,
    VectorStoreSearchInput,
)
from classifai.servers import get_server
from classifai.vectorisers.base import VectoriserBase

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


class DummyVectoriser(VectoriserBase):
    """Deterministic vectoriser with a configurable dimension."""

    def __init__(self, dimension: int = 4):
        self.dimension = dimension
        self.calls: list[list[str]] = []

    def transform(self, texts: str | list[str]):
        if isinstance(texts, str):
            texts = [texts]
        self.calls.append(list(texts))
        return np.array(
            [[0.1 * (index + 1) for index in range(self.dimension)] for _ in texts],
            dtype=float,
        )


def make_collection_info(size: int = 4, vectors: dict | None = None, points_count: int = 619):
    """Create a minimal CollectionInfo-like object."""
    if vectors is None:
        vectors = {"combined_embedding": SimpleNamespace(size=size, distance="Cosine")}
    return SimpleNamespace(
        points_count=points_count,
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors=vectors,
            )
        ),
    )


def make_point(
    label: str = "7523",
    text: str = "Woodworking machine operator",
    score: float = 0.9,
    point_id: str = "point-1",
    **payload_overrides,
):
    """Create a minimal ScoredPoint-like object."""
    payload = {
        "code": label,
        "combined": text,
        "__id__": label,
        "title": "Woodworking Machine Tool Setters and Operators",
        "level": "4",
    }
    payload.update(payload_overrides)
    return SimpleNamespace(id=point_id, score=score, payload=payload)


def make_config(api_key: str = "readonly-secret-key"):
    """Create a Qdrant config for tests."""
    return QdrantConfig(
        url="https://example.qdrant.io",
        api_key=api_key,
        collection_name="isco08_large",
        vector_name="combined_embedding",
        payload_mapping=QdrantPayloadMapping(),
    )


@pytest.fixture
def qdrant_mocks():
    """Patch dependency checks and the Qdrant client constructor."""
    with (
        patch("classifai.indexers.qdrant.check_deps") as check_deps,
        patch("qdrant_client.QdrantClient") as client_cls,
    ):
        client = client_cls.return_value
        client.get_collection.return_value = make_collection_info()
        yield client, check_deps, client_cls


@pytest.fixture
def qdrant_store(qdrant_mocks):
    """Build a QdrantVectorStore backed by a mocked client."""
    client, _, _ = qdrant_mocks
    store = QdrantVectorStore(
        config=make_config(),
        vectoriser=DummyVectoriser(dimension=4),
        quiet_mode=True,
    )
    return store, client


class TestQdrantVectorStoreInitialization:
    """Initialization and validation tests."""

    def test_init_calls_check_deps_and_constructs_client(self, qdrant_mocks):
        """Initialization should check deps, create the client, and inspect the collection."""
        client, check_deps, client_cls = qdrant_mocks

        QdrantVectorStore(
            config=make_config(),
            vectoriser=DummyVectoriser(dimension=4),
            quiet_mode=True,
        )

        check_deps.assert_called_once_with(["qdrant-client"], extra="qdrant")
        client_cls.assert_called_once_with(
            url="https://example.qdrant.io",
            api_key="readonly-secret-key",
            timeout=30.0,
            prefer_grpc=False,
        )
        client.get_collection.assert_called_once_with(collection_name="isco08_large")

    def test_init_missing_named_vector_raises_configuration_error(self, qdrant_mocks):
        """A missing configured named vector should fail fast."""
        client, _, _ = qdrant_mocks
        client.get_collection.return_value = make_collection_info(
            vectors={"other_embedding": SimpleNamespace(size=4, distance="Cosine")}
        )

        with pytest.raises(ConfigurationError, match="Configured named vector was not found"):
            QdrantVectorStore(config=make_config(), vectoriser=DummyVectoriser(dimension=4), quiet_mode=True)

    def test_init_collection_failure_is_configuration_error(self, qdrant_mocks):
        """Failures fetching collection info should be wrapped in ConfigurationError."""
        client, _, _ = qdrant_mocks
        client.get_collection.side_effect = RuntimeError("not found")

        with pytest.raises(ConfigurationError, match="Failed to access Qdrant collection"):
            QdrantVectorStore(config=make_config(), vectoriser=DummyVectoriser(dimension=4), quiet_mode=True)

    def test_capabilities_are_search_only(self, qdrant_store):
        """Qdrant backend should declare only search capability."""
        store, _ = qdrant_store

        assert store.supports_embed is False
        assert store.supports_reverse_search is False
        assert set(store.meta_data) == {"__id__", "title", "level"}


class TestQdrantVectorStoreSearch:
    """Search behaviour and error handling tests."""

    def test_search_maps_payload_and_calls_query_points(self, qdrant_store):
        """Search should embed client-side, query the named vector, and map payload fields."""
        store, client = qdrant_store
        client.query_points.return_value = SimpleNamespace(
            points=[
                make_point(label="7523", text="Woodworking text", score=0.91, point_id="p1"),
                make_point(label="7521", text="Other text", score=0.72, point_id="p2"),
            ]
        )
        query = VectorStoreSearchInput({"id": ["q1"], "query": ["woodworking"]})

        result = store.search(query, n_results=2)

        assert list(result.columns) == [
            "query_id",
            "query_text",
            "doc_label",
            "doc_text",
            "rank",
            "score",
            "__id__",
            "title",
            "level",
        ]
        assert result["doc_label"].tolist() == ["7523", "7521"]
        assert result["doc_text"].tolist() == ["Woodworking text", "Other text"]
        assert result["rank"].tolist() == [1, 2]
        assert result["score"].tolist() == [0.91, 0.72]
        assert result["__id__"].tolist() == ["7523", "7521"]
        assert result["level"].tolist() == ["4", "4"]

        _, kwargs = client.query_points.call_args
        assert kwargs["collection_name"] == "isco08_large"
        assert kwargs["query"] == pytest.approx([0.1, 0.2, 0.3, 0.4])
        assert kwargs["using"] == "combined_embedding"
        assert kwargs["limit"] == 2
        assert kwargs["with_payload"] == ["code", "combined", "__id__", "title", "level"]
        assert kwargs["with_vectors"] is False

        assert store.vectoriser.calls == [["woodworking"]]

    def test_search_multiple_queries_keeps_per_query_rank(self, qdrant_store):
        """Multiple queries should produce independent row sequences with rank starting at one."""
        store, client = qdrant_store
        client.query_points.side_effect = [
            SimpleNamespace(points=[make_point(label="7523", score=0.9)]),
            SimpleNamespace(points=[make_point(label="7521", score=0.8)]),
        ]
        query = VectorStoreSearchInput({"id": ["q1", "q2"], "query": ["woodworking", "cleaning"]})

        result = store.search(query, n_results=1)

        assert client.query_points.call_count == 2
        assert store.vectoriser.calls == [["woodworking", "cleaning"]]
        assert result["query_id"].tolist() == ["q1", "q2"]
        assert result["query_text"].tolist() == ["woodworking", "cleaning"]
        assert result["doc_label"].tolist() == ["7523", "7521"]
        assert result["rank"].tolist() == [1, 1]

    def test_search_empty_qdrant_results(self, qdrant_store):
        """An empty Qdrant response should return a valid empty output frame."""
        store, client = qdrant_store
        client.query_points.return_value = SimpleNamespace(points=[])
        query = VectorStoreSearchInput({"id": ["q1"], "query": ["woodworking"]})

        result = store.search(query, n_results=3)

        assert result.empty
        assert list(result.columns) == [
            "query_id",
            "query_text",
            "doc_label",
            "doc_text",
            "rank",
            "score",
            "__id__",
            "title",
            "level",
        ]

    def test_search_preprocess_hook(self, qdrant_mocks):
        """Search preprocessing hooks should run before query embedding."""
        client, _, _ = qdrant_mocks
        client.query_points.return_value = SimpleNamespace(points=[make_point()])
        store = QdrantVectorStore(
            config=make_config(),
            vectoriser=DummyVectoriser(dimension=4),
            hooks={"search_preprocess": CapitalisationStandardisingHook(method="lower", colname="query")},
            quiet_mode=True,
        )
        query = VectorStoreSearchInput({"id": ["q1"], "query": ["WOODWORKING"]})

        result = store.search(query, n_results=1)

        assert store.vectoriser.calls == [["woodworking"]]
        assert result["query_text"].tolist() == ["woodworking"]

    def test_search_dimension_mismatch_raises_vectorisation_error(self, qdrant_mocks):
        """Embedding dimension differing from the collection vector size should fail clearly."""
        store = QdrantVectorStore(
            config=make_config(),
            vectoriser=DummyVectoriser(dimension=3),
            quiet_mode=True,
        )
        query = VectorStoreSearchInput({"id": ["q1"], "query": ["woodworking"]})

        with pytest.raises(VectorisationError, match="dimension does not match"):
            store.search(query, n_results=1)

    def test_search_missing_payload_field_raises_data_validation_error(self, qdrant_store):
        """Points missing configured payload fields should raise DataValidationError."""
        store, client = qdrant_store
        point = make_point()
        del point.payload["title"]
        client.query_points.return_value = SimpleNamespace(points=[point])
        query = VectorStoreSearchInput({"id": ["q1"], "query": ["woodworking"]})

        with pytest.raises(DataValidationError, match="missing required fields"):
            store.search(query, n_results=1)

    def test_search_qdrant_error_redacts_api_key(self, qdrant_store):
        """Qdrant API failures should be wrapped without exposing the API key."""
        store, client = qdrant_store
        client.query_points.side_effect = RuntimeError("failed using readonly-secret-key")
        query = VectorStoreSearchInput({"id": ["q1"], "query": ["woodworking"]})

        with pytest.raises(ExternalServiceError) as exc_info:
            store.search(query, n_results=1)

        assert "readonly-secret-key" not in str(exc_info.value)
        assert "***" in str(exc_info.value)

    def test_search_validates_empty_query_and_n_results(self, qdrant_store):
        """Invalid search arguments should raise DataValidationError."""
        store, _ = qdrant_store
        empty = VectorStoreSearchInput({"id": [], "query": []})
        with pytest.raises(DataValidationError, match="query is empty"):
            store.search(empty)

        query = VectorStoreSearchInput({"id": ["q1"], "query": ["woodworking"]})
        with pytest.raises(DataValidationError, match="n_results"):
            store.search(query, n_results=0)

    def test_search_clamps_n_results_to_config_max(self, qdrant_mocks):
        """Requested results should be capped by QdrantConfig.max_n_results."""
        client, _, _ = qdrant_mocks
        client.query_points.return_value = SimpleNamespace(points=[])
        store = QdrantVectorStore(
            config=QdrantConfig(
                url="https://example.qdrant.io",
                api_key="readonly-secret-key",
                max_n_results=10,
            ),
            vectoriser=DummyVectoriser(dimension=4),
            quiet_mode=True,
        )
        query = VectorStoreSearchInput({"id": ["q1"], "query": ["woodworking"]})

        store.search(query, n_results=500)

        _, kwargs = client.query_points.call_args
        assert kwargs["limit"] == 10

    def test_search_clamps_n_results_to_collection_points_count(self, qdrant_mocks):
        """Requested results should be capped by the collection's points_count."""
        client, _, _ = qdrant_mocks
        client.get_collection.return_value = make_collection_info(points_count=3)
        client.query_points.return_value = SimpleNamespace(points=[])
        store = QdrantVectorStore(
            config=make_config(),
            vectoriser=DummyVectoriser(dimension=4),
            quiet_mode=True,
        )
        query = VectorStoreSearchInput({"id": ["q1"], "query": ["woodworking"]})

        store.search(query, n_results=50)

        _, kwargs = client.query_points.call_args
        assert kwargs["limit"] == 3

    def test_search_qdrant_error_redacts_escaped_api_key(self, qdrant_mocks):
        """Redaction should cover plain and escaped representations of the API key."""
        client, _, _ = qdrant_mocks
        api_key = 'sec"ret\\key'
        client.query_points.side_effect = RuntimeError(f"failure {api_key} / {api_key!r}")
        store = QdrantVectorStore(
            config=make_config(api_key=api_key),
            vectoriser=DummyVectoriser(dimension=4),
            quiet_mode=True,
        )
        query = VectorStoreSearchInput({"id": ["q1"], "query": ["woodworking"]})

        with pytest.raises(ExternalServiceError) as exc_info:
            store.search(query, n_results=1)

        assert api_key not in str(exc_info.value)
        assert repr(api_key) not in str(exc_info.value)
        assert exc_info.value.__cause__ is None


class TestQdrantVectorStoreUnsupportedOperations:
    """Unsupported operations and server endpoint tests."""

    def test_reverse_search_and_embed_are_not_supported(self, qdrant_store):
        """Qdrant backend should reject reverse search and embed."""
        store, _ = qdrant_store

        with pytest.raises(NotImplementedError):
            store.reverse_search(VectorStoreReverseSearchInput({"id": ["1"], "doc_label": ["7523"]}))
        with pytest.raises(NotImplementedError):
            store.embed(VectorStoreEmbedInput({"id": ["1"], "text": ["woodworking"]}))

    def test_server_registers_only_search_for_qdrant_store(self, qdrant_store):
        """Server should only register the search route for Qdrant-backed stores."""
        store, _ = qdrant_store

        app = get_server([store], ["isco08_large"])
        paths = {route.path for route in app.routes}

        assert "/isco08_large/search" in paths
        assert "/isco08_large/embed" not in paths
        assert "/isco08_large/reverse_search" not in paths

    def test_server_search_endpoint_returns_mapped_payload(self, qdrant_store):
        """The FastAPI search endpoint should return Qdrant-mapped labels, text, and metadata."""
        store, client = qdrant_store
        client.query_points.return_value = SimpleNamespace(
            points=[make_point(label="7523", text="Woodworking text", score=0.91)]
        )
        app = get_server([store], ["isco08_large"])

        with TestClient(app) as test_client:
            response = test_client.post(
                "/isco08_large/search",
                json={"entries": [{"id": "q1", "query": "woodworking"}]},
            )

        assert response.status_code == 200
        body = response.json()
        assert body["data"][0]["query_id"] == "q1"
        assert body["data"][0]["query_text"] == "woodworking"
        entry = body["data"][0]["entries"][0]
        assert entry["doc_label"] == "7523"
        assert entry["doc_text"] == "Woodworking text"
        assert entry["title"] == "Woodworking Machine Tool Setters and Operators"
        assert entry["level"] == "4"
        assert entry["__id__"] == "7523"
        assert entry["rank"] == 1
        assert entry["score"] == pytest.approx(0.91)

    def test_server_rejects_n_results_above_cap(self, qdrant_store):
        """The server should reject n_results above its configured maximum."""
        store, _ = qdrant_store
        app = get_server([store], ["isco08_large"])

        with TestClient(app) as test_client:
            response = test_client.post(
                "/isco08_large/search?n_results=1001",
                json={"entries": [{"id": "q1", "query": "woodworking"}]},
            )

        assert response.status_code == 422

    def test_evaluation_accepts_qdrant_store(self, qdrant_store):
        """Evaluation should accept a QdrantVectorStore as a search backend."""
        store, client = qdrant_store
        client.query_points.return_value = SimpleNamespace(points=[make_point(label="7523")])
        ground_truths = pd.DataFrame({"text": ["woodworking"], "label": ["7523"]})
        evaluator = Evaluation(ground_truths, ["accuracy"])

        results = evaluator.evaluate([store], ["qdrant"])

        assert results.loc["qdrant", "accuracy"] == 1.0
