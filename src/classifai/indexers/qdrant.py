"""Qdrant-backed vector store implementation for existing cloud collections."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from classifai._optional import check_deps
from classifai.exceptions import (
    ClassifaiError,
    ConfigurationError,
    DataValidationError,
    ExternalServiceError,
    HookError,
    VectorisationError,
)

from ..vectorisers.base import VectoriserBase
from .base import VectorStoreBase
from .dataclasses import VectorStoreSearchInput, VectorStoreSearchOutput
from .qdrant_config import QdrantConfig

_BATCH_SIZE = 128
_EXPECTED_ARRAY_DIMENSIONS = 2


class QdrantVectorStore(VectorStoreBase):
    """Vector store backed by an existing Qdrant collection with server-side vectors.

    Query text is embedded client-side using the supplied ``Vectoriser`` and
    the resulting vector is sent to Qdrant's ``query_points`` API. The
    collection payload is mapped to ClassifAI output columns using
    ``QdrantConfig.payload_mapping``. Only search is supported by this backend.
    """

    supports_embed: bool = False
    supports_reverse_search: bool = False

    def __init__(
        self,
        config: QdrantConfig,
        vectoriser: VectoriserBase,
        batch_size: int = _BATCH_SIZE,
        hooks: dict | None = None,
        quiet_mode: bool = False,
    ):
        """Initialise a Qdrant-backed vector store.

        Args:
            config (QdrantConfig): Qdrant connection, collection, and payload mapping settings.
            vectoriser (VectoriserBase): Vectoriser used to embed query text client-side.
            batch_size (int): Default query batch size.
            hooks (dict | None): Optional pre/post-processing hooks.
            quiet_mode (bool): Whether to suppress progress bars and verbose logging.

        Raises:
            OptionalDependencyError: If qdrant-client is not installed.
            ConfigurationError: If configuration, client, collection, or vector config is invalid.
            DataValidationError: If argument validation fails.
        """
        if not isinstance(config, QdrantConfig):
            raise ConfigurationError(
                "config must be a QdrantConfig instance.",
                context={"config_type": type(config).__name__},
            )
        if not isinstance(vectoriser, VectoriserBase):
            raise ConfigurationError(
                "Vectoriser must be an instance of VectoriserBase with a .transform() method.",
                context={"vectoriser_type": type(vectoriser).__name__},
            )
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise DataValidationError("batch_size must be an integer >= 1.", context={"batch_size": batch_size})
        if hooks is not None and not isinstance(hooks, dict):
            raise DataValidationError("hooks must be a dict or None.", context={"hooks_type": type(hooks).__name__})

        self.quiet_mode = quiet_mode
        if self.quiet_mode:
            self.classifai_tqdm = lambda iterable, *args, **kwargs: iterable
            logging.basicConfig(level=logging.WARNING, format="%(levelname)s - %(message)s", force=True)
        else:
            from tqdm.autonotebook import tqdm

            self.classifai_tqdm = tqdm
            logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s", force=True)

        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)

        self.config = config
        self.vectoriser = vectoriser
        self.vectoriser_class = vectoriser.__class__.__name__
        self.batch_size = batch_size
        self.hooks = {} if hooks is None else hooks
        self.meta_data = dict.fromkeys(config.payload_mapping.metadata_fields, object)
        mapping = config.payload_mapping
        self._required_payload_fields = list(
            dict.fromkeys([mapping.label_field, mapping.text_field, *mapping.metadata_fields.values()])
        )
        self.points_count: int | None = None

        check_deps(["qdrant-client"], extra="qdrant")
        from qdrant_client import QdrantClient  # type: ignore

        try:
            self.client = QdrantClient(
                url=config.url,
                api_key=config.api_key,
                timeout=config.timeout,
                prefer_grpc=config.prefer_grpc,
            )
        except Exception as e:
            raise ConfigurationError(
                "Failed to initialise Qdrant client.",
                context={
                    "collection_name": config.collection_name,
                    "cause_type": type(e).__name__,
                    "cause_message": self._redact(str(e)),
                },
            ) from None

        self.vector_size = self._validate_collection_and_vector()

    def _redact(self, message: str) -> str:
        """Remove the API key and its escaped representations from an error message."""
        api_key = self.config.api_key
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

    def _validate_collection_and_vector(self) -> int:
        """Verify the configured collection and named vector exist and return vector size."""
        try:
            collection_info = self.client.get_collection(collection_name=self.config.collection_name)
        except Exception as e:
            raise ConfigurationError(
                "Failed to access Qdrant collection.",
                context={
                    "collection_name": self.config.collection_name,
                    "cause_type": type(e).__name__,
                    "cause_message": self._redact(str(e)),
                },
            ) from None

        raw_points_count = self._get_value(collection_info, "points_count")
        if isinstance(raw_points_count, int) and not isinstance(raw_points_count, bool) and raw_points_count >= 0:
            self.points_count = raw_points_count

        params = self._extract_vector_params(collection_info)
        if params is None:
            raise ConfigurationError(
                "Qdrant collection does not expose vector parameters.",
                context={"collection_name": self.config.collection_name},
            )
        size = self._get_value(params, "size")
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ConfigurationError(
                "Qdrant named vector has an invalid or missing size.",
                context={"collection_name": self.config.collection_name, "vector_name": self.config.vector_name},
            )
        self.distance = self._get_value(params, "distance")
        return size

    def _extract_vector_params(self, collection_info: Any) -> Any:
        """Extract vector parameters for the configured named vector."""
        config = self._get_value(collection_info, "config")
        params = self._get_value(config, "params")
        vectors = self._get_value(params, "vectors")

        if isinstance(vectors, dict):
            if self.config.vector_name not in vectors:
                raise ConfigurationError(
                    "Configured named vector was not found in the Qdrant collection.",
                    context={
                        "collection_name": self.config.collection_name,
                        "vector_name": self.config.vector_name,
                        "available_vectors": sorted(str(name) for name in vectors),
                    },
                )
            return vectors[self.config.vector_name]
        if vectors is not None and self.config.vector_name is None:
            return vectors
        if vectors is not None:
            raise ConfigurationError(
                "Qdrant collection uses a single unnamed vector; named vector requested.",
                context={
                    "collection_name": self.config.collection_name,
                    "vector_name": self.config.vector_name,
                },
            )
        return None

    @staticmethod
    def _get_value(obj: Any, key: str) -> Any:
        """Read an attribute or dictionary key from Qdrant response objects."""
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    def _embed_query_batch(self, texts: list[str], batch_start: int) -> np.ndarray:
        """Embed a batch of query texts and validate the resulting matrix shape."""
        try:
            raw_vectors = self.vectoriser.transform(texts)
        except ClassifaiError:
            raise
        except Exception as e:
            raise VectorisationError(
                "Failed to embed query batch.",
                context={
                    "vectoriser": self.vectoriser_class,
                    "batch_start": batch_start,
                    "batch_size": len(texts),
                    "cause_type": type(e).__name__,
                    "cause_message": str(e),
                },
            ) from e

        try:
            query_vectors = np.asarray(raw_vectors, dtype=float)
        except Exception as e:
            raise VectorisationError(
                "Vectoriser returned a non-numeric embedding result.",
                context={
                    "vectoriser": self.vectoriser_class,
                    "batch_start": batch_start,
                    "batch_size": len(texts),
                    "cause_type": type(e).__name__,
                    "cause_message": str(e),
                },
            ) from e

        if query_vectors.ndim != _EXPECTED_ARRAY_DIMENSIONS or query_vectors.shape[0] != len(texts):
            raise VectorisationError(
                "Vectoriser returned an unexpected embedding shape.",
                context={
                    "vectoriser": self.vectoriser_class,
                    "batch_start": batch_start,
                    "expected_rows": len(texts),
                    "shape": list(query_vectors.shape),
                },
            )
        if query_vectors.shape[1] != self.vector_size:
            raise VectorisationError(
                "Query embedding dimension does not match the Qdrant collection vector size.",
                context={
                    "vectoriser": self.vectoriser_class,
                    "expected_dimension": self.vector_size,
                    "actual_dimension": query_vectors.shape[1],
                },
            )
        return query_vectors

    def _query_qdrant(self, vector: np.ndarray, n_results: int, query_id: str) -> list[Any]:
        """Run one bounded Qdrant similarity query and return scored points."""
        effective_limit = min(n_results, self.config.max_n_results)
        if self.points_count is not None:
            effective_limit = min(effective_limit, self.points_count)
        if effective_limit < 1:
            return []

        try:
            response = self.client.query_points(
                collection_name=self.config.collection_name,
                query=vector.tolist(),
                using=self.config.vector_name,
                limit=effective_limit,
                with_payload=self._required_payload_fields,
                with_vectors=False,
            )
        except Exception as e:
            raise ExternalServiceError(
                "Qdrant query failed.",
                context={
                    "collection_name": self.config.collection_name,
                    "vector_name": self.config.vector_name,
                    "query_id": query_id,
                    "n_results": n_results,
                    "limit": effective_limit,
                    "cause_type": type(e).__name__,
                    "cause_message": self._redact(str(e)),
                },
            ) from None

        if hasattr(response, "points"):
            points = response.points
        elif isinstance(response, dict):
            points = response.get("points")
        else:
            points = response
        if not points:
            return []
        if not isinstance(points, list):
            points = list(points)
        return points

    def _point_to_row(self, point: Any, query_id: str, query_text: str, rank: int) -> dict[str, Any]:
        """Convert a Qdrant scored point into a ClassifAI search output row."""
        payload = self._get_value(point, "payload")
        point_id = self._get_value(point, "id")
        if not isinstance(payload, dict):
            raise DataValidationError(
                "Qdrant point payload must be a dictionary.",
                context={"query_id": query_id, "point_id": point_id},
            )

        mapping = self.config.payload_mapping
        required_fields = [mapping.label_field, mapping.text_field, *mapping.metadata_fields.values()]
        missing_fields = sorted({field for field in required_fields if field not in payload})
        if missing_fields:
            raise DataValidationError(
                "Qdrant point payload is missing required fields.",
                context={
                    "query_id": query_id,
                    "point_id": point_id,
                    "collection_name": self.config.collection_name,
                    "missing_fields": missing_fields,
                },
            )

        label = payload[mapping.label_field]
        text = payload[mapping.text_field]
        if label is None or text is None:
            raise DataValidationError(
                "Qdrant point payload contains null label or text fields.",
                context={"query_id": query_id, "point_id": point_id},
            )

        score = self._get_value(point, "score")
        if score is None:
            raise DataValidationError(
                "Qdrant point is missing a similarity score.",
                context={"query_id": query_id, "point_id": point_id},
            )

        row: dict[str, Any] = {
            "query_id": query_id,
            "query_text": query_text,
            "doc_label": label,
            "doc_text": text,
            "rank": rank,
            "score": float(score),
        }
        for output_column, payload_field in mapping.metadata_fields.items():
            row[output_column] = payload[payload_field]
        return row

    def search(  # noqa: C901, PLR0912
        self, query: VectorStoreSearchInput, n_results: int = 10, batch_size: int | None = None
    ) -> VectorStoreSearchOutput:
        """Search the Qdrant collection for documents similar to the supplied queries.

        Args:
            query (VectorStoreSearchInput): Input queries with unique ids.
            n_results (int): Number of nearest results to request per query. The
                effective limit is capped by ``QdrantConfig.max_n_results`` and
                the collection point count.
            batch_size (int | None): Optional query embedding batch size override.

        Returns:
            VectorStoreSearchOutput: Validated ranked search results.

        Raises:
            DataValidationError: If arguments are invalid.
            HookError: If a preprocessing or postprocessing hook fails.
            VectorisationError: If query embedding fails or has the wrong dimension.
            ExternalServiceError: If Qdrant cannot be queried.
        """
        if not isinstance(query, VectorStoreSearchInput):
            raise DataValidationError(
                "query must be a VectorStoreSearchInput object.",
                context={"got_type": type(query).__name__},
            )
        if isinstance(n_results, bool) or not isinstance(n_results, int) or n_results < 1:
            raise DataValidationError("n_results must be an integer >= 1.", context={"n_results": n_results})
        query_batch_size = batch_size if batch_size is not None else self.batch_size
        if isinstance(query_batch_size, bool) or not isinstance(query_batch_size, int) or query_batch_size < 1:
            raise DataValidationError("batch_size must be an integer >= 1.", context={"batch_size": query_batch_size})
        if len(query) == 0:
            raise DataValidationError("query is empty.", context={"n_queries": 0})

        if "search_preprocess" in self.hooks:
            try:
                for hook in self._get_hooks("search_preprocess"):
                    query = hook(query)
                query = VectorStoreSearchInput.validate(query)
            except Exception as e:
                raise HookError(
                    "search_preprocess hook raised an exception.",
                    context={"hook": "search_preprocess", "cause_type": type(e).__name__, "cause_message": str(e)},
                ) from e

        query_ids = query.id.to_list()
        query_texts = query.query.to_list()
        rows: list[dict[str, Any]] = []
        metadata_columns = list(self.meta_data.keys())
        columns = ["query_id", "query_text", "doc_label", "doc_text", "rank", "score", *metadata_columns]

        for batch_start in self.classifai_tqdm(range(0, len(query), query_batch_size), desc="Processing query batches"):
            batch_texts = query_texts[batch_start : batch_start + query_batch_size]
            batch_ids = query_ids[batch_start : batch_start + query_batch_size]
            query_vectors = self._embed_query_batch(batch_texts, batch_start)
            for query_id, query_text, query_vector in zip(batch_ids, batch_texts, query_vectors, strict=True):
                points = self._query_qdrant(query_vector, n_results, query_id)
                for rank, point in enumerate(points, start=1):
                    rows.append(self._point_to_row(point, query_id, query_text, rank))

        if rows:
            data = {column: [row[column] for row in rows] for column in columns}
        else:
            data = {column: [] for column in columns}
        result_df = VectorStoreSearchOutput.from_data(data)

        if "search_postprocess" in self.hooks:
            try:
                for hook in self._get_hooks("search_postprocess"):
                    result_df = hook(result_df)
                result_df = VectorStoreSearchOutput.validate(result_df)
            except Exception as e:
                raise HookError(
                    "search_postprocessing hook raised an exception.",
                    context={"hook": "search_postprocess", "cause_type": type(e).__name__, "cause_message": str(e)},
                ) from e

        return result_df

    @classmethod
    def from_env(
        cls,
        vectoriser: VectoriserBase,
        batch_size: int = _BATCH_SIZE,
        hooks: dict | None = None,
        quiet_mode: bool = False,
    ) -> QdrantVectorStore:
        """Create a QdrantVectorStore using configuration from environment variables."""
        return cls(
            config=QdrantConfig.from_env(),
            vectoriser=vectoriser,
            batch_size=batch_size,
            hooks=hooks,
            quiet_mode=quiet_mode,
        )
