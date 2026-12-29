"""Configuration objects for the Qdrant vector store backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from classifai.exceptions import ConfigurationError, DataValidationError

from .base import RESERVED_META_DATA_COLUMNS


@dataclass(frozen=True)
class QdrantPayloadMapping:
    """Maps Qdrant point payload fields to ClassifAI output columns.

    Attributes:
        label_field (str): Payload key containing the document label.
        text_field (str): Payload key containing the document text.
        metadata_fields (dict[str, str]): Mapping of ClassifAI metadata column
            name to payload field name.
    """

    label_field: str = "code"
    text_field: str = "combined"
    metadata_fields: dict[str, str] = field(
        default_factory=lambda: {
            "__id__": "__id__",
            "title": "title",
            "level": "level",
        }
    )

    def __post_init__(self) -> None:
        """Validate that configured payload field names are usable."""
        for field_name, value in (("label_field", self.label_field), ("text_field", self.text_field)):
            if not isinstance(value, str) or not value.strip():
                raise DataValidationError(
                    f"{field_name} must be a non-empty string.",
                    context={field_name: value},
                )
        if self.label_field == self.text_field:
            raise DataValidationError(
                "label_field and text_field must be different payload fields.",
                context={"label_field": self.label_field, "text_field": self.text_field},
            )
        if not isinstance(self.metadata_fields, dict):
            raise DataValidationError(
                "metadata_fields must be a dict.",
                context={"metadata_fields_type": type(self.metadata_fields).__name__},
            )
        non_string_keys = [repr(key) for key in self.metadata_fields if not isinstance(key, str) or not key.strip()]
        if non_string_keys:
            raise DataValidationError(
                "metadata_fields column names must be non-empty strings.",
                context={"invalid_keys": non_string_keys},
            )
        collisions = sorted(RESERVED_META_DATA_COLUMNS.intersection(self.metadata_fields))
        if collisions:
            raise DataValidationError(
                "metadata_fields column names must not collide with reserved VectorStore column names.",
                context={"reserved_columns": collisions},
            )
        invalid_payload_fields = [
            output_column
            for output_column, payload_field in self.metadata_fields.items()
            if not isinstance(payload_field, str) or not payload_field.strip()
        ]
        if invalid_payload_fields:
            raise DataValidationError(
                "metadata_fields payload field names must be non-empty strings.",
                context={"invalid_columns": invalid_payload_fields},
            )


@dataclass(frozen=True)
class QdrantConfig:
    """Connection and collection settings for a Qdrant-backed vector store.

    Attributes:
        url (str): Qdrant HTTP(S) endpoint URL.
        api_key (str): Qdrant API key. Excluded from ``repr`` output.
        collection_name (str): Qdrant collection containing the knowledgebase.
        vector_name (str): Named vector to search.
        payload_mapping (QdrantPayloadMapping): Payload-to-output column mapping.
        timeout (float): Request timeout in seconds.
        prefer_grpc (bool): Whether to prefer gRPC in the Qdrant client.
        max_n_results (int): Upper bound applied to the number of results requested from Qdrant.
    """

    url: str
    api_key: str = field(repr=False)
    collection_name: str = "isco08_large"
    vector_name: str = "combined_embedding"
    payload_mapping: QdrantPayloadMapping = field(default_factory=QdrantPayloadMapping)
    timeout: float = 30.0
    prefer_grpc: bool = False
    max_n_results: int = 100

    def __post_init__(self) -> None:  # noqa: C901
        """Validate connection, collection, and mapping settings."""
        if not isinstance(self.url, str) or not self.url.strip():
            raise ConfigurationError("Qdrant url must be a non-empty string.", context={"vectoriser": "qdrant"})
        if not self.url.startswith(("http://", "https://")):
            raise ConfigurationError(
                "Qdrant url must start with http:// or https://.",
                context={"vectoriser": "qdrant"},
            )
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise ConfigurationError("Qdrant api_key must be a non-empty string.", context={"vectoriser": "qdrant"})
        api_key = self.api_key.strip()
        if _contains_disallowed_key_chars(api_key):
            raise ConfigurationError(
                "Qdrant api_key must not contain whitespace or control characters.",
                context={"vectoriser": "qdrant"},
            )
        object.__setattr__(self, "api_key", api_key)
        for field_name, value in (
            ("collection_name", self.collection_name),
            ("vector_name", self.vector_name),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError(
                    f"Qdrant {field_name} must be a non-empty string.",
                    context={"vectoriser": "qdrant", field_name: value},
                )
        if not isinstance(self.payload_mapping, QdrantPayloadMapping):
            raise ConfigurationError(
                "payload_mapping must be a QdrantPayloadMapping instance.",
                context={"vectoriser": "qdrant", "payload_mapping_type": type(self.payload_mapping).__name__},
            )
        if isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float)) or self.timeout <= 0:
            raise ConfigurationError(
                "Qdrant timeout must be a positive number.",
                context={"vectoriser": "qdrant", "timeout": self.timeout},
            )
        if not isinstance(self.prefer_grpc, bool):
            raise ConfigurationError(
                "Qdrant prefer_grpc must be a boolean.",
                context={"vectoriser": "qdrant", "prefer_grpc": self.prefer_grpc},
            )
        if isinstance(self.max_n_results, bool) or not isinstance(self.max_n_results, int) or self.max_n_results < 1:
            raise ConfigurationError(
                "Qdrant max_n_results must be an integer >= 1.",
                context={"vectoriser": "qdrant", "max_n_results": self.max_n_results},
            )

    @classmethod
    def from_env(cls) -> QdrantConfig:
        """Build a configuration from environment variables.

        Required variables are ``QDRANT_URL`` and ``QDRANT_API_KEY``. Optional
        variables are ``QDRANT_COLLECTION``, ``QDRANT_VECTOR_NAME``,
        ``QDRANT_TIMEOUT``, ``QDRANT_PREFER_GRPC``, ``QDRANT_MAX_N_RESULTS``,
        ``QDRANT_LABEL_FIELD``, ``QDRANT_TEXT_FIELD``, and
        ``QDRANT_METADATA_FIELDS`` (comma-separated
        ``output_column=payload_field`` entries or bare payload fields).
        """
        missing = [name for name in ("QDRANT_URL", "QDRANT_API_KEY") if not os.environ.get(name)]
        if missing:
            raise ConfigurationError(
                "Missing required Qdrant environment variables.",
                context={"missing_variables": missing},
            )

        timeout_raw = os.environ.get("QDRANT_TIMEOUT", "30")
        try:
            timeout = float(timeout_raw)
        except (TypeError, ValueError):
            raise ConfigurationError(
                "QDRANT_TIMEOUT must be a number.",
                context={"qdrant_timeout": timeout_raw},
            ) from None

        max_n_results_raw = os.environ.get("QDRANT_MAX_N_RESULTS", "100")
        try:
            max_n_results = int(str(max_n_results_raw).strip())
        except (TypeError, ValueError):
            raise ConfigurationError(
                "QDRANT_MAX_N_RESULTS must be an integer.",
                context={"QDRANT_MAX_N_RESULTS": max_n_results_raw},
            ) from None

        prefer_grpc = _parse_bool(
            "QDRANT_PREFER_GRPC",
            os.environ.get("QDRANT_PREFER_GRPC", "false"),
        )

        payload_mapping = QdrantPayloadMapping(
            label_field=os.environ.get("QDRANT_LABEL_FIELD", "code"),
            text_field=os.environ.get("QDRANT_TEXT_FIELD", "combined"),
            metadata_fields=_parse_metadata_fields(os.environ.get("QDRANT_METADATA_FIELDS")),
        )

        return cls(
            url=os.environ["QDRANT_URL"],
            api_key=os.environ["QDRANT_API_KEY"],
            collection_name=os.environ.get("QDRANT_COLLECTION", "isco08_large"),
            vector_name=os.environ.get("QDRANT_VECTOR_NAME", "combined_embedding"),
            payload_mapping=payload_mapping,
            timeout=timeout,
            prefer_grpc=prefer_grpc,
            max_n_results=max_n_results,
        )


def _contains_disallowed_key_chars(value: str) -> bool:
    """Return True if a credential contains whitespace or control characters."""
    return any(char.isspace() or not char.isprintable() for char in value)


def _parse_bool(name: str, value: str) -> bool:
    """Parse a boolean environment variable value."""
    normalised = str(value).strip().lower()
    if normalised in {"true", "1", "yes", "on"}:
        return True
    if normalised in {"false", "0", "no", "off", ""}:
        return False
    raise ConfigurationError(
        f"{name} must be a boolean value (true/false).",
        context={name.lower(): value},
    )


def _parse_metadata_fields(raw: str | None) -> dict[str, str]:
    """Parse metadata field mapping from a comma-separated env value."""
    if raw is None:
        return QdrantPayloadMapping().metadata_fields
    parsed: dict[str, str] = {}
    for entry in raw.split(","):
        token = entry.strip()
        if not token:
            continue
        if "=" in token:
            output_name, payload_field = (part.strip() for part in token.split("=", 1))
        else:
            output_name = payload_field = token
        if not output_name or not payload_field:
            raise ConfigurationError(
                "QDRANT_METADATA_FIELDS entries must be non-empty field names.",
                context={"QDRANT_METADATA_FIELDS": raw},
            )
        parsed[output_name] = payload_field
    return parsed
