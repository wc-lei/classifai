"""Shared interfaces and constants for vector store backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

from .dataclasses import (
    VectorStoreEmbedInput,
    VectorStoreEmbedOutput,
    VectorStoreReverseSearchInput,
    VectorStoreReverseSearchOutput,
    VectorStoreSearchInput,
    VectorStoreSearchOutput,
)

RESERVED_META_DATA_COLUMNS = frozenset(
    {
        "id",
        "label",
        "text",
        "uuid",
        "embeddings",
        "query_id",
        "query_text",
        "doc_label",
        "doc_text",
        "searched_doc_label",
        "rank",
        "score",
    }
)


class VectorStoreBase(ABC):
    """Common interface implemented by local and remote vector store backends.

    Attributes:
        supports_embed (bool): Whether the backend implements the ``embed``
            method. Backends that set this to False will not have an ``/embed``
            endpoint registered by the server module.
        supports_reverse_search (bool): Whether the backend implements
            ``reverse_search``. Backends that set this to False will not have a
            ``/reverse_search`` endpoint registered by the server module.
        hooks (dict): Pre- and post-processing hooks keyed by hook name.
    """

    supports_embed: bool = True
    supports_reverse_search: bool = True

    def _get_hooks(self, hook_name: str) -> list:
        """Return hooks registered under ``hook_name`` as a list.

        Does not mutate ``self.hooks`` so concurrent calls are not affected.
        """
        hooks = self.hooks.get(hook_name, [])
        return hooks if isinstance(hooks, list) else [hooks]

    @abstractmethod
    def search(
        self,
        query: VectorStoreSearchInput,
        n_results: int = 10,
        batch_size: int | None = None,
    ) -> VectorStoreSearchOutput:
        """Search the backend for documents similar to the supplied queries.

        Args:
            query (VectorStoreSearchInput): Validated search input.
            n_results (int): Maximum number of results per query.
            batch_size (int | None): Optional query batch size override.

        Returns:
            VectorStoreSearchOutput: Validated ranked search results.
        """

    def reverse_search(
        self,
        query: VectorStoreReverseSearchInput,
        max_n_results: int = 100,
        partial_match: bool = False,
    ) -> VectorStoreReverseSearchOutput:
        """Look up documents by label when supported by the backend.

        Args:
            query (VectorStoreReverseSearchInput): Validated reverse-search input.
            max_n_results (int): Maximum number of results per query.
            partial_match (bool): Whether to use prefix label matching.

        Raises:
            NotImplementedError: If the backend does not support reverse search.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support reverse_search.")

    def embed(self, query: VectorStoreEmbedInput) -> VectorStoreEmbedOutput:
        """Embed texts directly when supported by the backend.

        Args:
            query (VectorStoreEmbedInput): Validated embed input.

        Raises:
            NotImplementedError: If the backend does not support direct embedding.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support embed.")
