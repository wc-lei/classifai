"""Regression tests for VectorStore indexing, search, and persistence."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from classifai.exceptions import ConfigurationError, DataValidationError
from classifai.indexers import VectorStore, VectorStoreSearchInput
from classifai.servers import get_server
from classifai.vectorisers.base import VectoriserBase


class DummyVectoriser(VectoriserBase):
    """Small deterministic vectoriser that needs no optional dependencies."""

    vocabulary = ("hello", "world", "goodbye", "moon", "src")

    def transform(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return np.array(
            [[float(token in text.lower().split()) for token in self.vocabulary] for text in texts],
            dtype=float,
        )


@pytest.fixture
def kb_csv(tmp_path):
    """Create a tiny labelled knowledgebase CSV."""
    path = tmp_path / "kb.csv"
    path.write_text("label,text,source\na,hello world,src1\nb,goodbye moon,src2\n", encoding="utf-8")
    return path


def make_store(kb_csv, tmp_path, **overrides):
    """Build a VectorStore with test defaults."""
    kwargs = {
        "data_type": "csv",
        "vectoriser": DummyVectoriser(),
        "meta_data": {"source": str},
        "output_dir": str(tmp_path / "store"),
        "quiet_mode": True,
    }
    kwargs.update(overrides)
    return VectorStore(str(kb_csv), **kwargs)


def make_query():
    """Create a single-query search input."""
    return VectorStoreSearchInput({"id": ["q1"], "query": ["hello"]})


def test_search_returns_all_docs_when_n_results_exceeds_index_size(kb_csv, tmp_path):
    """Requesting more results than stored documents should return all documents."""
    store = make_store(kb_csv, tmp_path, skip_save=True)

    result = store.search(make_query(), n_results=10)

    assert len(result) == 2
    assert sorted(result["rank"].tolist()) == [1, 2]
    assert result["query_id"].tolist() == ["q1", "q1"]


def test_search_does_not_mutate_hooks_registered_as_single_callable(kb_csv, tmp_path):
    """A single hook callable should not be replaced by a list after a search."""

    def passthrough(df):
        return df

    store = make_store(kb_csv, tmp_path, skip_save=True, hooks={"search_postprocess": passthrough})

    store.search(make_query(), n_results=1)

    assert store.hooks["search_postprocess"] is passthrough


def test_from_filespace_round_trips_metadata_types(kb_csv, tmp_path):
    """Loading a saved store should restore metadata column types as Python types."""
    store_dir = tmp_path / "store"
    make_store(kb_csv, tmp_path, output_dir=str(store_dir))

    loaded = VectorStore.from_filespace(str(store_dir), DummyVectoriser(), quiet_mode=True)

    assert loaded.meta_data == {"source": str}
    assert loaded.meta_data["source"] is str
    result = loaded.search(make_query(), n_results=1)
    assert result["source"].tolist() == ["src1"]


def test_from_filespace_rejects_missing_parquet_columns(kb_csv, tmp_path):
    """Missing required columns in vectors.parquet should raise DataValidationError."""
    store_dir = tmp_path / "store"
    make_store(kb_csv, tmp_path, output_dir=str(store_dir))
    parquet_path = store_dir / "vectors.parquet"
    pl.read_parquet(parquet_path).drop("uuid").write_parquet(parquet_path)

    with pytest.raises(DataValidationError, match="missing required columns"):
        VectorStore.from_filespace(str(store_dir), DummyVectoriser(), quiet_mode=True)


def test_meta_data_rejects_reserved_column_names(kb_csv, tmp_path):
    """Metadata keys colliding with reserved output columns should be rejected."""
    with pytest.raises(DataValidationError, match="reserved VectorStore column names"):
        make_store(kb_csv, tmp_path, skip_save=True, meta_data={"doc_label": str})


def test_overwrite_refuses_current_working_directory(kb_csv, tmp_path, monkeypatch):
    """overwrite=True must not recursively delete the current working directory."""
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    sentinel = work_dir / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    monkeypatch.chdir(work_dir)

    with pytest.raises(ConfigurationError, match="unsafe output directory"):
        make_store(kb_csv, tmp_path, output_dir=".", overwrite=True)

    assert sentinel.exists()


def test_overwrite_refuses_output_dir_containing_input_file(tmp_path):
    """overwrite=True must not delete a directory that contains the input CSV."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    csv_path = data_dir / "kb.csv"
    csv_path.write_text("label,text\na,hello world\nb,goodbye moon\n", encoding="utf-8")

    kwargs = {
        "data_type": "csv",
        "vectoriser": DummyVectoriser(),
        "output_dir": str(data_dir),
        "overwrite": True,
        "quiet_mode": True,
    }
    with pytest.raises(ConfigurationError, match="contains the input file"):
        VectorStore(str(csv_path), **kwargs)

    assert csv_path.exists()


def test_overwrite_allows_dedicated_output_subdirectory(kb_csv, tmp_path):
    """overwrite=True should still replace a dedicated output directory."""
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    (store_dir / "old.txt").write_text("old", encoding="utf-8")

    make_store(kb_csv, tmp_path, output_dir=str(store_dir), overwrite=True)

    assert (store_dir / "vectors.parquet").exists()
    assert not (store_dir / "old.txt").exists()


def test_server_registers_all_routes_for_local_store(kb_csv, tmp_path):
    """Local VectorStore keeps search, embed, and reverse_search endpoints."""
    store = make_store(kb_csv, tmp_path, skip_save=True)

    app = get_server([store], ["local"])
    paths = {route.path for route in app.routes}

    assert {"/local/search", "/local/embed", "/local/reverse_search"} <= paths
