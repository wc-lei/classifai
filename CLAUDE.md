# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ClassifAI is the UK Office for National Statistics (ONS) Data Science Campus Python package for semantic-search / RAG-assisted classification over a labelled knowledgebase. It is distributed as a `src/`-layout package (`src/classifai`) with four public modules: `vectorisers`, `indexers`, `servers`, and `evaluation`.

The package version is duplicated in `pyproject.toml` and `src/classifai/__init__.py`; the release workflow checks both against a matching `CHANGELOG.md` section, so update all three together.

## Development Commands

`uv` is the project-standard package manager and test runner (Python >=3.11; CI runs 3.12).

```bash
uv lock && uv sync                         # set up dev environment
uv sync --extra all                        # include all optional embedding backends
make setup-git-hooks                       # pre-commit hooks (Docker version)
make setup-git-hooks-no-docker             # pre-commit hooks without Docker
```

Optional dependency groups are `huggingface`, `fastembed`, `ollama`, `gcp`, `qdrant`, `openrouter`, and `all`. Qdrant/OpenRouter settings are loaded from environment variables (see `.env.template`: `QDRANT_*` and `OPENROUTER_*`).

```bash
make check-python                          # ruff check --fix, ruff format, bandit (src)
make check-python-nofix                    # CI-style lint + bandit without edits
make check-python-security                 # bandit only
make clean                                 # remove caches
make build-package                         # uv build wheel/sdist
```

Tests:

```bash
make run-tests-all                         # uv run --extra all pytest
make run-tests-vectorisers                 # uv run --extra all pytest tests/test_vectorisers
uv run --extra all pytest tests/test_vectorisers/test_vectoriser_gcp.py::TestGcpVectoriserTransform::test_transform_api_request_failure_raises_external_service_error
uv run --extra all pytest tests/test_indexers tests/test_evaluation
```

CI (`.github/workflows/ci.yml`) runs `make check-python-nofix` and `make run-tests-all`; PR titles must use conventional-commit prefixes (`feat:`, `fix:`, `docs:`, `test:`, `ci:`, `refactor:`, `perf:`, `chore:`, `revert:`). Docs are generated with Quarto/quartodoc (`uv run quartodoc build` then `quarto render`/publish); `classifai` module docstrings are part of the published docs.

## Architecture

Core data flow:

1. A `Vectoriser` converts `str | list[str]` into a 2D numpy embedding array.
2. `VectorStore` reads a CSV knowledgebase (required `label` and `text` columns plus optional `meta_data` columns), embeds `text` in batches, and stores a Polars DataFrame with `label`, `text`, `uuid`, `embeddings`, and metadata columns.
3. The store persists `vectors.parquet` and `metadata.json` through `fsspec` (local and `gs://` paths), and can be reloaded with `VectorStore.from_filespace(...)`.
4. Alternatively, `QdrantVectorStore` connects to an existing Qdrant Cloud collection: query text is embedded client-side via a `VectoriserBase` (e.g. `OpenRouterVectoriser`), then sent to Qdrant `query_points` for the configured named vector. Qdrant payload fields are mapped to ClassifAI columns through `QdrantPayloadMapping`.
5. `search`, `reverse_search`, and `embed` accept/return Pandera-validated pandas DataFrame subclasses from `indexers/dataclasses.py`, with pre/post hooks applied around each operation. Both backends inherit `VectorStoreBase` (`indexers/base.py`).
6. `servers` exposes stores over FastAPI (capability-gated endpoints); `evaluation` measures top-1 retrieval accuracy and macro metrics against ground truth.

### `vectorisers/`

- `VectoriserBase.transform(texts: str | list[str]) -> np.ndarray` is the contract. All vectorisers accept a single string or list and return rows matching input count.
- `GcpVectoriser`, `HuggingFaceVectoriser`, `FastEmbedVectoriser`, `OllamaVectoriser`, and `OpenRouterVectoriser` lazy-import optional SDKs after calling `classifai._optional.check_deps(...)`; import errors are surfaced as `OptionalDependencyError` with the install extra in the message. `OpenRouterVectoriser` reads `OPENROUTER_*` env vars and posts an OpenAI-compatible `{"model": ..., "input": [...]}` request to `OPENROUTER_BASE_URL + OPENROUTER_EMBEDDING_PATH`; it supports optional dimensions, extra body JSON, and extra headers via env.
- Failures are wrapped in package exceptions (`ConfigurationError`, `ExternalServiceError`, `VectorisationError`). `HuggingFaceVectoriser` defaults `trust_remote_code=False` for both tokenizer and model and mean-pools token embeddings.
- New backends belong in a module under `vectorisers/`, re-exported from `vectorisers/__init__.py` and `__all__`.

### `indexers/`

- `indexers/main.py` defines `VectorStore`. `__init__` validates arguments, prepares the output directory, builds/embeds the index, then saves it. `from_filespace` bypasses `__init__` via `object.__new__`, so it must set every instance attribute itself and verifies the stored `vectoriser_class` matches the supplied vectoriser's class name.
- `meta_data` maps column names to Python types (e.g. `{"source": str}`). Keys are stored in `metadata.json` by type name and restored on load; reserved input/output column names (such as `label`, `text`, `doc_label`, `score`) are rejected to avoid collisions. Keep `RESERVED_META_DATA_COLUMNS` in `indexers/base.py` in sync if new output columns are added.
- `overwrite=True` recursively removes an existing output directory; `_ensure_safe_overwrite` blocks deleting the cwd, home, root/ancestors, or a directory containing the input file. Preserve that guard when editing directory handling.
- `search` uses dot product over stored embeddings (cosine-equivalent when embeddings are L2-normalised) and returns at most `n_results` rows, clamped to the knowledgebase size. `reverse_search` does exact or prefix (`partial_match=True`) label joins; `embed` returns embeddings with ids.
- `indexers/dataclasses.py` wraps pandas DataFrames with Pandera schemas (`coerce=True`) for all inputs/outputs; inputs enforce unique `id`, outputs preserve extra metadata/hook columns. Add or adjust schema columns here when changing method output columns.
- `indexers/qdrant.py` defines `QdrantVectorStore` (search-only: `supports_embed = supports_reverse_search = False`). It validates the collection/configured named vector at init, embeds query batches client-side, calls `QdrantClient.query_points(..., using=vector_name, with_payload=<only required fields>, with_vectors=False)`, and maps payload fields using `QdrantPayloadMapping` to the same `VectorStoreSearchOutput` schema (`code` → `doc_label`, `combined` → `doc_text`, metadata `__id__`/`title`/`level` by default). Effective `n_results` are capped by `QdrantConfig.max_n_results` and the collection point count. `QdrantConfig.from_env()` reads the `QDRANT_*` variables, and API keys are stripped/validated, excluded from repr, and redacted (including escaped forms) in error messages.
- `indexers/hooks/`: hooks are callables keyed in `VectorStore(hooks={...})` as `<method>_preprocess` / `<method>_postprocess` for `search`, `reverse_search`, and `embed`; values may be a single callable or list. Each hook must return the same dataclass type, which is re-validated after the chain. Defaults: `CapitalisationStandardisingHook`, `DeduplicationHook`, `RagHook` (GCP GenAI). `HookBase` provides the abstract interface. Hooks work identically on Qdrant-backed stores.

### `servers/`

- `get_router`, `get_server`, and `run_server` create one sub-router per store at `/<endpoint_name>`. `/search` is always registered; `/embed` and `/reverse_search` are registered only when the store's `supports_embed` / `supports_reverse_search` flags are true (Qdrant stores expose search only). The router also serves a simple HTML search UI at `/` (`servers/ui.py`) and a liveness endpoint at `/healthz`; UI output is rendered with DOM text nodes and the query length is capped by `SERVER_MAX_QUERY_LENGTH` (default 1000) both in HTML and Pydantic validation (`MAX_QUERY_LENGTH`). Server request models cap `entries` at 1000 and search `n_results` at 1000 as defence-in-depth resource limits.
- `servers/qdrant_app.py` provides `create_app()` for production uvicorn (`--factory`); the repository also contains `Dockerfile`, `.dockerignore`, `docker-compose.prod.yml`, and `DEPLOYMENT.md` for the containerized Nginx deployment.
- Pydantic models in `servers/pydantic_models.py` mirror the dataclass schemas and dynamically carry metadata and hook-added columns (extra fields are permitted). Keep request/response conversions aligned with dataclass changes.
- Endpoints are synchronous functions so FastAPI runs them in its threadpool; keep blocking embedding/search work off the async event loop. The built-in server has no authentication or rate limiting; deployments should sit behind an authenticated gateway.

### `evaluation/`

- `Evaluation` requires a ground-truth DataFrame with `text` and `label`; it resets the index to generate unique `qid`s, runs `VectorStore.search(..., n_results=1)` for each store or zero-argument store factory callable, merges ground truth labels, and computes metrics in `evaluation/metrics.py` (`accuracy`, `macro_recall`, `macro_precision`, `macro_f1`).
- Importing `classifai.evaluation` emits a `FutureWarning`; the module is documented as in development.

### Cross-cutting conventions

- `exceptions.py` defines `ClassifaiError` (dataclass with `code` and `context`). Preserve already-classified errors with `except ClassifaiError: raise`; wrap unexpected failures with useful counts/model names in `context`, but never include secrets or full document text.
- `quiet_mode=True` replaces tqdm with a passthrough and calls `logging.basicConfig(..., force=True)` at WARNING; use it in tests/CLI runs to keep output quiet.
- `skip_save=True` keeps a new `VectorStore` in memory only; tests should use it unless persistence is under test.
- The `evaluation`/`indexers`/`servers` modules are tested by mocked-backend regression tests in `tests/test_indexers` and `tests/test_evaluation` (including Qdrant config/store/server/evaluation tests and OpenRouter vectoriser tests); vectoriser tests mock optional SDKs at the module import boundary. Makefile targets for non-vectoriser tests are still commented out; invoke pytest paths directly.
- Linting is Ruff (line length 120, Google docstrings, rules include `S`/bandit-style) and Bandit over `src`; dependency hygiene uses `deptry`. Demo notebooks live under `DEMO/` and are kept output-free by nbstripout.
