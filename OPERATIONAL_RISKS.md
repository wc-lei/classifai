# Operational Risk Register — ClassifAI

- **Date:** 2026-12-29
- **Baseline:** upstream `main` (`677c3c5`) plus review fixes and the Qdrant/OpenRouter backend
- **Audience:** project maintainers, model/data owners, platform and security teams deploying ClassifAI
- **Scope:** operational, security, data-governance, reliability, and supply-chain risks arising from running ClassifAI as a library, batch pipeline, or FastAPI service. This document records risks and existing controls; it is not a substitute for a formal threat model or DPIA.

## Risk rating key

- **Likelihood / Impact:** Low, Medium, High
- **Priority:** P1 = address before production/external exposure, P2 = address before scaling or shared deployment, P3 = monitor / improve

---

## 1. Risk summary

| ID | Category | Risk | Likelihood | Impact | Priority |
|----|----------|------|------------|--------|----------|
| OPS-01 | Security | FastAPI service ships without authentication, authorization, rate limiting, or payload-size limits | High | High | P1 |
| OPS-02 | Security / Availability | `reverse_search(partial_match=True)` performs a prefix join that can consume large memory | Medium | High | P1 |
| OPS-03 | Privacy / Compliance | Free-text data and knowledgebase documents are sent to external cloud/LLM providers | High | High | P1 |
| OPS-04 | Security | Prompt injection from untrusted query or knowledgebase text reaches `RagHook` LLM calls | Medium | High | P1 |
| OPS-05 | Data integrity | `overwrite=True` recursively deletes an existing output directory before rebuild | Medium | High | P1 |
| OPS-06 | Availability | Search/embed work is CPU/GPU-bound and can exhaust server worker threads | Medium | Medium | P2 |
| OPS-07 | Data integrity | `from_filespace` trusts metadata fields (`vector_shape`, `num_vectors`, `vectoriser_class`) without cross-checking parquet contents | Medium | Medium | P2 |
| OPS-08 | Supply chain | Heavy optional backends (`torch`, `transformers`, `fastembed`, cloud SDKs) widen the dependency attack surface | Medium | High | P1 |
| OPS-09 | Supply chain | CI does not run dependency vulnerability scanning or enforce secret scanning | Medium | High | P2 |
| OPS-10 | Model / Correctness | Search assumes L2-normalised embeddings but vectorisers do not enforce normalisation | Medium | Medium | P2 |
| OPS-11 | Privacy | `RagHook` places raw LLM response text in `HookError` context and may be logged | Medium | Medium | P2 |
| OPS-12 | Observability | No structured logging, metrics, health checks, request tracing, or audit trail | HIGH | Medium | P2 |
| OPS-13 | API behaviour | Domain errors surface as HTTP 500 rather than 4xx/502 responses in the server | Medium | Medium | P2 |
| OPS-14 | Availability | Model/artifact cold start and network download failures at startup | Medium | Medium | P2 |
| OPS-15 | Data governance | Vector stores and metadata persist derived representations of potentially personal/sensitive text with no built-in access control or retention policy | Medium | High | P1 |
| OPS-16 | Compatibility | CI tests only Python 3.12 on Linux; Windows/other Python versions and remote `gs://` filesystem paths are less exercised | Medium | Medium | P3 |
| OPS-17 | Release process | Version is duplicated across `pyproject.toml`, package `__init__.py`, and `CHANGELOG.md`; releases are manually dispatched | Low | Medium | P3 |
| OPS-18 | Correctness / Evaluation | Evaluation module is explicitly in development and reports only top-1 retrieval metrics | Medium | Medium | P3 |
| OPS-19 | Availability / Dependency | Qdrant Cloud is the single retrieval dependency for Qdrant-backed stores; no local vector-index fallback exists | Medium | High | P2 |
| OPS-20 | Security / Secrets | Read-only Qdrant API key and tenant endpoint are loaded from environment/secret configuration; leakage or misconfiguration exposes collection metadata/query access | Medium | High | P1 |
| OPS-21 | Model / Correctness | Query embedding via OpenRouter (`openai/text-embedding-3-large`) must match the stored Azure OpenAI `text-embedding-3-large` (3072-dim) vectors migrated from Azure AI Search | High | High | P1 |
| OPS-22 | Data integrity | Qdrant collection payload schema, named-vector names, or dimensions can change independently of ClassifAI | Medium | Medium | P2 |
| OPS-23 | Privacy / Vendor | OpenRouter embedding API receives raw query text and depends on third-party availability, rate limits, and billing | High | High | P1 |

---

## 2. Detailed risks and controls

### OPS-01 — Unauthenticated, unbounded REST API (P1)

- **What can happen:** `get_server` / `get_router` / `run_server` expose search, embed, and reverse-search endpoints with no authentication, authorization, rate limiting, request-size caps, or per-request result caps. `run_server` defaults to `127.0.0.1`, but operators commonly bind `0.0.0.0` for containers or shared deployments.
- **Operational impact:** anyone who can reach the service can run embedding calls (costly for cloud vectorisers), submit large query batches, and read the entire knowledgebase through search/reverse-search results.
- **Existing controls:** loopback default; FastAPI generated schema/docs; input dataclass validation rejects malformed/duplicate IDs; host and port parameters are explicit; server request models cap entries at 1000 and search `n_results` at 1000; query text is capped by `SERVER_MAX_QUERY_LENGTH` (default 1000) in both the HTML UI and Pydantic validation; the built-in UI renders results with DOM `textContent` to avoid HTML injection; Qdrant searches additionally cap results by `QDRANT_MAX_N_RESULTS` and collection point count and request only mapped payload fields; `DEPLOYMENT.md`/`docker-compose.prod.yml` bind the container to host loopback behind Nginx and run non-root with a read-only root filesystem and dropped capabilities.
- **Residual risk:** no built-in access control or quota enforcement.
- **Required before deployment:** put the service behind an authenticated API gateway/reverse proxy, restrict network egress/ingress, enforce request body and `n_results`/`max_n_results` caps, add rate limiting, disable or protect `/docs`/`/openapi.json` where appropriate, and use TLS.

### OPS-02 — Memory amplification in partial reverse search (P1)

- **What can happen:** `reverse_search(..., partial_match=True)` joins every document against every query label using a `starts_with` predicate. Large knowledgebases multiplied by many query labels can create a very large intermediate table before `max_n_results` is applied.
- **Operational impact:** worker memory exhaustion, container OOM kill, denial of service for other requests.
- **Existing controls:** validation of query IDs and `max_n_results`; result limiting eventually applied per query.
- **Recommended mitigation:** cap knowledgebase/query batch sizes at the service layer, pre-filter per query label instead of cross-joining, add memory limits to the process/container, and benchmark against the largest expected knowledgebase.

### OPS-03 — External data transfer to cloud embedding/LLM providers (P1)

- **What can happen:** `GcpVectoriser`, `RagHook`, and (for hosted HuggingFace models) `HuggingFaceVectoriser` send query text, knowledgebase documents, and metadata to third-party services. Survey free-text responses frequently contain personal data or special-category data.
- **Operational impact:** unlawful or unapproved data disclosure, data residency breaches, unexpected API spend, processor/contract gaps.
- **Existing controls:** API-key vs project/location credential separation; client construction is explicit; Google auth logging lowered to WARNING.
- **Required controls:** complete DPIA/data-protection review, ensure provider contract/region/residency, redact or minimax PII before sending, prefer approved local/on-prem free-text embedding models where possible, restrict and monitor API keys, set budget/quota alerts, and document data flows.

### OPS-04 — Prompt injection via knowledgebase or query text (P1)

- **What can happen:** `RagHook` concatenates query text and search results into an LLM prompt. A malicious or compromised knowledgebase entry or user query can contain instructions that override the system prompt, induce disclosure, or produce misleading classifications.
- **Operational impact:** incorrect official statistics/labels, unsafe or biased output returned to downstream users, data exfiltration through prompt instructions, reputational harm.
- **Existing controls:** RAG responses are appended as a separate column and validated search schema is preserved; default responses parsed as JSON list and length-checked.
- **Recommended controls:** treat LLM output as untrusted, keep human review for official outputs, use least-privilege LLM credentials, isolate prompt content in delimiters, validate/allowlist parsed response values, log prompts/responses only with data-protection approval, and evaluate adversarial knowledgebase entries.

### OPS-05 — Destructive overwrite during rebuild (P1)

- **What can happen:** `VectorStore(..., overwrite=True)` removes an existing output directory before building the new index. Earlier review added a guard that refuses cwd, home, filesystem root/ancestors, and directories containing the input file. A dedicated store directory can still be deleted, and if index construction fails after deletion the previous persisted store is lost.
- **Operational impact:** loss of a known-good vector store, outage during rebuilds, accidental deletion of co-located files in the output directory.
- **Existing controls:** overwrite defaults to `False`; unsafe local directory guard; output-directory existence check.
- **Recommended controls:** build to a new versioned/temporary directory and atomically swap/replace under a lock; back up known-good stores; restrict file permissions and backups; avoid pointing `output_dir` at shared or user-data directories.

### OPS-06 — Worker thread / compute exhaustion (P2)

- **What can happen:** Search and embedding are CPU/GPU-heavy; endpoints were changed from `async` handlers to synchronous handlers so FastAPI runs them in its threadpool, but concurrency is not bounded and there is no queueing/backpressure. Cloud API rate limits may also be hit under concurrent load.
- **Operational impact:** latency spikes, timeout errors, throttling from embedding providers, worker starvation for other endpoints.
- **Existing controls:** synchronous handlers avoid blocking the event loop; dataclasses validate query batch shape; batching supported.
- **Recommended controls:** bound threadpool/worker counts, add request timeouts and retry/backoff with circuit breaking for external providers, cache or precompute embeddings where appropriate, size memory/GPU requests from measured throughput, and load-test with expected concurrency.

### OPS-07 — Trust in persisted metadata and filespace artifacts (P2)

- **What can happen:** `VectorStore.from_filespace` checks required metadata keys and vectoriser class name but does not cross-check `vector_shape`/`num_vectors` against the parquet file, nor verify artifact provenance/integrity. `vectors.parquet` and `metadata.json` loaded from shared or remote locations are trusted input.
- **Operational impact:** silent mismatch, incorrect result counts/telemetry, or tampered store causing operational failures; loading untrusted parquet/metadata still requires filesystem/network access.
- **Existing controls:** required-key and type validation, safe built-in type deserialisation, reserved metadata-key rejection, vectoriser class-name match, empty/missing-column checks.
- **Recommended controls:** store checksums and schema versions, cross-validate metadata against parquet contents, store embeds at build time, restrict write access to filespace paths/buckets, and treat external stores as untrusted artifacts.

### OPS-08 — Heavy optional dependencies and model supply chain (P1)

- **What can happen:** `classifai[all]` installs `torch`, `transformers`, `fastembed`, `google-genai`, `ollama`, and supporting packages. Model weights are downloaded from HuggingFace by default (`model_revision="main"`), and `trust_remote_code` is user-overridable. Optional packages expand runtime size, CVE exposure, and outbound network requirements.
- **Operational impact:** image bloat, slow/blocked cold starts, compromised or unexpectedly changed upstream model revision, dependency vulnerabilities, licence/compatibility issues.
- **Existing controls:** optional dependency isolation via extras; `check_deps` gives explicit install guidance; HuggingFace `trust_remote_code` defaults to `False`; model revision parameter exists; dependency lockfile and `uv` workflow; FastEmbed supports a pre-downloaded local model path.
- **Recommended controls:** pin model revisions/checksums and use local model cache or air-gapped artifacts; disallow `trust_remote_code=True` unless reviewed; install only required extras in production images; run `pip-audit`/OSV/Dependabot/Snyk on a schedule and gate releases; verify upstream model cards/licences; pin container base images.

### OPS-09 — CI/CD security and dependency scanning gaps (P2)

- **What can happen:** CI runs Ruff/Bandit and unit tests, but dependency vulnerability scanning is not part of CI; Gitleaks and `detect-secrets` pre-commit hooks are optional/local and the Docker-backed Gitleaks hook is skipped unless installed; Bandit checks `src/` only.
- **Operational impact:** vulnerable dependency or accidental secret could reach a release/artifact.
- **Existing controls:** Bandit on `src`; Ruff `S` rules; pinned GitHub Actions SHAs; workflow permissions minimised; release workflow rejects unformatted versions and guards shell interpolation.
- **Recommended controls:** enable Dependabot/renovate and dependency audit in CI, enable GitHub secret scanning/push protection, run `detect-secrets`/Gitleaks in CI or a required pre-push hook, and add SBOM/provenance generation for releases.

### OPS-10 — Similarity correctness depends on embedding normalisation (P2)

- **What can happen:** `VectorStore.search` scores via dot product, documented as equivalent to cosine similarity when embeddings are L2-normalised. The bundled vectorisers do not explicitly renormalise outputs; some models return unnormalised vectors.
- **Operational impact:** rankings may favour documents with larger embedding norms, producing subtly inaccurate classifications and evaluation metrics that do not generalise across backends.
- **Recommended controls:** confirm normalisation behaviour for each chosen model, normalise at vectorisation or search time (with store migration/versioning if changed), and evaluate against a representative labelled dataset before production use.

### OPS-11 — LLM response text in error context / logs (P2)

- **What can happen:** `RagHook` includes the raw LLM response in `HookError` context on JSON parsing failures; exception messages may be logged by the host application or server logs.
- **Operational impact:** personal or sensitive content from queries/documents or model output could appear in logs retained beyond intended scope.
- **Recommended controls:** log only error types/IDs at INFO/WARNING, redact or truncate response context, configure structured logging retention and access controls, and avoid logging raw query/doc text.

### OPS-12 — Limited observability and auditability (P2)

- **What can happen:** the package provides Python logging only; there are no request metrics, health/readiness endpoints, latency/error dashboards, audit records of who classified what, or alerting hooks out of the box.
- **Operational impact:** incidents (slow embedding provider, memory growth, failed store load, bad model output) are harder to detect and diagnose; audit/compliance evidence is missing.
- **Recommended controls:** emit structured logs with correlation/request IDs, expose health/metrics endpoints at the wrapper/service layer, add provider latency/error metrics, monitor memory/CPU, and record audit metadata for official statistical outputs.

### OPS-13 — Error-to-HTTP status mapping (P2)

- **What can happen:** `DataValidationError`, `HookError`, `ConfigurationError`, `ExternalServiceError`, and other `ClassifaiError` exceptions raised inside server endpoints are not translated to 4xx/502 HTTP responses; FastAPI returns generic 500s (e.g., empty `entries` list, invalid hook result, provider failure).
- **Operational impact:** callers cannot distinguish client mistakes from server/provider outages; retries and alerting may behave incorrectly; logs hide actionable context.
- **Recommended controls:** add FastAPI exception handlers mapping validation/hook errors to 422/400 and upstream provider failures to 502/503 with sanitised details; include correlation IDs.

### OPS-14 — Startup and dependency-availability risk (P2)

- **What can happen:** instantiating vectorisers loads models or opens cloud clients; failures (missing extras, blocked HuggingFace downloads, invalid credentials, GPU OOM, unavailable Ollama server) occur at startup or first request.
- **Operational impact:** service crash loops, readiness failures, unpredictable first-request latency.
- **Existing controls:** typed errors (`ConfigurationError`, `ExternalServiceError`, `OptionalDependencyError`) with actionable messages; local paths/caches supported (`specific_model_path`, `cache_dir`).
- **Recommended controls:** prefetch/cache models in image build or init container, add startup/readiness checks, validate credentials at deploy time, and set timeouts/retries for model downloads.

### OPS-15 — Data governance of knowledgebases and vector stores (P1)

- **What can happen:** knowledgebase CSVs, `vectors.parquet`, and `metadata.json` contain source text, labels, IDs, embeddings, and metadata, potentially including personal or sensitive survey responses. There is no built-in encryption, access control, retention, or erasure mechanism.
- **Operational impact:** unauthorised access/disclosure, non-compliance with data-protection retention/erasure obligations, embedding-inversion or re-identification risk from stored vectors.
- **Recommended controls:** classify data sensitivity, restrict filesystem/bucket permissions and encryption at rest/in transit, define retention and deletion procedures for stores and backups, minimise text/metadata stored, avoid storing direct identifiers in metadata, and include vector stores in information-asset registers.

### OPS-16 — Platform compatibility and remote filesystem variance (P3)

- **What can happen:** CI exercises Python 3.12 on Ubuntu only; local development occurs on Windows. `fsspec` remote filesystems (`gs://`) depend on optional `gcsfs` credentials and path semantics; pandas/polars/pandera major versions can change schema/join behaviour.
- **Operational impact:** environment-specific failures, path/encoding issues, unverified installs on supported Python >=3.11.
- **Existing controls:** dependency bounds; fsspec abstraction; Windows path fixes in `from_filespace`; Ruff/format checks.
- **Recommended controls:** expand CI matrix to Python 3.11/3.13 and Windows, add mocked/contract tests for remote filesystems, pin production dependency versions via lockfile, and test in the target container image.

### OPS-17 — Release and version consistency (P3)

- **What can happen:** version appears in `pyproject.toml`, `src/classifai/__init__.py`, and `CHANGELOG.md`; release is a manual workflow dispatch that creates tags/wheels. Mismatch or failed workflow can block/confuse consumers.
- **Existing controls:** release workflow validates changelog/package version and version format; builds wheel and uploads to GitHub release; docs publish workflow separate and fixed to explicit Python version.
- **Recommended controls:** automate version bump/single source of truth, require release checklist/protected environment approvals, and add signed releases/provenance where required.

### OPS-18 — Evaluation module maturity and metric scope (P3)

- **What can happen:** importing `classifai.evaluation` emits a `FutureWarning`; evaluation measures top-1 retrieval-as-classification only, uses a shared `metric_results` dict overwritten per store, and `output_file` saving depends on `save_output`. Evaluation failures can hide provider/config issues behind `EvaluationError`.
- **Operational impact:** overconfident acceptance of models based on limited metrics; breaking API changes in the evaluation module; incomplete audit of per-store results unless the returned DataFrame is inspected.
- **Recommended controls:** treat evaluation as indicative, extend to top-k/calibration/uncertainty metrics as needed, add tests/validation for evaluation datasets, persist evaluation configuration and dataset version alongside results, and monitor changes to the in-development API.

### OPS-19 — Qdrant Cloud retrieval dependency and no fallback (P2)

- **What can happen:** `QdrantVectorStore` depends synchronously on the configured Qdrant Cloud collection for every search. There is no local parquet/numpy fallback when Qdrant is unavailable, rate-limited, re-indexing, or misconfigured.
- **Operational impact:** search outage; failed classifications/evaluations; user-facing errors during Qdrant maintenance or connectivity issues.
- **Existing controls:** explicit `QdrantConfig` validation, fail-fast collection/named-vector validation at startup, bounded timeout configuration, configurable `QDRANT_MAX_N_RESULTS` cap (default 100), collection point-count cap, payload-field filtering, structured `ExternalServiceError`/`ConfigurationError` mappings.
- **Recommended controls:** monitor Qdrant health/query latency; configure retries/backoff and timeout budgets at the service layer; document incident/rollback procedures; consider a local fallback store or cached results for critical pipelines; restrict `n_results` and request rates.

### OPS-20 — Qdrant endpoint/API-key secret handling (P1)

- **What can happen:** `QDRANT_URL` and `QDRANT_API_KEY` identify a cloud collection; misconfiguration, logging, or leakage permits unauthorised read/search access or denial via quota use. The URL also embeds tenant-specific infrastructure information.
- **Existing controls:** both values are environment-driven, not hardcoded; API keys are stripped/validated against whitespace and control characters, excluded from dataclass repr, and redacted (including escaped representations) from error messages; read-only collection access is sufficient for search; JSON config parsing errors omit raw env values and suppress chained parser documents.
- **Recommended controls:** store keys in a secret manager, restrict environment/log access, rotate keys, use least-privilege/read-only Qdrant tokens, enforce HTTPS, avoid committing `.env`, and review deployment logs for accidental key exposure.

### OPS-21 — Query-embedding compatibility with existing 3072-dim vectors (P1)

- **What can happen:** `QdrantVectorStore` embeds query text client-side through the configured `VectoriserBase` (`OpenRouterVectoriser` with `openai/text-embedding-3-large`). Stored vectors were originally generated with Azure OpenAI `text-embedding-3-large` (3072 dimensions) and migrated from Azure AI Search. If the runtime model/version/provider routing or preprocessing differs from the original Azure OpenAI deployment, similarity scores are not comparable and retrieval accuracy can silently degrade.
- **Operational impact:** incorrect classifications and evaluation results while the system still returns plausible-looking nearest neighbours; difficult-to-diagnose quality regression.
- **Existing controls:** embedding model/config is configurable via environment; `QdrantVectorStore` validates embedding dimension against the collection's named-vector size; OpenRouter vectoriser validates response count/shape/dimension and supports optional `OPENROUTER_EMBEDDING_EXTRA_BODY` / dimensions settings.
- **Required validation:** before go-live, run a known-query calibration test against `combined_embedding` (e.g. woodworking query should return `code = "7523"`) and compare with the historical Azure OpenAI extraction configuration; record exact model ID, provider route, dimensions (3072), and preprocessing. If the compatible model/version is unavailable through OpenRouter, pin provider routing (e.g. Azure/EU in-region) or use the original Azure OpenAI deployment directly; otherwise re-embedding the collection is required.

### OPS-22 — Qdrant collection schema/configuration drift (P2)

- **What can happen:** payload fields (`code`, `combined`, `__id__`, `title`, `level`), named vectors (`combined_embedding` and the other six), or dimensions can be changed independently in Qdrant. ClassifAI maps payload fields by configuration and searches only the configured vector name.
- **Operational impact:** failed searches with `DataValidationError`/`ConfigurationError` when fields/vectors are missing, or unexpected retrieval behaviour if vectors are rebuilt with a different model/dimension.
- **Existing controls:** named-vector presence and size checked at initialisation; payload fields checked per result with explicit missing-field errors; field/vector names configurable via env (`QDRANT_VECTOR_NAME`, `QDRANT_LABEL_FIELD`, `QDRANT_TEXT_FIELD`, `QDRANT_METADATA_FIELDS`); API keys redacted.
- **Recommended controls:** version/change-manage Qdrant collections and payload schemas; run integration smoke tests after collection changes; document collection ownership and re-indexing process.

### OPS-23 — OpenRouter embedding service privacy, availability, and cost (P1)

- **What can happen:** `OpenRouterVectoriser` sends raw query text to OpenRouter's embeddings endpoint (model `openai/text-embedding-3-large`); the service can be unavailable, rate-limited, change model/provider availability, or incur per-request charges. Query text may contain personal data.
- **Operational impact:** data-protection/compliance exposure, classification outage, unexpected cost, latency.
- **Existing controls:** API key/base URL/model/dimensions/extra body/header settings are env-configurable; API keys are excluded from repr and redacted from error contexts; response shape/count/dimension validation; HTTP timeout config.
- **Recommended controls:** complete DPIA/data-protection assessment for OpenRouter usage; verify provider data-retention/region terms; use secret-managed keys with quotas/alerts; configure timeouts/retries/backoff; monitor latency/error rates/cost; restrict query payloads to necessary text; document fallback model/provider or local embedding alternative.

---

## 3. Minimum pre-production checklist

- [ ] DPIA / data-protection and security approval for data sent to embedding/LLM providers
- [ ] Authenticated gateway, TLS, rate limits, payload limits, and network isolation in front of FastAPI
- [ ] Hard caps on query batch size, `n_results`, `max_n_results`, and `partial_match` usage; load/soak test against largest knowledgebase
- [ ] Immutable/versioned store builds with backups and safe atomic replacement instead of in-place recursive overwrite
- [ ] Pinned, reviewed model revisions and local/cached model artifacts; only required extras installed
- [ ] Dependency vulnerability scanning and secret scanning active in CI; SBOM/release approval process
- [ ] Structured logging, health/metrics endpoints, alerting, and log-redaction review
- [ ] Access controls/encryption/retention applied to knowledgebase CSV, parquet, and metadata storage
- [ ] Human review/validation process for model and RAG outputs used in official statistics
- [ ] Documented runbook covering provider outages, quota exhaustion, credential rotation, and rollback
- [ ] Qdrant/OpenRouter environment variables populated via secret manager; `.env` excluded from VCS
- [ ] Calibration test confirms query embeddings match the existing Qdrant 3072-dim vector space
- [ ] Qdrant endpoint/collection/payload mapping and OpenRouter model/config recorded in deployment documentation

## 4. Review notes

- Risks OPS-01 through OPS-18 were identified from a static review of the repository plus the working-tree review fixes dated 2026-12-29 (unsafe overwrite guard, hook immutability, bounded top-k, safer metadata deserialisation, sync server endpoints, CI workflow hardening). Those fixes reduce likelihood/impact where noted but do not remove the need for deployment-layer controls.
- Risks OPS-19 through OPS-23 cover the Qdrant-backed retrieval and OpenRouter client-side embedding integration added to the fork.
- This register should be reviewed whenever the deployment topology, embedding/LLM provider, data sensitivity, or exposed network surface changes.
