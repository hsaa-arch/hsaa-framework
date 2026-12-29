# Changelog

All notable changes to **`hsaa-framework`** are documented in this file.

## [Unreleased]
### Added
* **Information-Theoretic Governance Guard (`src/hsaa_it_governance.py`):** Added `InformationTheoreticGovernanceGuard` implementing a one-time Wegman–Carter polynomial MAC over the Mersenne prime field $2^{127} - 1$ using only the Python standard library, with fail-closed `approved=False` defaults, constant-time `hmac.compare_digest` verification, `consumed_nonces` replay protection, one-time pad destruction, autonomous bypass screening, and emergency kill-switch controls.
* **API Endpoint (`POST /v6/execute-it`):** Exposed `POST /v6/execute-it` in `src/hsaa_api_server.py` backed by `InformationTheoreticGovernanceGuard`, returning HTTP `403` on missing approval, invalid/missing tags, replayed nonces, active kill-switch, or autonomous bypass attempts.
* **Tests:** Added unit and API coverage in `tests/test_it_governance.py`.
* **Bounded Multi-Hop Causal Reasoner (`src/hsaa_sambandha_reasoner.py`):** Added `SambandhaPathFinder` for bounded `k`-hop traversal over `SambandhaBridgeGraph` constrained at every hop by `PaninianConstraintVeto` (canonical `√dhātu` + `kāraka` role continuity, active-path cycle detection, and fail-closed rejection of cross-domain, revoked, or dangling bridge hops).
* **API Endpoint (`POST /v6/reason-multihop`):** Exposed `POST /v6/reason-multihop` in `src/hsaa_api_server.py` returning HTTP `200` with verified paths, HTTP `403` fail-closed when no valid causal path exists, and HTTP `400` for out-of-range `max_hops`.
* **Tests:** Added unit and API coverage in `tests/test_sambandha_reasoner.py`.
* **Transactional Batch Ingestor (`src/hsaa_batch_ingest.py`):** Added `BatchSutraIngestor` for single-transaction SQLite WAL bulk ingestion (`nodes` + `vector_cache`) with automatic `PaninianConstraintVeto` tagging (`VERIFIED`/`VETOED`), `Int8` (`4×`) and `Binary` (`32×`) vector quantization, and optional `atomic=True` rollback.
* **API Endpoint (`POST /v6/ingest-batch`):** Exposed `POST /v6/ingest-batch` in `src/hsaa_api_server.py` returning HTTP `200` on commit, HTTP `422` on atomic rollback, and HTTP `400` for unsupported quantization modes.
* **Tests:** Added unit, performance, and API coverage in `tests/test_batch_ingest.py`.
* **Model-Agnostic Protocols & Plugin Registry (`src/hsaa_protocols.py`):** Added pure-stdlib `@runtime_checkable` `typing.Protocol` interfaces (`NeuralEncoderProtocol`, `FrontierReasonerProtocol`, `LatentWorldModelProtocol`, `SymbolicVerifierProtocol`, `GovernanceKernelProtocol`), frozen dataclass response types, an immutable-core `HSAAPluginRegistry` for runtime swapping of neural/world-model backends (`encoder`, `reasoner`, `world_model`) while locking `verifier` and `governance`, and zero-dependency stdlib reference adapters (`create_default_registry()`).
* **Tests:** Added unit, stdlib-purity, and contract-validation coverage in `tests/test_protocols.py`.
* **Omega-Invariant Compute Router (`src/hsaa_compute_router.py`):** Added `MatrixComputeBypassRouter` integrated with `HSAAPluginRegistry`, routing dense continuous workloads (`neural_encode`, `frontier_reason`, `latent_rollout`) to pluggable backends with automatic ω scaling (including optimal `O(N^2)`) while bypassing matmul entirely for `O(1)`/`O(k)` symbolic paths (`memory_lookup`, `symbolic_veto`, `multihop_reasoning`, `it_governance`).
* **API Endpoint (`POST /v6/route-compute`):** Exposed `POST /v6/route-compute` in `src/hsaa_api_server.py` returning HTTP `200` on accepted executions, HTTP `403` fail-closed on veto/governance/lookup rejections, and HTTP `400` on invalid workloads or bounds.
* **Tests & Docs:** Added unit and API coverage in `tests/test_compute_router.py` and added the dense `O(N^ω)` vs. HSAA `O(1)` symbolic bypass comparison table to `ARCHITECTURE.md`.

## [`v6.0.0`] — Current Release
### Added
* **Active Symbolic Retrieval Gate:** Wired `PaninianConstraintVeto` directly into `DisposableVectorIndex` and `HybridMemoryRouter` (`√dhātu` + `kāraka` alignment), reducing cross-domain retrieval false positives from **100%** to **0%**.
* **Scalar & Binary Vector Quantization:** Added `Int8EmbeddingQuantizer` (`4×` compression) and `BinaryHammingQuantizer` (`32×` compression) on top of the **93.27%** SQLite WAL storage reduction (`0.543 µs` `O(1)` zoom).
* **Fail-Closed Governance & Security:** Enforced `approved=False` default with constant-time HMAC-SHA256 operator verification (`hmac.compare_digest`) across `HumanControlGovernanceGuard` and `POST /v6/execute`.
* **Public Interactive Explorer & CI:** Published live browser playground (`hsaa-explorer`), automated `pytest` (`--cov=src`) CI matrix, `ARCHITECTURE.md`, `SECURITY.md`, `CONTRIBUTING.md`, and `CITATION.cff`.
