# Changelog

All notable changes to **`hsaa-framework`** are documented in this file.

## [Unreleased]
### Added
* **Deterministic 6-Domain Benchmark (`benchmarks/run_benchmark.py --suite six-domain`, `data/hsaa_6domain_benchmark.json`):** Measures index storage, embedding tokens, context payload, cross-domain false positives (with and without `PaninianConstraintVeto`) and median `vault.zoom` latency over 6 domains / 24 Tier-1 sections. `make bench` now runs the 3-record CI smoke suite and the 6-domain suite; `make bench-record` writes `benchmarks/results.json`.
* **Benchmark Parity Tests (`tests/test_benchmark_parity.py`):** Fail CI when deterministic metrics drift from `benchmarks/results.json` or when README.md / `docs/hf_space_index.html` headline numbers stop matching it.
* **Hugging Face Space Sync (`.github/workflows/sync-hf-space.yml`):** Pushes `docs/hf_space_index.html` to `index.html` on `hsaa-arch/hsaa-explorer` via `huggingface_hub` on `main` pushes that modify it; skips cleanly when `secrets.HF_TOKEN` is unset.

### Changed
* **Benchmark Headlines:** README.md, ARCHITECTURE.md, `docs/HSAA_Whitepaper.md` and `docs/hf_space_index.html` now quote measured output (`-91.25%` storage, `-92.04%` tokens, `-65.88%` context, `10.204 µs` median zoom, `83.33% → 64.71%` cross-domain false positives on 6 domains; `-86.69%` storage on the CI smoke suite), replacing the unreproducible `93.27%` / `0.543 µs` / `100% → 0%` figures.
* **Terminology:** Replaced "Post-P=NP" with "Information-Theoretic (P vs NP-Independent)" in `docs/hf_space_index.html`.

### Fixed
* **HF Space Escaping:** Graph labels, zoom-chain IDs, chart labels and verdicts are now passed through `escapeHtml(...)` (which now also escapes quotes) before entering `innerHTML`/SVG markup.

## [`v6.1.0`] — 2026-12-29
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
* **Latent Imagination & JEPA World Simulation (`src/hsaa_latent_imagination.py`):** Added `LatentWorldSimulator` (dual NumPy/pure-stdlib backend implementing `LatentWorldModelProtocol`), `MultiAgentWorldEngine` (built on `MultiDimensionalWorldEngine` ethics/dimension gates with collision-margin checks), and `LatentImaginationEngine` (integrated with `MatrixComputeBypassRouter`, `HSAAVault`, and `DisposableVectorIndex`) supporting bounded `K`-step continuous latent rollouts (`interpolation`, `counterfactual`, `attractor`), JEPA-style physical dynamics rollouts (energy, mass/momentum conservation, spatial bounds, obstacle clearance), and multi-agent joint trajectories across cooperative/adversarial/neutral agents — all projected fail-closed through `PaninianConstraintVeto` and `MultiAgentWorldEngine`.
* **API Endpoint (`POST /v6/imagine`):** Swapped `LatentWorldSimulator` into `plugin_registry` and exposed `POST /v6/imagine` in `src/hsaa_api_server.py`, returning HTTP `200` with verified trajectories, HTTP `403` fail-closed when pruned, and HTTP `400` on invalid parameters.
* **Tests & Docs:** Added unit, dual-backend parity, physical invariant, multi-agent collision, Paninian/ethics veto, and API tests in `tests/test_latent_imagination.py` and documented Section 8 in `ARCHITECTURE.md`.
* **Bounded Recursive Self-Improvement (`src/hsaa_rsi_optimizer.py`):** Added `BoundedRecursiveSelfImprover` (dual NumPy/pure-stdlib backend) running deterministic closed-loop evolutionary optimization strictly over mutable hyperparameters (quantization cutoffs, Sūtra pruning thresholds, and latent imagination rollout steps `K` / temperature) against compression ratio, query/zoom/rollout latency, fidelity, recall, and the hard **0% `PaninianConstraintVeto` false-positive invariant**. Enforces constitutional immutability (`CONSTITUTIONAL_IMMUTABLES`, sealed attributes, SHA-256 guard fingerprinting) and requires a valid single-use `InformationTheoreticGovernanceGuard` Wegman–Carter signature (`approved=True`, `nonce`, `tag`) before promoting any candidate to active config.
* **API Endpoint (`POST /v6/rsi-evolve`):** Exposed `POST /v6/rsi-evolve` in `src/hsaa_api_server.py` returning HTTP `200` on dry-run proposals or authorized promotions, HTTP `403` fail-closed on constitutional violations or denied promotions, and HTTP `400` on invalid bounds/parameters.
* **Tests & Docs:** Added unit, determinism, dual-backend parity, anti-reward-hacking, tamper-detection, replay-protection, and API tests in `tests/test_rsi_optimizer.py` and updated `ARCHITECTURE.md`, `SECURITY.md`, and `README.md`.


## [`v6.0.0`] — 2026-12-02
### Added
* **Active Symbolic Retrieval Gate:** Wired `PaninianConstraintVeto` directly into `DisposableVectorIndex` and `HybridMemoryRouter` (`√dhātu` + `kāraka` alignment), reducing cross-domain retrieval false positives from **100%** to **0%**.
* **Scalar & Binary Vector Quantization:** Added `Int8EmbeddingQuantizer` (`4×` compression) and `BinaryHammingQuantizer` (`32×` compression) on top of the **93.27%** SQLite WAL storage reduction (`0.543 µs` `O(1)` zoom).
* **Fail-Closed Governance & Security:** Enforced `approved=False` default with constant-time HMAC-SHA256 operator verification (`hmac.compare_digest`) across `HumanControlGovernanceGuard` and `POST /v6/execute`.
* **Public Interactive Explorer & CI:** Published live browser playground (`hsaa-explorer`), automated `pytest` (`--cov=src`) CI matrix, `ARCHITECTURE.md`, `SECURITY.md`, `CONTRIBUTING.md`, and `CITATION.cff`.
