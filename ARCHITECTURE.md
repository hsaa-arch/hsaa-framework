# HSAA System Architecture (`v6.0.0`)

## 1. Two-Tier Asymmetric Pipeline
1. **Tier-0 Disposable Vector Cache (`all-MiniLM-L6-v2` / Quantized):** Indexes compact sub-16-word Pāṇinian Sūtras (`√dhātu + pratyaya + [kāraka]`) using `4×` Int8 or `32×` 1-bit Binary quantization.
2. **PaninianConstraintVeto Gate:** Deterministic symbolic check verifying `√dhātu` and `kāraka` alignment between query intent and candidate nodes before retrieval is permitted.
3. **SQLite WAL Symbolic Core (`HSAAVault`):** Primary-key `O(1)` `zoom()` expansion (`10.204 µs` median, 6-domain reference run in `benchmarks/results.json`) retrieving full Tier-1 (`Vṛtti`) and Tier-2 (`Bhāṣya`) payloads without vector index bloat.

### Theoretical Motivation: Deterministic $O(1)$ Lookups vs. Dynamic Writes
* **Separating Dynamic Ingest from Deterministic $O(1)$ Zoom:** Deterministic linear-memory dictionaries cannot simultaneously guarantee $O(1)$ lookups and $O(1)$ dynamic updates without randomness. HSAA isolates dynamic, randomized/sharded ingestion in Tier-0 (`HybridMemoryRouter` / `ShardedKVStore`) while keeping Tier-1 (`SQLite WAL` Sūtra trees) optimized for deterministic $O(1)$ (`10.204 µs` median reference run) hook lookups.
  
## 2. Explicit Architectural Boundaries
* **Perception Adapter Boundary:** `OmniRoot` accepts pre-extracted OCR/vision text and URIs, delegating heavy OCR/video decoding to upstream adapters so core installs remain lightweight.
* **Zero-Bloat Security Boundary:** Cryptographic HMAC-SHA256 operator tokens (`hmac`, `hashlib`, `secrets`), Wegman–Carter polynomial MACs over the Mersenne prime field $2^{127} - 1$ (`InformationTheoreticGovernanceGuard`), `sqlite3` WAL storage, and `ast` code auditing rely solely on the Python 3.11 standard library.

## 3. Fail-Closed Governance Invariant
* All state-changing executions in `HumanControlGovernanceGuard`, `InformationTheoreticGovernanceGuard`, `ClosedLoopFrontierCoprocessor`, and `FastAPI` (`/v6/execute`, `/v6/execute-it`) default to `approved=False` and require valid operator signatures/tags.
* `InformationTheoreticGovernanceGuard` (`POST /v6/execute-it`) enforces single-use Wegman–Carter one-time-pad tags over $\mathbb{F}_{2^{127}-1}$ verified in constant time (`hmac.compare_digest`), with strict `consumed_nonces` replay protection and one-time pad destruction after consumption.

## 4. Bounded Multi-Hop Causal Reasoning
* `SambandhaPathFinder` (`src/hsaa_sambandha_reasoner.py`, exposed via `POST /v6/reason-multihop`) performs bounded `k`-hop BFS causal traversal over `SambandhaBridgeGraph`.
* Every hop is gated fail-closed by `PaninianConstraintVeto`, requiring exact canonical `√dhātu` and `kāraka` role continuity, rejecting cross-domain/revoked/dangling hops, and detecting cycles along active paths.

## 5. Transactional Batch Ingestion
* `BatchSutraIngestor` (`src/hsaa_batch_ingest.py`, exposed via `POST /v6/ingest-batch`) writes validated canonical nodes and quantized vectors (`Int8EmbeddingQuantizer` `4×` and/or `BinaryHammingQuantizer` `32×`) inside a single SQLite WAL `BEGIN IMMEDIATE` transaction, with optional `atomic=True` rollback on any validation failure.
* Each ingested node is automatically tagged via `PaninianConstraintVeto` (`VERIFIED` / `VETOED`); vetoed nodes remain auditable in SQLite but are excluded from the active Tier-0 vector index.

## 6. Model-Agnostic Protocols & Immutable Plugin Registry
* `src/hsaa_protocols.py` defines pure-stdlib `@runtime_checkable` `typing.Protocol` contracts (`NeuralEncoderProtocol`, `FrontierReasonerProtocol`, `LatentWorldModelProtocol`, `SymbolicVerifierProtocol`, and `GovernanceKernelProtocol`) with frozen dataclass value types and zero third-party dependencies.
* `HSAAPluginRegistry` allows runtime validation and atomic swapping of pluggable backends (`encoder`, `reasoner`, `world_model`) with an immutable `swap_log`, while locking core invariants (`verifier`, `governance`) against registration, swapping, unregistration, or attribute mutation.
* Lightweight stdlib reference adapters (`StdlibHashEncoderAdapter`, `StdlibTemplateReasonerAdapter`, `StdlibCausalWorldModelAdapter`, `PaninianSymbolicVerifierAdapter`, `DefaultGovernanceKernelAdapter`) ensure out-of-the-box execution without optional ML SDKs.

## 7. Omega-Invariant Compute Routing (`MatrixComputeBypassRouter`)
* `src/hsaa_compute_router.py` (exposed via `POST /v6/route-compute`) separates ω-dependent continuous neural compute from ω-invariant symbolic execution:
  * **Dense Continuous Plane (`omega_dependent=True`):** `neural_encode`, `frontier_reason`, and `latent_rollout` dispatch to pluggable `HSAAPluginRegistry` backends, automatically tracking dense matrix multiplication exponent ω (`2.371339` default, scaling cleanly to `optimal_quadratic_O(N^2)` when ω reaches `2.0`).
  * **Symbolic Bypass Plane (`omega_dependent=False`):** `memory_lookup`, `symbolic_veto`, `multihop_reasoning`, and `it_governance` bypass dense matrix multiplication entirely via `O(1)` / `O(k)` deterministic paths.

| Workload | Dense Lab Stack (`O(N^ω)`) | HSAA Symbolic Bypass | Depends on `ω`? | Scaling Tier |
| :--- | :--- | :--- | :---: | :--- |
| **Memory Lookup / Zoom** | `O(N^ω)` attention / ANN scan | `O(1)` SQLite WAL primary-key lookup (`HSAAVault`) | **No** | `omega_invariant` |
| **Symbolic Constraint Veto** | `O(N^ω)` reward/classifier pass | `O(1)` `PaninianConstraintVeto` (`√dhātu` + `kāraka`) | **No** | `omega_invariant` |
| **Multi-Hop Causal Reasoning** | `O(k · N^ω)` dense autoregressive chain | `O(k)` `SambandhaPathFinder` bounded BFS | **No** | `omega_invariant` |
| **Governance Authorization** | `O(N^ω)` policy LLM guardrail | `O(1)` Wegman–Carter MAC (`2^127 - 1`, `hmac.compare_digest`) | **No** | `omega_invariant` |
| **Neural Encoding / Reasoning / Rollout** | `O(N^ω)` fixed dense stack | Pluggable `HSAAPluginRegistry` backends (auto-scales to `O(N^2)`) | **Yes** | `subcubic_fast_O(N^omega)` → `optimal_quadratic_O(N^2)` |
| **Latent Imagination Projection Gate** | `O(k · N^ω)` unconstrained rollout | `O(1)` `PaninianConstraintVeto` + `MultiAgentWorldEngine` fail-closed pruning | **No** (gate) / **Yes** (rollout) | `omega_invariant` gate over pluggable simulator |

## 8. Bounded Latent Imagination & JEPA World Simulation
* `src/hsaa_latent_imagination.py` (exposed via `POST /v6/imagine`) implements `LatentWorldSimulator` (conforming to `LatentWorldModelProtocol`, dual NumPy/pure-stdlib backends), `MultiAgentWorldEngine` (extending `MultiDimensionalWorldEngine` ethics/dimensional boundaries with collision-margin checks), and `LatentImaginationEngine` (wired into `MatrixComputeBypassRouter`).
* **Three Rollout Modes:**
  1. **Continuous Latent Rollouts (`mode="latent"`):** Bounded `K`-step `interpolation`, `counterfactual` perturbation, and contractive `attractor` convergence in $\mathbb{R}^d$, seeded from `HSAAVault` / `DisposableVectorIndex` (or explicit vectors).
  2. **JEPA-Style Physical Dynamics (`mode="physical"`):** Velocity Verlet abstract latent state simulation tracking mechanical energy conservation / dissipation / work-energy balance, mass and momentum conservation residuals, workspace bounds, and obstacle collision margins.
  3. **Multi-Agent Joint Trajectories (`mode="multi_agent"`):** Cooperative (goal-seeking + repulsive deconfliction), adversarial (pursuit/intercept), and neutral agent rollouts with pairwise separation margins and threat proximity tracking.
* **Fail-Closed Projection:** Every imagined trajectory (single or multi-branch) is projected through `PaninianConstraintVeto` (`O(1)` `symbolic_bypass` via `MatrixComputeBypassRouter`) and `MultiAgentWorldEngine` (`SafetyEthicsGuard` + dimensional/collision safety). Cross-domain hallucinations, revoked nodes (`नञ्-निषेध`), physical invariant violations, and unsafe multi-agent collisions are pruned fail-closed (HTTP `403` when no trajectory survives or `strict_all=True` rejects any branch).

## 9. Bounded Recursive Self-Improvement (`BoundedRecursiveSelfImprover`)
* `src/hsaa_rsi_optimizer.py` (exposed via `POST /v6/rsi-evolve`) performs deterministic, seeded closed-loop evolutionary optimization strictly over mutable HSAA hyperparameters:
  * **Quantization cutoffs:** `int8_clip_percentile`, `binary_threshold`, `quantization_mode_weight`.
  * **Sūtra pruning thresholds:** `entailment_threshold`, `sutra_max_words` (capped at `16`), `similarity_prune_threshold`.
  * **Latent imagination parameters:** `imagination_steps` (`K`), `imagination_temperature`.
* **Multi-Objective Fitness & Anti-Reward-Hacking:** Scores candidates deterministically on storage compression ratio, zoom/query/rollout latency, and quantization cosine fidelity, while disqualifying any candidate violating the hard **0% `PaninianConstraintVeto` false-positive invariant**, true-positive recall floor, or quantization fidelity floor.
* **Constitutional Immutability & Promotion Gate:** `CONSTITUTIONAL_IMMUTABLES` (`MappingProxyType`) and SHA-256 code-object fingerprints seal `PaninianConstraintVeto.evaluate_retrieval`, `InformationTheoreticGovernanceGuard.authorize_action`, and fail-closed `approved=False` defaults against mutation or tampering. Promoting any winning candidate requires `promote=True`, strict fitness improvement, `0` invariant violations, AND a single-use `InformationTheoreticGovernanceGuard` Wegman–Carter polynomial MAC tag (`approved=True`, `operator_id`, `nonce`, `tag`) bound by default to `RSI_PROMOTE:<candidate_hash>`.


