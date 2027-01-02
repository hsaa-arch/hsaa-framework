# Hierarchical Semantic Asymmetric Architecture (HSAA) — `v6.1.1`
[![HSAA CI](https://github.com/hsaa-arch/hsaa-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/hsaa-arch/hsaa-framework/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v6.1.1-brightgreen)](https://github.com/hsaa-arch/hsaa-framework/releases/tag/v6.1.1)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Live Demo](https://img.shields.io🤗%20Live%20Demo-hsaa--explorer-yellow)](https://huggingface.co/spaces/hsaa-arch/hsaa-explorer)

**License:** Apache-2.0 | **Python:** 3.10+ | **Release:** `v6.1.1` | **Verification:** `DeBERTa-v3-small` Cross-Encoder NLI (`EntailmentGuard`)

**HSAA** is a neuro-symbolic, zero-hallucination AI memory and multi-domain reasoning engine modeled on **Pāṇini's *Aṣṭādhyāyī*** (Sūtra → Vṛtti → Bhāṣya). Instead of stuffing massive vector databases with raw documents or media, HSAA distills knowledge into a persistent **SQLite WAL / Sharded KV Symbolic Core** and indexes only `< 16`-word Tier-0 *Sūtra* seeds inside a **Disposable Vector Cache** (`all-MiniLM-L6-v2` + `FAISS` HNSW + `int8`/1-bit quantization).

---

## Core Architecture & `v6.1.1` Modules

| Module | Role & Capabilities |
| :--- | :--- |
| **`src/hsaa_prototype.py`** | Core SQLite WAL `HSAAVault` (indexed primary-key `zoom()`), `O(1)` incremental `DisposableVectorIndex`, load-bearing Pāṇinian morphology (`√dhātu` + *pratyaya* + `[kāraka]`), active `PaninianConstraintVeto` retrieval filtering, and `EntailmentGuard`. |
| **`src/hsaa_hyperscale.py`** | 100-server `KVClusterDriver` (`RedisClusterAdapter`), `ShardedKVStore`, `QuantizedHybridRRFIndex` (`int8` dense + `BM25` Reciprocal Rank Fusion), `TemporalVersionManager`, and `SambandhaBridgeGraph`. |
| **`src/hsaa_batch_quantizer.py`** | Micro-batched query/ingestion pipeline (`DynamicMicroBatcher`) and 4x symmetric scalar Int8 embedding compression (`Int8EmbeddingQuantizer`). |
| **`src/hsaa_multimodal.py`** | Native image bounding-box (`bbox`), video timestamp (`start_sec` → `end_sec`), and 8-category acoustic indexing (`voice`, `instrument_sound`, `music`, `tunes`, `sound_effects`, `animal_sound`, `background_sound`, `other_sound`). |
| **`src/hsaa_production_studio.py`** | Fictional adult character vocal profiles (gender, age, pitch, emotion), scene direction cues, and non-bypassable `SafetyEthicsGuard` (strictly excluding minors and harmful scenarios). |
| **`src/hsaa_world_engine.py`** | Multi-dimensional world modeling (`2D_flat`, `3D_spatial`, `4D_spatiotemporal`, `VR_immersive`, `quantum_branching`, `mythic_astral`) with causal character action and surrounding environment responses. |
| **`src/hsaa_scientific_sim.py`** | Safe simulation memory across 8 domains (`fluid_dynamics`, `quantum_physics`, `biomolecular_research`, `materials_and_thermodynamics`, `rocket_propulsion_and_astrodynamics`, `multiplanetary_science`, `radiation_shielding_science`, `multiplanet_human_survivability`) with non-bypassable `BioAndDualUseGuard` and mandatory limitation disclosures. |
| **`src/hsaa_cyber_defense.py`** | Defensive cybersecurity & IP shield (`zero_trust_architecture`, `privacy_by_design_pii_protection`, `intellectual_property_and_digital_assets`, `active_threat_containment_and_soc`, `cryptographic_hygiene`) with automatic PII redaction and non-bypassable `CyberSafetyAndPrivacyGuard`. |
| **`src/hsaa_human_control.py`** | Fail-closed `HumanControlGovernanceGuard` requiring explicit sign-off (`approved=False` default), HMAC-SHA256 operator token verification, leetspeak-normalized safety checks, and immediate kill-switch (`emergency_halt()`). |
| **`src/hsaa_omni_root.py`** | Universal `OmniRoot` mesh promoting raw text, pre-extracted image OCR, and video-frame OCR into dynamic Pāṇinian Sūtras with `O(1)` cross-domain `omni_jump` pointers and `√dhātu` synthesis. |
| **`src/hsaa_frontier_coprocessor.py`** | Human-governed `FrontierCoProcessorBridge` feeding verified `OmniRoot` packets to frontier models with `DeBERTa` NLI-verified write-back, Python AST code verification, single-pass perception caching, and scientific synthesis. |
| **`src/hsaa_protocols.py`** | Pure-stdlib `@runtime_checkable` structural protocols (`NeuralEncoderProtocol`, `FrontierReasonerProtocol`, `LatentWorldModelProtocol`, `SymbolicVerifierProtocol`, `GovernanceKernelProtocol`), immutable `HSAAPluginRegistry` for swapping neural/world-model backends while locking core symbolic/governance invariants, and lightweight stdlib reference adapters. |
| **`src/hsaa_rsi_optimizer.py`** | Constitutionally immutable `BoundedRecursiveSelfImprover` (`POST /v6/rsi-evolve`) optimizing mutable quantization, Sūtra pruning, and latent imagination hyperparameters against compression, latency, fidelity, and the hard **0% `PaninianConstraintVeto` FP invariant**, requiring single-use `InformationTheoreticGovernanceGuard` authorization (`approved=True`) for promotion. |
| **`src/distill_pipeline.py`** | Cost-optimized `Qwen-2.5-7B` / `Llama-3-8B` batch extractor with frontier LLM escalation only on validation rejections. |
| **`src/hsaa_api_server.py` & `app.py`** | FastAPI production microservice + 6-tab Gradio interactive browser explorer. |

---

## Verified Benchmark Results (6-Domain Evaluation)

Every number below is the exact output of `make bench` (`benchmarks/run_benchmark.py --suite all`), recorded in [`benchmarks/results.json`](benchmarks/results.json). Size, token, payload and false-positive metrics are deterministic functions of the committed datasets; zoom latency is a host-dependent wall-clock median.

| Metric | Standard Flat Vector RAG | HSAA Architecture | Impact |
| :--- | :---: | :---: | :--- |
| **Vector Index Footprint** | `7,599` chars (24 Tier-1 sections) | `665` chars (6 Tier-0 seeds) | **`-91.25%` storage reduction** |
| **Re-Index Embedding Tokens** | `1,118` tokens | `89` tokens | **`-92.04%` compute savings** |
| **Context Window Payload** | `7,599` chars (whole document) | `2,593` chars (`34.12%`, seed + 1 zoomed section) | **`-65.88%` LLM context** |
| **Deterministic Zoom Latency** | `O(log N)` ANN | `10.204 µs` median (`O(1)` SQLite PK) | Reference run; varies by host |
| **Cross-Domain Retrieval False Positives** | `83.33%` (30 / 36, unvetoed cosine) | `64.71%` (11 / 17, `PaninianConstraintVeto`) | Veto blocks 19 of 30 cross-domain hits |

**CI smoke benchmark** (3 records, `make bench-smoke`): `2,435` → `324` chars (**`-86.69%`** storage), median zoom `26.158 µs`, false positives `1` → `0` with the veto enabled.

> **Reproducibility Note:** `make bench` runs both suites; `make bench-record` regenerates `benchmarks/results.json`. `tests/test_benchmark_parity.py` fails CI if any deterministic metric drifts from `results.json` or if the headline numbers in this README or `docs/hf_space_index.html` stop matching it. Remaining 6-domain veto false positives come from `√kṛ` (which the veto treats as root-neutral) and from two domains that share `√budh`; see `per_domain` in `results.json`.

> **Documentation & Governance:** See **[ARCHITECTURE.md](ARCHITECTURE.md)** for the two-tier pipeline, perception boundaries, and fail-closed security invariants, and **[CONTRIBUTING.md](CONTRIBUTING.md)** for local `pytest` coverage and contributor rules.

---
### Architectural Boundaries & Zero-Bloat Design
* **Pre-Extracted Perception Adapters:** `ingest_image_text_as_omni_root` and `ingest_video_frame_text_as_omni_root` intentionally accept pre-extracted OCR/vision text and URIs so core deployments remain lightweight without heavy OCR, video-decoding, or cloud S3 SDK binaries.
* **Built-In Cryptographic & AST Primitives:** Operator HMAC-SHA256 signing (`hmac`, `hashlib`, `secrets`), SQLite WAL persistence (`sqlite3`), and Python syntax auditing (`ast`) rely strictly on the Python 3.11 standard library with zero external attack surface.

## Quickstart

```bash
pip install -r requirements.txt
pytest -v
python app.py
make bench   # 3-record smoke + deterministic 6-domain suite
```

---

## Citation

```bibtex
@software{hsaa_framework_2026,
  author       = {HSAA Architecture Contributors},
  title        = {HSAA: Hierarchical Semantic Asymmetric Architecture for Zero-Hallucination Neuro-Symbolic Memory},
  version      = {6.1.1},
  year         = {2026},
  url          = {github.com/hsaa-arch/hsaa-framework},
  license      = {Apache-2.0}
}
```
