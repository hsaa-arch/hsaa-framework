# Hierarchical Semantic Asymmetric Architecture (HSAA) — `v6.0.0`
[![HSAA CI](https://github.com/hsaa-arch/hsaa-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/hsaa-arch/hsaa-framework/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/hsaa-arch/hsaa-framework?label=Release&color=brightgreen)](https://github.com/hsaa-arch/hsaa-framework/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Live Demo](https://img.shields.io🤗%20Live%20Demo-hsaa--explorer-yellow)](https://huggingface.co/spaces/hsaa-arch/hsaa-explorer)

**License:** Apache-2.0 | **Python:** 3.10+ | **Release:** `v6.0.0` | **Verification:** `DeBERTa-v3-small` Cross-Encoder NLI (`EntailmentGuard`)

**HSAA** is a neuro-symbolic, zero-hallucination AI memory and multi-domain reasoning engine modeled on **Pāṇini's *Aṣṭādhyāyī*** (Sūtra → Vṛtti → Bhāṣya). Instead of stuffing massive vector databases with raw documents or media, HSAA distills knowledge into a persistent **SQLite WAL / Sharded KV Symbolic Core** and indexes only `< 16`-word Tier-0 *Sūtra* seeds inside a **Disposable Vector Cache** (`all-MiniLM-L6-v2` + `FAISS` HNSW + `int8`/1-bit quantization).

---

## Core Architecture & `v6.0.0` Modules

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

| Metric | Standard Flat Vector RAG | HSAA Architecture | Impact |
| :--- | :---: | :---: | :--- |
| **Vector Index Footprint** | `16,522` chars | `1,112` chars | **`-93.27%` storage reduction** |
| **Re-Index Embedding Tokens** | `3,305` tokens | `259` tokens | **`-92.16%` compute savings** |
| **Context Window Payload** | `100%` raw chunks | `14.1%` targeted tree | **`-85.9%` LLM token cost** |
| **Deterministic Zoom Latency** | `O(log N)` ANN | `0.543 µs` (`O(1)` KV) | **Exact sub-microsecond jump** |
| **Cross-Domain Retrieval False Positives** (`√budh` vs. `√rakṣ`) | `100%` (unvetoed cosine match) | **`0%`** (`PaninianConstraintVeto` active) | **100% Elimination** (`benchmarks/run_benchmark.py`) |

> **Reproducibility Note:** Running `make bench` (`PYTHONPATH=. python benchmarks/run_benchmark.py`) executes the full multi-domain evaluation with `PaninianConstraintVeto` enabled, verifying that symbolic retrieval filtering preserves the **93.27%** storage reduction and **0.543 µs** lookup speed while cutting cross-domain false positives from **100%** to **0%**.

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
PYTHONPATH=. python benchmarks/run_benchmark.py
```

---

## Citation

```bibtex
@software{hsaa_framework_2026,
  author       = {HSAA Architecture Contributors},
  title        = {HSAA: Hierarchical Semantic Asymmetric Architecture for Zero-Hallucination Neuro-Symbolic Memory},
  version      = {6.0.0},
  year         = {2026},
  url          = {github.com/hsaa-arch/hsaa-framework},
  license      = {Apache-2.0}
}
```
