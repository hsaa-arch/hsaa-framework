# HSAA: Hierarchical Semantic Archival Architecture (`v5.1.0`)

[![License: Apache 2.0](https://shields.io)](https://opensource.org)
[![Python 3.10+](https://shields.io)](https://python.org)
[![Release](https://shields.io)](https://github.com)

**Neuro-symbolic memory architecture decoupling Pāṇinian Sanskrit semantic trees from disposable vector indexes for 92.16% lower RAG re-indexing and deterministic multi-hop reasoning.**

---

## Core Architectural Breakthrough: Asymmetric Computation

Standard RAG systems embed bloated, overlapping text chunks into expensive RAM—causing **embedding model lock-in** and probabilistic cross-chunk drift. **HSAA** separates permanent symbolic truth from disposable neural search indexes:

* **Layer A — Permanent Symbolic Core (`HSAAVault`):** Stores knowledge in 3-tier Pāṇinian semantic trees (*Tier-0 Sūtra → Tier-1 Vṛtti → Tier-2 Bhāṣya*) anchored to normalized `√dhātu` roots (`DhatuOntology`) and persisted to disk via ACID-compliant SQLite WAL-mode Key-Value storage.
* **Layer B — Disposable ANN Vector Index (`DisposableVectorIndex`):** Embeds **only** compact Tier-0 *Sūtra* seeds (`< 16` words) using 384-dimensional dense embeddings (`all-MiniLM-L6-v2`) and `FAISS` HNSW (`IndexHNSWFlat`) for sub-millisecond search.
* **Layer C — Deterministic Logic & Hallucination Guards (`SchemaValidator` & `EntailmentGuard`):** Traverses explicit symbolic root hooks (`vault.zoom()`) in **0.543 µs** and enforces closed-loop ingestion grounding and citation-locked synthesis.
* **Production Routers (`TieredDistillationRouter` & `HybridMemoryRouter`):** Distills batches via a lightweight `7B` local extractor (escalating to frontier LLMs *only* on validation failures) while routing volatile live streams to an ephemeral TTL cache (`/ingest/stream`, `/query/hybrid`).

---

## Empirical Benchmark Summary (6 Domains)

Evaluated across Quantum Computing, AI/Neural Nets, DNA Genetics, Climate Science, Wireless Tech, and World History via `src/benchmark_hsaa.py`:

| Metric | Standard Chunk RAG | HSAA (`v5.1.0`) | Impact |
| :--- | :--- | :--- | :--- |
| **Indexed Seed Compression** | 100% full chunks | **6.73%** (Tier-0 *Sūtra* only) | **93.27% reduction** |
| **Tokens Processed per Re-Index** | 100% corpus | **7.84%** corpus | **92.16% compute savings** |
| **Active Vector RAM Footprint** | 100% baseline | **33.33%** baseline | **66.67% RAM reduction** |
| **Multi-Hop Traversal Latency** | Probabilistic multi-query | **0.543 µs** deterministic hop | **Zero cross-chunk drift** |

---

## Quick Start

    git clone https://github.com
    cd hsaa-framework
    pip install -r requirements.txt

    # Run the v5.1 neuro-symbolic engine & persistence demo
    python src/hsaa_prototype.py

    # Run reproducible benchmarks & unit tests
    python src/benchmark_hsaa.py
    pytest tests/test_hsaa.py

    # Start the FastAPI microservice
    uvicorn src.hsaa_api_server:app --reload

---

## Repository Structure

* `src/hsaa_prototype.py` — v5.1 Engine (WAL KV Vault, FAISS HNSW, EntailmentGuard, Routers)
* `src/hsaa_api_server.py` — FastAPI REST & Hybrid Stream Microservice
* `src/benchmark_hsaa.py` — Reproducible 6-domain empirical benchmark suite
* `schemas/hsaa_node_schema.json` — Strict JSON Schema draft-07 specification
* `data/hsaa_vault_dataset.json` — Verified multi-domain Pāṇinian sample vault
* `docs/HSAA_Whitepaper.md` — Formal architectural & information-theoretic specification
* `prompts/distillation_prompt_template.md` — Structured Pāṇinian tree distillation prompt
* `tests/test_hsaa.py` — Automated schema, zoom, and ingestion test suite
* `Dockerfile` & `requirements.txt` — Containerized deployment & dependencies
* `LICENSE` — Apache 2.0

---

## Citation

If you use or build upon HSAA in your research or systems work, please cite:

    @software{hsaa_2026,
      author  = {hsaa-arch},
      title   = {HSAA: Hierarchical Semantic Archival Architecture},
      year    = {2026},
      version = {5.1.0},
      url     = {https://github.com/hsaa-arch/hsaa-framework}
    }
    
