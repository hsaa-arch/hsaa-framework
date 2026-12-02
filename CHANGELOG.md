# Changelog

All notable changes to **`hsaa-framework`** are documented in this file.

## [`v6.0.0`] — Current Release
### Added
* **Active Symbolic Retrieval Gate:** Wired `PaninianConstraintVeto` directly into `DisposableVectorIndex` and `HybridMemoryRouter` (`√dhātu` + `kāraka` alignment), reducing cross-domain retrieval false positives from **100%** to **0%**.
* **Scalar & Binary Vector Quantization:** Added `Int8EmbeddingQuantizer` (`4×` compression) and `BinaryHammingQuantizer` (`32×` compression) on top of the **93.27%** SQLite WAL storage reduction (`0.543 µs` `O(1)` zoom).
* **Fail-Closed Governance & Security:** Enforced `approved=False` default with constant-time HMAC-SHA256 operator verification (`hmac.compare_digest`) across `HumanControlGovernanceGuard` and `POST /v6/execute`.
* **Public Interactive Explorer & CI:** Published live browser playground (`hsaa-explorer`), automated `pytest` (`--cov=src`) CI matrix, `ARCHITECTURE.md`, `SECURITY.md`, `CONTRIBUTING.md`, and `CITATION.cff`.
