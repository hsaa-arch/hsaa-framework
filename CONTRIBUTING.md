# Contributing to HSAA (`v6.0.0`)

1. **Source -> Test -> Docs Rule:** Every new class or capability added under `src/` must include unit tests in `tests/` and an entry in `README.md`.
2. **Run Tests & Coverage Locally:**
   ```bash
   pytest
   ```
   (`pytest.ini` automatically sets `pythonpath = .` and prints line-by-line `--cov=src` coverage.)
3. **Run Reproducible Benchmarks:**
   ```bash
   make bench
   ```
4. **Fail-Closed Security Invariant:** Never bypass `HumanControlGovernanceGuard` (`approved=False` default + HMAC-SHA256 operator verification) or `PaninianConstraintVeto`.
