# Security Policy (`v6.0.0`)

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `v6.0.0` (`main`) | Yes |
| `< v6.0.0` | No |

## Core Security Invariants
* **Fail-Closed Execution:** `HumanControlGovernanceGuard`, `InformationTheoreticGovernanceGuard`, `POST /v6/execute`, and `POST /v6/execute-it` default to `approved=False` and require valid operator signatures (HMAC-SHA256 via `hmac.compare_digest` or single-use Wegman–Carter polynomial MAC over $\mathbb{F}_{2^{127}-1}$ with nonce replay protection and one-time pad destruction).
* **Symbolic Retrieval Guard:** `PaninianConstraintVeto` enforces `√dhātu` and `kāraka` alignment before Tier-0 vector matches expand into SQLite symbolic payloads.
* **Bounded RSI Constitutional Immutability:** `BoundedRecursiveSelfImprover` (`src/hsaa_rsi_optimizer.py`, `POST /v6/rsi-evolve`) locks `PaninianConstraintVeto`, `InformationTheoreticGovernanceGuard`, and fail-closed `approved=False` defaults behind read-only `MappingProxyType` invariants, attribute sealing, and runtime SHA-256 code-object fingerprinting. Candidates violating the **0% `PaninianConstraintVeto` false-positive invariant**, recall floor, or quantization fidelity floor are disqualified against reward hacking. Promotion to active config is blocked fail-closed unless accompanied by a valid, single-use `InformationTheoreticGovernanceGuard` operator signature (`approved=True`, `nonce`, `tag`).

## Reporting a Vulnerability
Please report security issues privately via **GitHub Security Advisories** (`https://github.com`) rather than opening a public issue.
