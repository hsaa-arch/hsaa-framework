# Security Policy (`v6.0.0`)

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `v6.0.0` (`main`) | Yes |
| `< v6.0.0` | No |

## Core Security Invariants
* **Fail-Closed Execution:** `HumanControlGovernanceGuard` and `POST /v6/execute` default to `approved=False` and require valid HMAC-SHA256 operator signatures (`hmac.compare_digest`).
* **Symbolic Retrieval Guard:** `PaninianConstraintVeto` enforces `√dhātu` and `kāraka` alignment before Tier-0 vector matches expand into SQLite symbolic payloads.

## Reporting a Vulnerability
Please report security issues privately via **GitHub Security Advisories** (`https://github.com`) rather than opening a public issue.
