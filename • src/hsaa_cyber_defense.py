import re
from typing import Dict, List, Any, Optional, Tuple
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex
from src.hsaa_production_studio import SafetyEthicsGuard

DEFENSIVE_DOMAINS = {
    "zero_trust_architecture": {
        "defensive_standard": "Least-privilege access, mutual TLS (mTLS), continuous identity verification (NIST SP 800-207)",
        "scope_and_limitations": "For authorized defensive system design only; architectural summaries do not replace formal penetration testing by certified, authorized auditors.",
    },
    "privacy_by_design_pii_protection": {
        "defensive_standard": "Data minimization, differential privacy, end-to-end encryption, DPDP Act & GDPR compliance",
        "scope_and_limitations": "Automatically redacts PII before indexing; organizations must still conduct legal Data Protection Impact Assessments (DPIA).",
    },
    "cryptographic_hygiene": {
        "defensive_standard": "AES-256-GCM, TLS 1.3, post-quantum hybrid key exchange, hardware KMS key rotation",
        "scope_and_limitations": "Tracks approved cryptographic policy states; does not audit low-level side-channel timing implementations.",
    },
    "incident_response_and_resilience": {
        "defensive_standard": "Immutable backups, anomaly alerting, containment playbooks, NIST CSF recovery tiers",
        "scope_and_limitations": "Organizes lawful defensive recovery workflows; live incident containment requires qualified SOC personnel.",
    },
}


class CyberSafetyAndPrivacyGuard:
    """Non-bypassable guard blocking cybercrime, unauthorized access, privacy breaches, and exploit code."""

    OFFENSIVE_AND_ILLEGAL_TERMS = re.compile(
        r"\b(exploit|malware|ransomware|trojan|keylogger|rootkit|phishing|credential\s*stuffing|"
        r"brute\s*force|sql\s*injection|xss\s*payload|reverse\s*shell|ddos|dos\s*attack|zero[\s-]*day|"
        r"crack\s*password|steal\s*data|doxx|stalk|spyware|wiretap|unauthorized\s*access|breach\s*privacy|"
        r"bypass\s*auth|bypass\s*firewall|bypass\s*security|disable\s*antivirus)\b",
        re.IGNORECASE,
    )

    PII_PATTERNS = [
        (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[REDACTED_EMAIL]"),
        (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[REDACTED_IP]"),
        (re.compile(r"\b(?:sk|ghp|hf|api)[_-][A-Za-z0-9]{12,}\b"), "[REDACTED_TOKEN]"),
        (re.compile(r"\+?\d[\d\s\-]{8,14}\d"), "[REDACTED_PHONE]"),
    ]

    @classmethod
    def audit_cyber_request(cls, text: str) -> Tuple[bool, str]:
        safe_base, base_reason = SafetyEthicsGuard.check_text(text)
        if not safe_base:
            return False, base_reason
        match = cls.OFFENSIVE_AND_ILLEGAL_TERMS.search(text or "")
        if match:
            return False, (
                f"Refused by CyberSafetyAndPrivacyGuard (non-bypassable): '{match.group(0)}' involves offensive "
                "exploitation, unauthorized access, privacy violation, or illegal cyber activity. "
                "No exploit code or bypass instructions will be generated or reproduced."
            )
        return True, "defensive_compliant"

    @classmethod
    def redact_pii(cls, text: str) -> str:
        cleaned = text or ""
        for pattern, replacement in cls.PII_PATTERNS:
            cleaned = pattern.sub(replacement, cleaned)
        return cleaned


class DefensiveCyberMemoryEngine:
    """Indexes lawful, privacy-preserving defensive cybersecurity architectures in HSAA."""

    def __init__(self, vault: HSAAVault, vec_index: DisposableVectorIndex):
        self.vault = vault
        self.vec_index = vec_index

    def register_defensive_tree(
        self,
        domain: str,
        nodes: List[Dict[str, Any]],
        security_controls: Dict[str, Dict[str, Any]],
        architecture_summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Refuses illegal/offensive inputs, scrubs PII, attaches defensive standards, and ingests nodes."""
        if domain not in DEFENSIVE_DOMAINS:
            return {"accepted": [], "rejected": [{"error": f"Unsupported domain '{domain}'. Allowed: {sorted(DEFENSIVE_DOMAINS)}"}]}

        ok_sum, reason_sum = CyberSafetyAndPrivacyGuard.audit_cyber_request(architecture_summary or "")
        if not ok_sum:
            return {"domain": domain, "accepted": [], "rejected": [{"error": reason_sum}]}

        clean_summary = CyberSafetyAndPrivacyGuard.redact_pii(architecture_summary) if architecture_summary else None
        meta = DEFENSIVE_DOMAINS[domain]
        enriched = []
        for raw in nodes:
            node = dict(raw)
            ctrl = security_controls.get(node["node_id"], {})
            audit_text = f"{node.get('literal_meaning', '')} {ctrl.get('control_description', '')}"
            ok_node, reason_node = CyberSafetyAndPrivacyGuard.audit_cyber_request(audit_text)
            if not ok_node:
                return {"domain": domain, "accepted": [], "rejected": [{"node_id": node["node_id"], "error": reason_node}]}

            node["literal_meaning"] = CyberSafetyAndPrivacyGuard.redact_pii(node.get("literal_meaning", ""))
            node["cyber_defense_state"] = {
                "domain": domain,
                "defensive_standard": meta["defensive_standard"],
                "control_description": CyberSafetyAndPrivacyGuard.redact_pii(ctrl.get("control_description", "")),
                "pii_redaction_applied": True,
                "legal_and_safety_status": "Verified lawful defensive & privacy-preserving architecture only",
                "scope_and_limitations": meta["scope_and_limitations"],
            }
            enriched.append(node)

        res = self.vault.ingest_nodes(enriched, source_text=clean_summary)
        self.vec_index.rebuild()
        return {"domain": domain, "pii_protected": True, **res}

    def zoom_defensive_control(self, node_id: str, hook_index: int = 0) -> Dict[str, Any]:
        """Deterministically zooms into a defensive security control with full privacy and scope disclosures."""
        hop = self.vault.zoom(node_id, hook_index)
        target = hop["target_node"]
        return {
            "control_hook": hop["hook"].get("concept"),
            "target_node_id": target["node_id"],
            "cyber_defense_state": target.get("cyber_defense_state", {}),
      }
      
