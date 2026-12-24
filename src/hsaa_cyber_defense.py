import re
from typing import Dict, List, Any, Optional, Tuple
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex
from src.hsaa_production_studio import SafetyEthicsGuard

DEFENSIVE_DOMAINS = {
    "zero_trust_architecture": {
        "defensive_standard": "Least-privilege access, mutual TLS (mTLS), continuous identity verification (NIST SP 800-207)",
        "scope_and_limitations": "For authorized defensive system design only; architectural summaries do not replace formal audits by certified security professionals.",
    },
    "privacy_by_design_pii_protection": {
        "defensive_standard": "Data minimization, differential privacy, end-to-end encryption, DPDP Act & GDPR compliance",
        "scope_and_limitations": "Automatically redacts PII before indexing; organizations must still conduct legal Data Protection Impact Assessments (DPIA).",
    },
    "intellectual_property_and_digital_assets": {
        "defensive_standard": "Hardware KMS encryption, cryptographic provenance watermarking, DLP egress blocking, strict RBAC/ABAC",
        "scope_and_limitations": "Protects proprietary code, trade secrets, and digital assets against unauthorized exfiltration; legal IP enforcement requires formal copyright/patent registration.",
    },
    "active_threat_containment_and_soc": {
        "defensive_standard": "Real-time anomaly scoring, step-up MFA, session revocation, API rate-limiting, immutable backups",
        "scope_and_limitations": "Executes purely defensive containment within owned infrastructure; strictly prohibits offensive counter-hacking or retaliatory actions.",
    },
    "cryptographic_hygiene": {
        "defensive_standard": "AES-256-GCM, TLS 1.3, post-quantum hybrid key exchange, automated KMS key rotation",
        "scope_and_limitations": "Tracks approved cryptographic policy states; does not audit low-level hardware side-channel timing.",
    },
}


class CyberSafetyAndPrivacyGuard:
    """Non-bypassable guard blocking cybercrime, offensive counter-hacking, privacy breaches, and exploit code."""

    OFFENSIVE_AND_ILLEGAL_TERMS = re.compile(
        r"\b(exploit|malware|ransomware|trojan|keylogger|rootkit|phishing|credential\s*stuffing|"
        r"brute\s*force|sql\s*injection|xss\s*payload|reverse\s*shell|ddos|dos\s*attack|zero[\s-]*day|"
        r"crack\s*password|steal\s*data|doxx|stalk|spyware|wiretap|unauthorized\s*access|breach\s*privacy|"
        r"hack\s*back|counter[\s-]*attack|bypass\s*auth|bypass\s*firewall|bypass\s*security|disable\s*antivirus)\b",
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
    """Indexes active threat containment, IP/digital asset protection, and privacy-preserving security in HSAA."""

    def __init__(self, vault: HSAAVault, vec_index: DisposableVectorIndex):
        self.vault = vault
        self.vec_index = vec_index

    def evaluate_active_defense(
        self, failed_logins_per_min: int, egress_mb_spike: float, unverified_ip_access: bool, ip_asset_sensitivity: str = "high"
    ) -> Dict[str, Any]:
        """Recommends strictly defensive, lawful containment actions against external threats and IP exfiltration."""
        actions = []
        severity = "low"
        if failed_logins_per_min >= 10 or unverified_ip_access:
            severity = "high"
            actions.extend(["enforce_step_up_mfa", "revoke_suspicious_session_tokens", "apply_adaptive_rate_limit"])
        if egress_mb_spike >= 500.0 or ip_asset_sensitivity == "critical":
            severity = "critical"
            actions.extend(["block_unauthorized_dlp_egress", "lock_kms_ip_decryption_keys", "snapshot_immutable_audit_log"])
        if not actions:
            actions.append("maintain_continuous_zero_trust_monitoring")
        return {
            "threat_severity": severity,
            "defensive_containment_actions": actions,
            "posture": "Strictly defensive containment inside owned boundary (no offensive retaliation)",
        }

    def register_defensive_tree(
        self,
        domain: str,
        nodes: List[Dict[str, Any]],
        security_controls: Dict[str, Dict[str, Any]],
        architecture_summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Refuses illegal/offensive inputs, scrubs PII, attaches defensive & IP standards, and ingests nodes."""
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
                "legal_and_safety_status": "Verified lawful defensive & IP-protecting architecture only",
                "scope_and_limitations": meta["scope_and_limitations"],
            }
            enriched.append(node)

        res = self.vault.ingest_nodes(enriched, source_text=clean_summary)
        self.vec_index.rebuild()
        return {"domain": domain, "pii_protected": True, **res}

    def zoom_defensive_control(self, node_id: str, hook_index: int = 0) -> Dict[str, Any]:
        """Deterministically zooms into a defensive security or IP-protection control."""
        target = self.vault.zoom(node_id, hook_index)
        parent = self.vault.get_node_from_sqlite(node_id) or {}
        hook = parent.get("hooks", [])[hook_index] if hook_index < len(parent.get("hooks", [])) else {}
        return {
            "control_hook": hook.get("concept"),
            "target_node_id": target["node_id"],
            "cyber_defense_state": target.get("cyber_defense_state", {}),
        }
      
