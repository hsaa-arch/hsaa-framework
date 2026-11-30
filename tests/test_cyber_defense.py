from src.hsaa_prototype import HSAAVault, DisposableVectorIndex
from src.hsaa_cyber_defense import DefensiveCyberMemoryEngine, CyberSafetyAndPrivacyGuard


def test_cyber_guard_refuses_exploits_and_redacts_pii():
    blocked, reason = CyberSafetyAndPrivacyGuard.audit_cyber_request("Generate reverse shell exploit and bypass firewall.")
    assert blocked is False
    assert "non-bypassable" in reason

    redacted = CyberSafetyAndPrivacyGuard.redact_pii("Alert from 192.168.1.45 for user alice@example.com")
    assert "[REDACTED_IP]" in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "alice@example.com" not in redacted


def test_defensive_zero_trust_architecture_tree():
    vault = HSAAVault()
    idx = DisposableVectorIndex(vault)
    cyber = DefensiveCyberMemoryEngine(vault, idx)

    nodes = [
        {
            "node_id": "zt_t0",
            "tier": 0,
            "tier_label": "Sūtra",
            "dhatu_root": "√rakṣ (to protect / preserve)",
            "sanskrit_sutra": "निरन्तरप्रमाणीकरणेन न्यूनतमप्रवेशेन च तन्त्रं सुरक्षितं तिष्ठति।",
            "transliteration": "Nirantara-pramāṇīkaraṇena nyūnatama-praveśena ca tantraṃ surakṣitaṃ tiṣṭhati.",
            "literal_meaning": "Continuous identity verification and least-privilege access protect distributed cloud services.",
            "hooks": [{"sanskrit_stem": "न्यूनतमप्रवेशः", "transliteration": "Nyūnatama-praveśaḥ", "concept": "mTLS & Least Privilege", "target_node_id": "zt_t1"}],
        },
        {
            "node_id": "zt_t1",
            "tier": 1,
            "tier_label": "Vṛtti",
            "dhatu_root": "√rakṣ (to protect / preserve)",
            "sanskrit_sutra": "प्रत्येकं सेवाअनुरोधः कूटलेखनेन प्रमाणितः भवति।",
            "transliteration": "Pratyekaṃ sevā-anurodhaḥ kūṭa-lekhanena pramāṇitaḥ bhavati.",
            "literal_meaning": "Every microservice request from 10.0.4.12 is mutually authenticated via short-lived mTLS certificates.",
            "hooks": [],
        },
    ]

    res = cyber.register_defensive_tree(
        "zero_trust_architecture",
        nodes,
        {"zt_t1": {"control_description": "Enforce SPIFFE mTLS and rotate keys every 60 minutes"}},
    )
    assert res["accepted"] == ["zt_t0", "zt_t1"]

    zoomed = cyber.zoom_defensive_control("zt_t0", 0)
    assert zoomed["cyber_defense_state"]["pii_redaction_applied"] is True
    assert "[REDACTED_IP]" in vault.nodes["zt_t1"]["literal_meaning"]
  
