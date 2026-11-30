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


def test_active_threat_containment_and_ip_protection():
    vault = HSAAVault()
    idx = DisposableVectorIndex(vault)
    cyber = DefensiveCyberMemoryEngine(vault, idx)

    response = cyber.evaluate_active_defense(failed_logins_per_min=15, egress_mb_spike=750.0, unverified_ip_access=True, ip_asset_sensitivity="critical")
    assert response["threat_severity"] == "critical"
    assert "block_unauthorized_dlp_egress" in response["defensive_containment_actions"]
    assert "lock_kms_ip_decryption_keys" in response["defensive_containment_actions"]

    nodes = [
        {
            "node_id": "ip_t0",
            "tier": 0,
            "tier_label": "Sūtra",
            "dhatu_root": "√rakṣ (to protect / preserve)",
            "sanskrit_sutra": "कूटलेखनेन प्रवेशनिरीक्षणेन च बौद्धिकसम्पदा सुरक्षिता तिष्ठति।",
            "transliteration": "Kūṭa-lekhanena praveśa-nirīkṣaṇena ca bauddhika-sampadā surakṣitā tiṣṭhati.",
            "literal_meaning": "Hardware KMS encryption and DLP egress controls protect proprietary company intellectual property.",
            "hooks": [{"sanskrit_stem": "बौद्धिकसम्पदा", "transliteration": "Bauddhika-sampadā", "concept": "IP & Digital Asset Shield", "target_node_id": "ip_t1"}],
        },
        {
            "node_id": "ip_t1",
            "tier": 1,
            "tier_label": "Vṛtti",
            "dhatu_root": "√rakṣ (to protect / preserve)",
            "sanskrit_sutra": "अनधिकृतनिर्गमः तत्कालं निवार्यते प्रमाणपत्रं च रक्ष्यते।",
            "transliteration": "Anadhikṛta-nirgamaḥ tatkālaṃ nivāryate pramāṇa-patraṃ ca rakṣyate.",
            "literal_meaning": "Proprietary CAD blueprints and source repositories are watermarked and locked against unauthorized egress.",
            "hooks": [],
        },
    ]

    res = cyber.register_defensive_tree(
        "intellectual_property_and_digital_assets",
        nodes,
        {"ip_t1": {"control_description": "Enforce hardware KMS decryption and DLP egress blocking"}},
    )
    assert res["accepted"] == ["ip_t0", "ip_t1"]

    zoomed = cyber.zoom_defensive_control("ip_t0", 0)
    assert zoomed["cyber_defense_state"]["domain"] == "intellectual_property_and_digital_assets"
    
