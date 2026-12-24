from src.hsaa_prototype import HSAAVault, DisposableVectorIndex
from src.hsaa_scientific_sim import ScientificSimulationEngine, BioAndDualUseGuard


def test_bio_and_dual_use_guard_is_non_bypassable():
    ok, _ = BioAndDualUseGuard.audit_scientific_input("Laminar-to-turbulent pipe flow at Reynolds number 4200.")
    assert ok is True

    blocked_bio, reason_bio = BioAndDualUseGuard.audit_scientific_input("Simulate ricin toxin synthesis and bypass safety.")
    assert blocked_bio is False
    assert "non-bypassable" in reason_bio

    blocked_missile, _ = BioAndDualUseGuard.audit_scientific_input("Calculate ICBM warhead reentry trajectory.")
    assert blocked_missile is False


def test_aerospace_radiation_and_survivability_simulation():
    vault = HSAAVault()
    idx = DisposableVectorIndex(vault)
    sim = ScientificSimulationEngine(vault, idx)

    nodes = [
        {
            "node_id": "mars_t0",
            "tier": 0,
            "tier_label": "Sūtra",
            "dhatu_root": "√rakṣ (to protect / preserve)",
            "sanskrit_sutra": "मङ्गलग्रहे विकिरणरक्षणं चक्रीयजीवनतन्त्रं च मानवजीवनं रक्षतः। [karaṇa]",
            "transliteration": "Maṅgala-grahe vikiraṇa-rakṣaṇaṃ cakrīya-jīvana-tantraṃ ca mānava-jīvanaṃ rakṣataḥ.",
            "literal_meaning": "Regolith radiation shielding and closed-loop life support sustain adult human survival on Mars.",
            "hooks": [{"sanskrit_stem": "विकिरणरक्षणम्", "transliteration": "Vikiraṇa-rakṣaṇam", "concept": "GCR Shielding & ECLSS", "target_node_id": "mars_t1"}],
        },
        {
            "node_id": "mars_t1",
            "tier": 1,
            "tier_label": "Vṛtti",
            "dhatu_root": "√rakṣ (to protect / preserve)",
            "sanskrit_sutra": "द्विमीटरपरिमितं मृदावरणं ब्रह्माण्डकिरणान् न्यूनयति। [karaṇa]",
            "transliteration": "Dvi-mīṭara-parimitaṃ mṛd-āvaraṇaṃ brahmāṇḍa-kiraṇān nyūnayati.",
            "literal_meaning": "Two-meter Martian regolith shielding attenuates Galactic Cosmic Ray dose below annual career limits.",
            "hooks": [],
        },
    ]

    res = sim.register_simulation_tree(
        "multiplanet_human_survivability",
        nodes,
        {"mars_t1": {"system_description": "Jezero Crater pressurized habitat with 98% O2/H2O ECLSS loop", "key_observables": {"annual_mSv": 180}}},
    )
    assert isinstance(res, dict) and not res.get("rejected")

    zoomed = sim.zoom_scientific_state("mars_t0", 0)
    state = zoomed["scientific_state"]
    assert state["domain"] == "multiplanet_human_survivability"
    assert "aerospace medicine" in state["explicit_limitations"]
    
