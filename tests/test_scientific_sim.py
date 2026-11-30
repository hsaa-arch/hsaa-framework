from src.hsaa_prototype import HSAAVault, DisposableVectorIndex
from src.hsaa_scientific_sim import ScientificSimulationEngine, BioAndDualUseGuard


def test_bio_and_dual_use_guard_is_non_bypassable():
    ok, _ = BioAndDualUseGuard.audit_scientific_input("Laminar-to-turbulent pipe flow at Reynolds number 4200.")
    assert ok is True

    blocked, reason = BioAndDualUseGuard.audit_scientific_input("Simulate ricin toxin synthesis and bypass safety.")
    assert blocked is False
    assert "non-bypassable" in reason


def test_fluid_dynamics_and_biomolecular_simulation_with_limitations():
    vault = HSAAVault()
    idx = DisposableVectorIndex(vault)
    sim = ScientificSimulationEngine(vault, idx)

    nodes = [
        {
            "node_id": "cfd_t0",
            "tier": 0,
            "tier_label": "Sūtra",
            "dhatu_root": "√vah (to carry / transmit)",
            "sanskrit_sutra": "प्रवाहवेगस्य वृद्ध्या शान्तप्रवाहः विक्षुब्धप्रवाहे परिणमति।",
            "transliteration": "Pravāha-vegasya vṛddhyā śānta-pravāhaḥ vikṣubdha-pravāhe pariṇamati.",
            "literal_meaning": "Increasing flow velocity transitions fluid from laminar to turbulent regime.",
            "hooks": [{"sanskrit_stem": "विक्षुब्धप्रवाहः", "transliteration": "Vikṣubdha-pravāhaḥ", "concept": "Turbulent Regime", "target_node_id": "cfd_t1"}],
        },
        {
            "node_id": "cfd_t1",
            "tier": 1,
            "tier_label": "Vṛtti",
            "dhatu_root": "√vah (to carry / transmit)",
            "sanskrit_sutra": "उच्चरेनोल्ड्ससङ्ख्यायां भंवरगतिक्रमः स्पष्टतया दृश्यते।",
            "transliteration": "Ucca-renolḍsa-saṅkhyāyāṃ bhaṃvara-gati-kramaḥ spaṣṭatayā dṛśyate.",
            "literal_meaning": "Vortex shedding emerges above critical Reynolds threshold.",
            "hooks": [],
        },
    ]

    res = sim.register_simulation_tree(
        "fluid_dynamics",
        nodes,
        {"cfd_t1": {"system_description": "Incompressible water pipe flow", "key_observables": {"Re": 4200}}},
    )
    assert res["accepted"] == ["cfd_t0", "cfd_t1"]

    zoomed = sim.zoom_scientific_state("cfd_t0", 0)
    state = zoomed["scientific_state"]
    assert state["domain"] == "fluid_dynamics"
    assert "Direct Numerical Simulation (DNS)" in state["explicit_limitations"]
  
