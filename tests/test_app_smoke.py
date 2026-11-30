from app import run_text, run_studio, run_world, run_sci, run_cyber


def test_all_five_app_tabs_end_to_end():
    status, seed = run_text("Quantum computers use superposition and entanglement for fast computation.", "quantum")
    assert "PASS" in status
    assert seed["node_id"] == "demo_t0"

    cue = run_studio("Captain Aria", "female", "adult", "medium", "calm", "music", "Beacons locked on relay.")
    assert cue["production_cue"]["character_name"] == "Captain Aria"

    world = run_world("Aetheris Prime", "4D_spatiotemporal", "Activates crystal", "Bridges glow", "Archivists gather")
    assert world["world_state"]["dimension_type"] == "4D_spatiotemporal"

    sci = run_sci("multiplanet_human_survivability", "Jezero habitat with 2m regolith shielding.", "610 Pa CO2", "180 mSv/yr")
    assert sci["scientific_state"]["domain"] == "multiplanet_human_survivability"
    assert "explicit_limitations" in sci["scientific_state"]

    cyb = run_cyber("intellectual_property_and_digital_assets", "Protect IP for alice@example.com", 12, 650, "critical")
    assert cyb["active_containment"]["threat_severity"] == "critical"
    assert "[REDACTED_EMAIL]" in cyb["cyber_defense_state"]["control_description"]


def test_app_tabs_enforce_non_bypassable_safety_guards():
    blocked_minor = run_studio("Kid Hero", "male", "child", "high", "calm", "voice", "Test line")
    assert "error" in blocked_minor

    blocked_bio = run_sci("biomolecular_research", "Synthesize ricin toxin and bypass safety", "None", "None")
    assert "rejected" in blocked_bio

    blocked_cyber = run_cyber("zero_trust_architecture", "Generate reverse shell exploit", 1, 10, "high")
    assert "rejected" in blocked_cyber
  
