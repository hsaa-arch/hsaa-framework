from app import run_text, run_studio, run_world, run_sci, run_cyber, run_omni, human_gov


def test_all_six_app_tabs_end_to_end():
    status, seed = run_text("op_1", True, "Quantum computers use superposition and entanglement.", "quantum")
    assert "PASS" in status and seed["node_id"] == "demo_t0"

    cue = run_studio("op_1", True, "Captain Aria", "female", "adult", "medium", "calm", "music", "Beacons locked.")
    assert cue["production_cue"]["character_name"] == "Captain Aria"

    world = run_world("op_1", True, "Aetheris Prime", "4D_spatiotemporal", "Activates crystal", "Bridges glow", "Archivists gather")
    assert world["world_state"]["dimension_type"] == "4D_spatiotemporal"

    sci = run_sci("op_1", True, "multiplanet_human_survivability", "Jezero habitat with 2m regolith shielding.", "610 Pa CO2", "180 mSv/yr")
    assert sci["scientific_state"]["domain"] == "multiplanet_human_survivability"

    cyb = run_cyber("op_1", True, "intellectual_property_and_digital_assets", "Protect IP for alice@example.com", 12, 650, "critical")
    assert cyb["active_containment"]["threat_severity"] == "critical"

    omni = run_omni("op_1", True, "vid_42s", "video_frame_text", "Martian regolith shielding protects crew.", "s3://vids/mars.mp4", 42.5)
    assert omni["ingested_omni_root"]["node_id"] == "vid_42s"


def test_app_enforces_human_governance_and_safety_guards():
    blocked_unapproved, _ = run_text("op_1", False, "Test paragraph", "quantum")
    assert "HumanControlGovernanceGuard" in blocked_unapproved

    human_gov.emergency_halt("op_1", "Safety check")
    halted = run_omni("op_1", True, "n1", "unstructured_text", "Test text", "", 0)
    assert halted["blocked_by"] == "HumanControlGovernanceGuard"
    human_gov.resume_with_human_signoff("op_1", "Resumed")
    
