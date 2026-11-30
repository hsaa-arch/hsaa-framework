import pytest
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex
from src.hsaa_multimodal import MultimodalMediaAdapter
from src.hsaa_production_studio import ProductionStudioDirector, SafetyEthicsGuard
from src.hsaa_world_engine import MultiDimensionalWorldEngine


def test_safety_ethics_guard_blocks_minors_and_harmful_terms():
    ok, _ = SafetyEthicsGuard.check_text("Adult astronaut Captain Aria speaks calmly in orbital station.")
    assert ok is True

    bad_minor, reason = SafetyEthicsGuard.check_text("A child character runs through the forest.")
    assert bad_minor is False
    assert "SafetyEthicsGuard" in reason

    vault = HSAAVault()
    studio = ProductionStudioDirector(vault, DisposableVectorIndex(vault))
    with pytest.raises(ValueError):
        studio.register_character("c_bad", "Youngster", "male", "child", "high", "Hero")


def test_production_studio_and_audio_categories():
    vault = HSAAVault()
    idx = DisposableVectorIndex(vault)
    studio = ProductionStudioDirector(vault, idx)
    media = MultimodalMediaAdapter(vault, idx)

    studio.register_character("aria", "Captain Aria", "female", "adult", "medium", "Navigator")
    nodes = [
        {
            "node_id": "s_t0",
            "tier": 0,
            "tier_label": "Sūtra",
            "dhatu_root": "√kṛ (to do / transform)",
            "sanskrit_sutra": "नाट्यदृश्यस्य मुख्यभावः संक्षिप्तसूत्रेण निबद्धः।",
            "transliteration": "Nāṭya-dṛśyasya mukhya-bhāvaḥ saṃkṣipta-sūtreṇa nibaddhaḥ.",
            "literal_meaning": "Orbital relay navigation scene beat.",
            "hooks": [{"sanskrit_stem": "संवादः", "transliteration": "Saṃvādaḥ", "concept": "Dialogue", "target_node_id": "s_t1"}],
        },
        {
            "node_id": "s_t1",
            "tier": 1,
            "tier_label": "Vṛtti",
            "dhatu_root": "√kṛ (to do / transform)",
            "sanskrit_sutra": "पात्रस्य स्वरः भावः च स्पष्टतया निर्दिष्टः।",
            "transliteration": "Pātrasya svaraḥ bhāvaḥ ca spaṣṭatayā nirdiṣṭaḥ.",
            "literal_meaning": "Beacons locked onto orbital relay.",
            "hooks": [],
        },
    ]
    res = studio.direct_scene_tree(
        "s3://studio/ep1.mp4",
        nodes,
        {"s_t1": {"character_id": "aria", "emotion": "calm", "pitch": "medium", "background_audio": "music"}},
    )
    assert res["accepted"] == ["s_t0", "s_t1"]
    cue = studio.get_performance_cue("s_t0", 0)
    assert cue["production_cue"]["character_name"] == "Captain Aria"
    assert cue["production_cue"]["emotion"] == "calm"

    aud = media.register_audio_tree(
        "s3://studio/stems.wav",
        [nodes[0]],
        {"s_t0": {"sound_category": "instrument_sound", "start_sec": 5.0, "end_sec": 22.0}},
    )
    assert aud["accepted"] == ["s_t0"]


def test_multidimensional_world_action_reaction():
    vault = HSAAVault()
    idx = DisposableVectorIndex(vault)
    world = MultiDimensionalWorldEngine(vault, idx)
    world.define_world("w1", "Aetheris Prime", "4D_spatiotemporal", "Harmonic gravity", "Spatial chimes")

    nodes = [
        {
            "node_id": "w_t0",
            "tier": 0,
            "tier_label": "Sūtra",
            "dhatu_root": "√sthā (to exist / stand)",
            "sanskrit_sutra": "बहुआयामीयलोके कर्मणः प्रतिक्रिया तत्कालं जायते।",
            "transliteration": "Bahu-āyāmīya-loke karmaṇaḥ pratikriyā tatkālaṃ jāyate.",
            "literal_meaning": "Crystal activation triggers valley bridge illumination.",
            "hooks": [{"sanskrit_stem": "प्रतिक्रिया", "transliteration": "Pratikriyā", "concept": "Reaction", "target_node_id": "w_t1"}],
        },
        {
            "node_id": "w_t1",
            "tier": 1,
            "tier_label": "Vṛtti",
            "dhatu_root": "√sthā (to exist / stand)",
            "sanskrit_sutra": "वातावरणं जनाः च कर्मणः अनुसारं परिवर्तन्ते।",
            "transliteration": "Vātāvaraṇaṃ janāḥ ca karmaṇaḥ anusāraṃ parivartante.",
            "literal_meaning": "Gravity waves stabilize and crystalline bridges illuminate.",
            "hooks": [],
        },
    ]
    res = world.simulate_action_reaction_tree(
        "w1",
        nodes,
        {"w_t1": {"character_action": "Activate crystal", "environment_reaction": "Bridges illuminate", "npc_crowd_reaction": "Archivists gather"}},
    )
    assert res["accepted"] == ["w_t0", "w_t1"]
    zoomed = world.zoom_world_reaction("w_t0", 0)
    assert zoomed["world_state"]["dimension_type"] == "4D_spatiotemporal"
    assert zoomed["world_state"]["surrounding_response"]["environment_reaction"] == "Bridges illuminate"
  
