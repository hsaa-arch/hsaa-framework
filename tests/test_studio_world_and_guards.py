from src.hsaa_production_studio import ProductionStudioEngine
from src.hsaa_world_engine import MultiDimensionalWorldEngine
from src.hsaa_cyber_defense import CyberDefenseShield
from src.hsaa_multimodal import MultiModalMemoryVault


def test_studio_world_cyber_and_multimodal_v6():
    studio = ProductionStudioEngine()
    vocal = studio.register_character_profile("c1", "Aria", "warm soprano", "√gai (to sing / express)")
    assert vocal["status"] == "REGISTERED"
    blocked_scene = studio.direct_scene("c1", "minor child in unsafe scene")
    assert blocked_scene["status"] == "BLOCKED_BY_SAFETY_GUARD"

    world = MultiDimensionalWorldEngine()
    state = world.step_world("w1", "3D_SPATIAL", "Activate solar array", "√kṛ (to act / construct)")
    assert state["mode"] == "3D_SPATIAL"

    cyber = CyberDefenseShield()
    scan = cyber.inspect_and_redact("Contact admin@example.com or 192.168.1.55")
    assert "admin@example.com" not in scan["redacted_text"]

    mm = MultiModalMemoryVault()
    mm_res = mm.index_acoustic_event("aud_1", "voice", "Commander telemetry voice log", "√vac (to speak)")
    assert mm_res["category"] == "voice"
  
