import app as hsaa_app


def test_studio_world_cyber_sci_and_omni_end_to_end():
    assert "blocked_by" in hsaa_app.run_studio("op_1", False, "Aria", "female", 28, "soprano", "calm", "human", "Hello")
    assert "blocked_by" in hsaa_app.run_world("op_1", False, "Aether", "3D", "orbit", "solar", "guide")
    assert "blocked_by" in hsaa_app.run_cyber("op_1", False, "zero_trust", "Rotate TLS", False, False, False)
    assert "blocked_by" in hsaa_app.run_omni("op_1", False, "n_1", "raw_text", "Thermal shield", "", 0.0)

    studio_res = hsaa_app.run_studio("op_1", True, "Aria", "female", "adult", "medium", "calm", "voice", "Welcome aboard.")
    assert isinstance(studio_res, dict) and not studio_res.get("rejected") and "error" not in studio_res

    studio_minor = hsaa_app.run_studio("op_1", True, "Kid", "female", "child", "high", "calm", "voice", "Unsafe scene")
    assert studio_minor.get("rejected") or "error" in studio_minor

    world_res = hsaa_app.run_world("op_1", True, "Aether", "4D_spatiotemporal", "stabilize orbit", "low gravity", "navigator")
    assert isinstance(world_res, dict) and not world_res.get("rejected") and "error" not in world_res

    sci_res = hsaa_app.run_sci("op_1", True, "rocket_propulsion_and_astrodynamics", "Hall thruster thermal plume", "Low Earth Orbit vacuum", "Specific impulse 1600s")
    assert isinstance(sci_res, dict) and not sci_res.get("rejected") and "error" not in sci_res

    cyber_res = hsaa_app.run_cyber("op_1", True, "zero_trust_architecture", "Enforce mTLS", False, False, False)
    assert isinstance(cyber_res, dict) and not cyber_res.get("rejected") and "error" not in cyber_res

    omni_res = hsaa_app.run_omni("op_1", True, "omni_1", "raw_text", "Thermal radiator shield telemetry", "", 0.0)
    assert "ingested_omni_root" in omni_res
    
