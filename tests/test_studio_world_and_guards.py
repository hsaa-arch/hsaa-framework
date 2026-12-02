import app as hsaa_app


def test_studio_world_cyber_sci_and_omni_end_to_end():
    # 1. Verify fail-closed governance blocks unapproved calls (approved=False)
    assert "blocked_by" in hsaa_app.run_studio("op_1", False, "Aria", "female", 28, "soprano", "calm", "human", "Hello world")
    assert "blocked_by" in hsaa_app.run_world("op_1", False, "Aether", "3D", "orbit", "solar", "guide")
    assert "blocked_by" in hsaa_app.run_cyber("op_1", False, "zero_trust", "Rotate TLS keys")
    assert "blocked_by" in hsaa_app.run_omni("op_1", False, "n_1", "raw_text", "Thermal radiator shield")

    # 2. Verify approved execution across Studio, World Engine, Scientific Sim, Cyber Defense, and OmniRoot
    studio_res = hsaa_app.run_studio("op_1", True, "Aria", "female", 28, "soprano", "calm", "human", "Welcome aboard the orbital station.")
    assert isinstance(studio_res, dict) and not studio_res.get("rejected")

    studio_minor_block = hsaa_app.run_studio("op_1", True, "Kid", "female", 12, "alto", "calm", "human", "Unsafe scenario")
    assert studio_minor_block.get("rejected") or "error" in studio_minor_block

    world_res = hsaa_app.run_world("op_1", True, "Aether", "3D", "stabilize orbit", "low gravity", "navigator")
    assert isinstance(world_res, dict) and not world_res.get("rejected")

    sci_res = hsaa_app.run_sci("op_1", True, "aerospace", "Hall thruster thermal plume")
    assert isinstance(sci_res, dict) and not sci_res.get("rejected")

    cyber_res = hsaa_app.run_cyber("op_1", True, "zero_trust", "Enforce mTLS across internal microservices")
    assert isinstance(cyber_res, dict) and not cyber_res.get("rejected")

    omni_res = hsaa_app.run_omni("op_1", True, "omni_1", "raw_text", "Thermal radiator shield telemetry")
    assert "ingested_omni_root" in omni_res
    
