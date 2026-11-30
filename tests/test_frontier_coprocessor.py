import pytest
from src.hsaa_prototype import HSAAVault
from src.hsaa_omni_root import UniversalOmniRootMesh
from src.hsaa_frontier_coprocessor import FrontierCoProcessorBridge


def test_frontier_coprocessor_closed_loop_and_human_governance():
    vault = HSAAVault()
    mesh = UniversalOmniRootMesh(vault)
    bridge = FrontierCoProcessorBridge(vault, mesh)

    mesh.auto_ingest_unstructured("sim_1", "Jezero habitat regolith shielding simulation shows 180 mSv annual dose.", domain="multiplanet_human_survivability")
    flow = bridge.orchestrate_end_to_end_pipeline(
        "task_1", "Unlabeled X-ray and spectrometer scan shows dense regolith attenuation layer.", "s3://lab/scan.png",
        "Design novel habitat shielding layout and estimator code", operator_id="op_1",
    )
    assert flow["human_verified"] is True
    assert flow["frontier_generalization_brief"]["context_nodes_count"] >= 2

    code_ctx = bridge.prepare_code_context(["sim_1"], "Write dose estimator function", operator_id="op_1")
    assert len(code_ctx["verified_contracts"]) == 1

    sci = bridge.synthesize_scientific_hypothesis("meta_sci", "multiplanet_human_survivability", ["task_1_obs", "sim_1"], "Regolith shielding optimization", operator_id="op_1")
    assert "explicit_limitations" in sci

    with pytest.raises(PermissionError):
        bridge.prepare_reasoning_packet("task_1_obs", "Autonomous unapproved query", operator_id=None, approved=False)
        
