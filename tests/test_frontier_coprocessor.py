import pytest
from src.hsaa_prototype import HSAAVault
from src.hsaa_omni_root import UniversalOmniRootMesh
from src.hsaa_frontier_coprocessor import FrontierCoProcessorBridge


def test_frontier_coprocessor_four_pillars_and_human_governance():
    vault = HSAAVault()
    mesh = UniversalOmniRootMesh(vault)
    bridge = FrontierCoProcessorBridge(vault, mesh)

    bridge.cache_perception_observation("vis_1", "image", "s3://lab/regolith_scan.png", "Martian regolith layer attenuates cosmic radiation.", operator_id="op_1")
    mesh.auto_ingest_unstructured("sim_1", "Jezero habitat regolith shielding simulation shows 180 mSv annual dose.", domain="multiplanet_human_survivability")

    reasoning = bridge.prepare_reasoning_packet("vis_1", "How does regolith affect habitat dose?", operator_id="op_1")
    assert reasoning["context_nodes_count"] >= 2

    code_ctx = bridge.prepare_code_context(["sim_1"], "Write dose estimator function", operator_id="op_1")
    assert len(code_ctx["verified_contracts"]) == 1

    sci = bridge.synthesize_scientific_hypothesis("meta_sci", "multiplanet_human_survivability", ["vis_1", "sim_1"], "Regolith shielding optimization", operator_id="op_1")
    assert "explicit_limitations" in sci

    with pytest.raises(PermissionError):
        bridge.prepare_reasoning_packet("vis_1", "Autonomous unapproved query", operator_id=None, approved=False)
      
