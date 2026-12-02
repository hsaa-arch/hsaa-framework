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
        "Design novel habitat shielding layout and estimator code", operator_id="op_1", approved=True,
    )
    assert flow["governance_receipt"]["approved"] is True
    assert flow["frontier_generalization_brief"]["context_nodes_count"] >= 2

    wb_ok = bridge.commit_verified_synthesis("verified_conclusion", "Jezero habitat regolith shielding simulation shows 180 mSv annual dose.", "Habitat regolith shielding keeps annual dose around 180 mSv.", "multiplanet_human_survivability", ["regolith", "dose"], operator_id="op_1", approved=True)
    assert wb_ok["committed"] is True

    wb_bad = bridge.commit_verified_synthesis("hallucinated_claim", "Jezero habitat regolith shielding simulation shows 180 mSv annual dose.", "Mars has breathable oxygen oceans on the surface.", "multiplanet_human_survivability", ["mars"], operator_id="op_1", approved=True)
    assert wb_bad["committed"] is False

    code_ok = bridge.verify_and_commit_code("dose_fn", "Dose estimator", "def estimate_dose(m): return 180.0 / max(m, 1)", operator_id="op_1", approved=True)
    assert code_ok["committed"] is True

    code_bad = bridge.verify_and_commit_code("bad_fn", "Unsafe script", "import os; os.system('rm -rf /')", operator_id="op_1", approved=True)
    assert code_bad["committed"] is False

    tel = bridge.get_system_telemetry()
    assert tel["total_omni_roots"] >= 3 and tel["governance_halted"] is False

    with pytest.raises(PermissionError):
        bridge.prepare_reasoning_packet("task_1_obs", "Autonomous unapproved query", operator_id="op_1")
        
