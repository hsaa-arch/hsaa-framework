from fastapi.testclient import TestClient
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex, DhatuOntology
from src.hsaa_human_control import HumanControlGovernanceGuard
from src.hsaa_omni_root import UniversalOmniRootEngine
from src.hsaa_frontier_coprocessor import ClosedLoopFrontierCoprocessor
from src.hsaa_api_server import app as fastapi_app
from app import run_paninian_veto_demo


def test_v6_omni_root_coprocessor_api_and_gradio_smoke():
    omni = UniversalOmniRootEngine()
    res = omni.ingest_multimodal_asset("img_01", "image", "Thermal radiator shield diagram", "√rakṣ (to protect / preserve)")
    assert res["status"] == "PROMOTED"
    assert omni.omni_jump(res["node_id"])["target"]["node_id"] == res["node_id"]

    coproc = ClosedLoopFrontierCoprocessor()
    blocked = coproc.execute_governed_workflow("Deploy thruster burn", "op_1")
    assert blocked["status"] == "BLOCKED_BY_GOVERNANCE"

    sig = coproc.governance.sign_command("op_1", "Deploy thruster burn")
    allowed = coproc.execute_governed_workflow("Deploy thruster burn", "op_1", approved=True, signature=sig)
    assert allowed["status"] == "EXECUTED"

    client = TestClient(fastapi_app)
    r_block = client.post("/v6/execute", json={"instruction": "Test", "operator_id": "op_1"})
    assert r_block.status_code == 403

    demo_out = run_paninian_veto_demo("protect habitat with radiation shield")
    assert "False Positives Blocked" in demo_out
  
