from fastapi.testclient import TestClient
from src.hsaa_api_server import app as fastapi_app
from app import run_paninian_veto_demo


def test_v6_api_and_gradio_smoke():
    client = TestClient(fastapi_app)
    r_block = client.post("/v6/execute", json={"instruction": "Test", "operator_id": "op_1"})
    assert r_block.status_code == 403

    demo_out = run_paninian_veto_demo("protect habitat with radiation shield")
    assert "False Positives Blocked" in demo_out
    
