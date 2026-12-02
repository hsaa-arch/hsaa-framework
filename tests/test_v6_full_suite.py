from fastapi.testclient import TestClient
from src.hsaa_api_server import app as fastapi_app
from app import run_paninian_veto_demo


def test_v6_api_and_gradio_smoke():
    client = TestClient(fastapi_app)
    r_health = client.get("/health")
    assert r_health.status_code == 200 and r_health.json()["status"] == "ok"

    r_audit = client.get("/audit")
    assert r_audit.status_code == 200 and "canonical_dhatu_roots" in r_audit.json()

    demo_out = run_paninian_veto_demo("protect habitat with radiation shield")
    assert "False Positives Blocked" in demo_out
    
