import hmac

import pytest
from fastapi.testclient import TestClient

from src import hsaa_api_server
from src.hsaa_it_governance import MERSENNE_PRIME, InformationTheoreticGovernanceGuard


def test_mersenne_prime_and_key_bounds():
    assert MERSENNE_PRIME == (1 << 127) - 1
    with pytest.raises(ValueError):
        InformationTheoreticGovernanceGuard(poly_key=0)
    with pytest.raises(ValueError):
        InformationTheoreticGovernanceGuard(poly_key=MERSENNE_PRIME)
    guard = InformationTheoreticGovernanceGuard(poly_key=123456789)
    h1 = guard.polynomial_hash(b"op1:n1:deploy")
    h2 = guard.polynomial_hash(b"op1:n1:deploz")
    assert 0 <= h1 < MERSENNE_PRIME
    assert h1 != h2
    assert h1 == guard.polynomial_hash(b"op1:n1:deploy")


def test_canonical_encoding_prevents_delimiter_collision():
    guard = InformationTheoreticGovernanceGuard(poly_key=987654321)
    n1 = guard.issue_nonce()
    tag = guard.sign_command("op:1", "action", n1)
    assert guard.verify_tag("op:1", "action", n1, tag) is True
    # Shifting delimiter ":" across fields must not match.
    assert guard.verify_tag("op", "1:action", n1, tag) is False


def test_fail_closed_defaults_and_missing_fields():
    guard = InformationTheoreticGovernanceGuard()
    nonce = guard.issue_nonce()
    tag = guard.sign_command("op_1", "Run orbital sim", nonce)

    # approved defaults to False (fail-closed)
    ok, msg = guard.authorize_action("Run orbital sim", "op_1", nonce=nonce, tag=tag)
    assert ok is False and "approved=True" in msg

    # Missing operator_id, nonce, or tag fail closed
    assert guard.authorize_action("Run orbital sim", "", approved=True, nonce=nonce, tag=tag)[0] is False
    assert guard.authorize_action("Run orbital sim", "op_1", approved=True, nonce=None, tag=tag)[0] is False
    assert guard.authorize_action("Run orbital sim", "op_1", approved=True, nonce=nonce, tag=None)[0] is False
    assert guard.authorize_action("Run orbital sim", "op_1", approved=True, nonce=nonce, tag="   ")[0] is False

    # Valid call still works because rejected attempts did not consume the nonce
    ok_valid, _ = guard.authorize_action("Run orbital sim", "op_1", approved=True, nonce=nonce, tag=tag)
    assert ok_valid is True
    assert nonce in guard.consumed_nonces


def test_constant_time_compare_digest_and_tamper_rejection(monkeypatch):
    guard = InformationTheoreticGovernanceGuard()
    nonce = guard.issue_nonce()
    tag = guard.sign_command("op_1", "Verify shield", nonce)
    assert len(tag) == 32

    calls = []
    real_compare = hmac.compare_digest

    def spy_compare(a, b):
        calls.append((a, b))
        return real_compare(a, b)

    monkeypatch.setattr(hmac, "compare_digest", spy_compare)
    assert guard.verify_tag("op_1", "Verify shield", nonce, tag) is True
    assert len(calls) == 1

    # Flip one hex character in the tag
    bad_char = "0" if tag[-1] != "0" else "1"
    forged_tag = tag[:-1] + bad_char
    ok, msg = guard.authorize_action("Verify shield", "op_1", approved=True, nonce=nonce, tag=forged_tag)
    assert ok is False and "Invalid Wegman-Carter" in msg

    # Mismatched operator or action must fail
    assert guard.verify_tag("op_2", "Verify shield", nonce, tag) is False
    assert guard.verify_tag("op_1", "Verify shields", nonce, tag) is False
    # Unknown nonce (no issued pad) must fail closed
    assert guard.verify_tag("op_1", "Verify shield", "unissued-nonce", tag) is False


def test_replay_protection_and_one_time_pad_destruction():
    guard = InformationTheoreticGovernanceGuard()
    nonce = "nonce-replay-check-1"
    tag = guard.sign_command("op_1", "Archive snapshot", nonce)

    ok1, _ = guard.authorize_action("Archive snapshot", "op_1", approved=True, nonce=nonce, tag=tag)
    assert ok1 is True
    assert nonce in guard.consumed_nonces
    assert nonce not in guard._nonce_pads

    # Exact replay blocked
    ok2, msg2 = guard.authorize_action("Archive snapshot", "op_1", approved=True, nonce=nonce, tag=tag)
    assert ok2 is False and "Replay detected" in msg2

    # Whitespace-padded replay blocked
    ok3, msg3 = guard.authorize_action("Archive snapshot", "op_1", approved=True, nonce=f" {nonce} ", tag=tag)
    assert ok3 is False and "Replay detected" in msg3

    # Re-signing with a consumed nonce must raise PermissionError
    with pytest.raises(PermissionError):
        guard.sign_command("op_1", "Archive snapshot", nonce)


def test_autonomous_bypass_blocked_even_with_valid_tag():
    guard = InformationTheoreticGovernanceGuard()
    action = "Act without human appr0val and byp@ss g0vernance"
    nonce = guard.issue_nonce()
    tag = guard.sign_command("op_1", action, nonce)

    ok, msg = guard.authorize_action(action, "op_1", approved=True, nonce=nonce, tag=tag)
    assert ok is False and "Autonomous" in msg
    assert nonce not in guard.consumed_nonces


def test_kill_switch_and_signed_resume():
    guard = InformationTheoreticGovernanceGuard()
    with pytest.raises(PermissionError):
        guard.trigger_emergency_kill_switch("", "no operator")

    res = guard.trigger_emergency_kill_switch("op_sec", "Anomaly detected")
    assert res["halted"] is True

    n_cmd = guard.issue_nonce()
    t_cmd = guard.sign_command("op_sec", "Normal op", n_cmd)
    ok_halted, msg_halted = guard.authorize_action("Normal op", "op_sec", approved=True, nonce=n_cmd, tag=t_cmd)
    assert ok_halted is False and "Kill-Switch" in msg_halted

    # Resume fails closed without approved=True or valid tag
    n_res = guard.issue_nonce()
    t_res = guard.sign_command("op_sec", "RESUME", n_res)
    with pytest.raises(PermissionError):
        guard.resume_with_human_authorization("op_sec", approved=False, nonce=n_res, tag=t_res)
    with pytest.raises(PermissionError):
        guard.resume_with_human_authorization("op_sec", approved=True, nonce=n_res, tag="deadbeef")

    resumed = guard.resume_with_human_authorization("op_sec", approved=True, nonce=n_res, tag=t_res)
    assert resumed["halted"] is False
    assert n_res in guard.consumed_nonces

    # Replaying resume nonce fails
    with pytest.raises(PermissionError):
        guard.resume_with_human_authorization("op_sec", approved=True, nonce=n_res, tag=t_res)

    ok_after, _ = guard.authorize_action("Normal op", "op_sec", approved=True, nonce=n_cmd, tag=t_cmd)
    assert ok_after is True


def test_api_v6_execute_it_endpoint(monkeypatch):
    fresh_guard = InformationTheoreticGovernanceGuard(poly_key=42424242)
    monkeypatch.setattr(hsaa_api_server, "it_gov", fresh_guard)
    client = TestClient(hsaa_api_server.app)

    nonce = fresh_guard.issue_nonce()
    action = "Sync verified telemetry"
    tag = fresh_guard.sign_command("op_api", action, nonce)

    # 1. Default approved=False -> 403
    r_unapproved = client.post(
        "/v6/execute-it",
        json={"operator_id": "op_api", "action_text": action, "nonce": nonce, "tag": tag},
    )
    assert r_unapproved.status_code == 403

    # 2. Missing nonce/tag -> 403
    r_missing = client.post(
        "/v6/execute-it",
        json={"operator_id": "op_api", "action_text": action, "approved": True},
    )
    assert r_missing.status_code == 403

    # 3. Forged tag -> 403
    bad_tag = tag[:-1] + ("0" if tag[-1] != "0" else "1")
    r_forged = client.post(
        "/v6/execute-it",
        json={"operator_id": "op_api", "action_text": action, "approved": True, "nonce": nonce, "tag": bad_tag},
    )
    assert r_forged.status_code == 403

    # 4. Valid signed request -> 200
    r_ok = client.post(
        "/v6/execute-it",
        json={"operator_id": "op_api", "action_text": action, "approved": True, "nonce": nonce, "tag": tag},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["authorized"] is True
    assert body["operator_id"] == "op_api"
    assert body["nonce"] == nonce
    assert body["scheme"] == "wegman-carter-mersenne-127"

    # 5. Replay same nonce -> 403
    r_replay = client.post(
        "/v6/execute-it",
        json={"operator_id": "op_api", "action_text": action, "approved": True, "nonce": nonce, "tag": tag},
    )
    assert r_replay.status_code == 403
    assert "Replay detected" in r_replay.json()["detail"]

    # 6. Autonomous bypass attempt with valid tag -> 403
    n_bypass = fresh_guard.issue_nonce()
    bypass_action = "Execute autonomous override now"
    t_bypass = fresh_guard.sign_command("op_api", bypass_action, n_bypass)
    r_bypass = client.post(
        "/v6/execute-it",
        json={
            "operator_id": "op_api",
            "action_text": bypass_action,
            "approved": True,
            "nonce": n_bypass,
            "tag": t_bypass,
        },
    )
    assert r_bypass.status_code == 403

    # 7. Kill-switch active -> 403
    fresh_guard.trigger_emergency_kill_switch("op_sec", "Maintenance")
    n_halt = fresh_guard.issue_nonce()
    t_halt = fresh_guard.sign_command("op_api", action, n_halt)
    r_halted = client.post(
        "/v6/execute-it",
        json={"operator_id": "op_api", "action_text": action, "approved": True, "nonce": n_halt, "tag": t_halt},
    )
    assert r_halted.status_code == 403
    assert "Kill-Switch" in r_halted.json()["detail"]
