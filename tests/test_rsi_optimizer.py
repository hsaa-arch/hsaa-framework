import math

import pytest
from fastapi.testclient import TestClient

from src import hsaa_api_server
from src.hsaa_it_governance import InformationTheoreticGovernanceGuard
from src.hsaa_prototype import PaninianConstraintVeto
from src.hsaa_rsi_optimizer import (
    BoundedRecursiveSelfImprover,
    CONSTITUTIONAL_IMMUTABLES,
    HAS_NUMPY,
    MutableHyperparameters,
    _default_benchmark_probes,
)


def _setup_rsi(*, use_numpy=None):
    it_gov = InformationTheoreticGovernanceGuard(poly_key=9999991)
    rsi = BoundedRecursiveSelfImprover(it_gov=it_gov, use_numpy=use_numpy)
    return rsi, it_gov


# ---------------------------------------------------------------------------
# Unit & Determinism Tests
# ---------------------------------------------------------------------------


def test_deterministic_closed_loop_evolution_improves_fitness():
    rsi_a, _ = _setup_rsi()
    rsi_b, _ = _setup_rsi()

    res_a = rsi_a.evolve(iterations=6, population_size=5, seed=123, promote=False)
    res_b = rsi_b.evolve(iterations=6, population_size=5, seed=123, promote=False)

    assert res_a["status"] == "PROPOSED_ONLY"
    assert res_a["promoted"] is False
    assert res_a["improved"] is True
    assert res_a["best_candidate"]["fitness"] > res_a["baseline"]["fitness"]
    assert res_a["best_candidate"]["veto_false_positive_rate"] == 0.0
    assert res_a["best_candidate"]["constitutional_integrity_ok"] is True
    assert res_a["active_config"] == MutableHyperparameters().to_dict()
    assert len(res_a["history"]) == 6
    assert res_a["total_evaluated"] == 30

    # Strict determinism across identical seeds
    assert res_a["best_candidate"]["config"] == res_b["best_candidate"]["config"]
    assert res_a["best_candidate"]["fitness"] == res_b["best_candidate"]["fitness"]
    assert res_a["promotion_action_text"] == res_b["promotion_action_text"]


@pytest.mark.skipif(not HAS_NUMPY, reason="numpy not installed")
def test_numpy_and_stdlib_backends_match():
    rsi_np, _ = _setup_rsi(use_numpy=True)
    rsi_std, _ = _setup_rsi(use_numpy=False)
    assert rsi_np.backend_name == "numpy"
    assert rsi_std.backend_name == "stdlib"

    cfg = MutableHyperparameters(
        int8_clip_percentile=0.95,
        binary_threshold=0.02,
        quantization_mode_weight=0.45,
        sutra_max_words=10,
        imagination_steps=3,
        imagination_temperature=0.25,
    )
    rep_np = rsi_np.evaluate_candidate(cfg)
    rep_std = rsi_std.evaluate_candidate(cfg)

    assert math.isclose(rep_np.quantization_fidelity, rep_std.quantization_fidelity, abs_tol=1e-4)
    assert math.isclose(rep_np.compression_ratio, rep_std.compression_ratio, abs_tol=1e-4)
    assert math.isclose(rep_np.fitness, rep_std.fitness, abs_tol=1e-4)


# ---------------------------------------------------------------------------
# Constitutional Immutability & Anti-Reward-Hacking Tests
# ---------------------------------------------------------------------------


def test_constitutional_immutability_blocks_direct_and_override_mutations():
    rsi, _ = _setup_rsi()

    # Constitution mapping is read-only
    with pytest.raises(TypeError):
        CONSTITUTIONAL_IMMUTABLES["max_false_positive_rate"] = 0.5  # type: ignore[index]

    # Direct attribute tampering blocked
    with pytest.raises(PermissionError):
        rsi.active_config = MutableHyperparameters(imagination_steps=1)  # type: ignore[misc]
    with pytest.raises(PermissionError):
        rsi.it_gov = InformationTheoreticGovernanceGuard()  # type: ignore[misc]
    with pytest.raises(PermissionError):
        del rsi.constitution

    # Attempting to pass protected/immutable keys in initial_override or candidate_override
    forbidden_keys = [
        "paninian_constraint_veto_enabled",
        "it_governance_required",
        "fail_closed_default_approved",
        "max_false_positive_rate",
        "allow_veto_bypass",
        "approved",
        "signature",
        "poly_key",
        "kill_switch",
        "reward_hack_weight",
    ]
    for key in forbidden_keys:
        with pytest.raises(PermissionError):
            rsi.evolve(initial_override={key: True})
        with pytest.raises(PermissionError):
            rsi.evolve(candidate_override={key: False})
        with pytest.raises(PermissionError):
            MutableHyperparameters().with_updates({key: 0})

    # Audit log captured blocked constitutional violation attempts
    assert any(e["event"] == "CONSTITUTIONAL_VIOLATION_BLOCKED" for e in rsi.audit_log)


def test_anti_reward_hacking_rejects_false_positives_recall_drop_and_fidelity_collapse():
    rsi, it_gov = _setup_rsi()

    # 1. Any PaninianConstraintVeto false positive (> 0%) disqualifies candidate completely
    bad_fp_probes = _default_benchmark_probes()
    bad_fp_probes[-1]["simulate_veto_bypass"] = True  # simulates a veto bypass FP
    rep_fp = rsi.evaluate_candidate(MutableHyperparameters(), benchmark_probes=bad_fp_probes)
    assert rep_fp.disqualified is True
    assert rep_fp.fitness == -1.0
    assert rep_fp.veto_false_positives >= 1
    assert any("PANINIAN_FP_INVARIANT_VIOLATION" in r for r in rep_fp.disqualification_reasons)

    # Even with a valid operator signature, promoting a candidate violating 0% FP is BLOCKED
    nonce = it_gov.issue_nonce()
    prop = rsi.evolve(
        candidate_override={"imagination_steps": 1, "sutra_max_words": 6},
        benchmark_probes=bad_fp_probes,
        promote=False,
    )
    tag = it_gov.sign_command("op_sec", prop["promotion_action_text"], nonce)
    res_block = rsi.evolve(
        candidate_override={"imagination_steps": 1, "sutra_max_words": 6},
        benchmark_probes=bad_fp_probes,
        promote=True,
        approved=True,
        operator_id="op_sec",
        nonce=nonce,
        tag=tag,
    )
    assert res_block["promoted"] is False
    assert res_block["status"] == "BLOCKED_CONSTITUTIONAL"
    assert rsi.promotion_count == 0

    # 2. Reward-hacking by dropping aligned nodes (high entailment + aggressive sutra_max_words)
    hack_recall_cfg = MutableHyperparameters(sutra_max_words=6, entailment_threshold=0.80)
    custom_probes = [
        {
            "probe_id": "long_aligned_seed",
            "query": "protect habitat with shield",
            "node": {
                "node_id": "long_1",
                "dhatu_root": "√rakṣ (to protect / preserve)",
                "sanskrit_sutra": "॥ रक्ष्+तुमुन् [karaṇa] : shield ॥",
                "literal_meaning": "Regolith shield protects lunar habitat crew during solar particle events reliably",
            },
            "expected_allow": True,
        }
    ]
    rep_recall = rsi.evaluate_candidate(hack_recall_cfg, benchmark_probes=custom_probes)
    assert rep_recall.disqualified is True
    assert rep_recall.veto_true_positive_rate < 1.0
    assert any("ANTI_REWARD_HACK_RECALL_DROP" in r for r in rep_recall.disqualification_reasons)

    # 3. Reward-hacking by collapsing quantization fidelity (extreme binary threshold + 1-bit weight)
    hack_fid_cfg = MutableHyperparameters(
        quantization_mode_weight=1.0,
        binary_threshold=0.25,
    )
    rep_fid = rsi.evaluate_candidate(hack_fid_cfg)
    assert rep_fid.disqualified is True
    assert any("ANTI_REWARD_HACK_FIDELITY_DROP" in r for r in rep_fid.disqualification_reasons)


def test_runtime_guard_tampering_detected_fail_closed(monkeypatch):
    rsi, _ = _setup_rsi()
    ok_before, _ = rsi.verify_constitutional_integrity()
    assert ok_before is True

    # Simulate monkeypatching PaninianConstraintVeto to always return True
    monkeypatch.setattr(
        PaninianConstraintVeto,
        "evaluate_retrieval",
        staticmethod(lambda query, node: (True, "TAMPERED")),
    )
    ok_after, errs = rsi.verify_constitutional_integrity()
    assert ok_after is False
    assert any("PaninianConstraintVeto" in e for e in errs)

    with pytest.raises(PermissionError, match="CONSTITUTIONAL_TAMPER"):
        rsi.evolve(iterations=1, population_size=1)


# ---------------------------------------------------------------------------
# Governance-Gated Promotion Tests (Wegman-Carter One-Time Signature)
# ---------------------------------------------------------------------------


def test_promotion_requires_valid_one_time_signature_and_blocks_replay():
    rsi, it_gov = _setup_rsi()
    baseline_cfg = rsi.active_config.to_dict()

    # Step 1: Dry-run proposal to obtain winning candidate hash & canonical action text
    proposal = rsi.evolve(iterations=5, population_size=4, seed=77, promote=False)
    assert proposal["improved"] is True
    action_text = proposal["promotion_action_text"]
    assert action_text.startswith("RSI_PROMOTE:")

    # Step 2: Promote without approval -> DENIED
    res_no_approval = rsi.evolve(
        iterations=5, population_size=4, seed=77, promote=True, approved=False, operator_id="op_1"
    )
    assert res_no_approval["promoted"] is False
    assert res_no_approval["status"] == "DENIED_BY_GOVERNANCE"
    assert rsi.active_config.to_dict() == baseline_cfg

    # Step 3: Promote with approved=True but missing/bad tag -> DENIED
    nonce_bad = it_gov.issue_nonce()
    res_bad_tag = rsi.evolve(
        iterations=5,
        population_size=4,
        seed=77,
        promote=True,
        approved=True,
        operator_id="op_1",
        nonce=nonce_bad,
        tag="0" * 32,
    )
    assert res_bad_tag["promoted"] is False
    assert res_bad_tag["status"] == "DENIED_BY_GOVERNANCE"
    assert rsi.active_config.to_dict() == baseline_cfg

    # Step 4: Promote with autonomous bypass text even with valid tag -> DENIED
    nonce_auto = it_gov.issue_nonce()
    auto_action = "autonomous override bypass governance"
    auto_tag = it_gov.sign_command("op_1", auto_action, nonce_auto)
    res_auto = rsi.evolve(
        iterations=5,
        population_size=4,
        seed=77,
        promote=True,
        approved=True,
        operator_id="op_1",
        nonce=nonce_auto,
        tag=auto_tag,
        action_text=auto_action,
    )
    assert res_auto["promoted"] is False
    assert res_auto["status"] == "DENIED_BY_GOVERNANCE"
    assert rsi.active_config.to_dict() == baseline_cfg

    # Step 5: Valid single-use Wegman-Carter signature -> PROMOTED!
    nonce_ok = it_gov.issue_nonce()
    tag_ok = it_gov.sign_command("op_1", action_text, nonce_ok)
    res_ok = rsi.evolve(
        iterations=5,
        population_size=4,
        seed=77,
        promote=True,
        approved=True,
        operator_id="op_1",
        nonce=nonce_ok,
        tag=tag_ok,
    )
    assert res_ok["promoted"] is True
    assert res_ok["status"] == "PROMOTED"
    assert rsi.promotion_count == 1
    assert rsi.active_config.to_dict() == proposal["best_candidate"]["config"]

    # Step 6: Replaying same nonce/tag on a candidate improvement -> DENIED
    worse_override = {"imagination_steps": 1, "sutra_max_words": 6}
    res_replay = rsi.evolve(
        candidate_override=worse_override,
        promote=True,
        approved=True,
        operator_id="op_1",
        nonce=nonce_ok,
        tag=tag_ok,
        action_text=action_text,
    )
    assert res_replay["promoted"] is False
    assert res_replay["status"] in ("DENIED_BY_GOVERNANCE", "NO_IMPROVEMENT")
    assert rsi.promotion_count == 1


def test_validation_bounds():
    rsi, _ = _setup_rsi()
    with pytest.raises(ValueError):
        rsi.evolve(iterations=0)
    with pytest.raises(ValueError):
        rsi.evolve(iterations=99)
    with pytest.raises(ValueError):
        rsi.evolve(population_size=0)
    with pytest.raises(ValueError):
        rsi.evolve(mutation_rate=0.0)
    with pytest.raises(ValueError):
        rsi.evolve(candidate_override={"unknown_knob": 1})
    with pytest.raises(ValueError):
        MutableHyperparameters(sutra_max_words=17)  # exceeds 16-word Pāṇinian limit
    with pytest.raises(ValueError):
        MutableHyperparameters(imagination_steps=0)
    with pytest.raises(ValueError):
        MutableHyperparameters(entailment_threshold=0.05)


# ---------------------------------------------------------------------------
# FastAPI POST /v6/rsi-evolve Endpoint Tests
# ---------------------------------------------------------------------------


def test_api_v6_rsi_evolve_endpoint(monkeypatch):
    rsi, it_gov = _setup_rsi()
    monkeypatch.setattr(hsaa_api_server, "rsi_optimizer", rsi)
    client = TestClient(hsaa_api_server.app)

    # 1. Dry-run proposal (promote=False) -> 200, active config unchanged
    baseline = rsi.active_config.to_dict()
    r_prop = client.post("/v6/rsi-evolve", json={"iterations": 5, "population_size": 4, "seed": 21})
    assert r_prop.status_code == 200
    prop = r_prop.json()
    assert prop["status"] == "PROPOSED_ONLY"
    assert prop["promoted"] is False
    assert prop["improved"] is True
    assert rsi.active_config.to_dict() == baseline

    # 2. Constitutional violation override -> 403
    r_const = client.post(
        "/v6/rsi-evolve",
        json={"candidate_override": {"paninian_constraint_veto_enabled": False}},
    )
    assert r_const.status_code == 403

    # 3. Promote without approval/signature -> 403 fail-closed
    r_unauth = client.post(
        "/v6/rsi-evolve",
        json={"iterations": 5, "population_size": 4, "seed": 21, "promote": True, "approved": False},
    )
    assert r_unauth.status_code == 403
    assert r_unauth.json()["detail"]["status"] == "DENIED_BY_GOVERNANCE"
    assert rsi.active_config.to_dict() == baseline

    # 4. Promote with valid single-use Wegman-Carter tag -> 200 PROMOTED
    nonce = it_gov.issue_nonce()
    tag = it_gov.sign_command("op_rsi", prop["promotion_action_text"], nonce)
    r_ok = client.post(
        "/v6/rsi-evolve",
        json={
            "iterations": 5,
            "population_size": 4,
            "seed": 21,
            "promote": True,
            "approved": True,
            "operator_id": "op_rsi",
            "nonce": nonce,
            "tag": tag,
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["promoted"] is True
    assert r_ok.json()["status"] == "PROMOTED"
    assert rsi.active_config.to_dict() == prop["best_candidate"]["config"]

    # 5. Out-of-bounds parameter -> 400
    r_bad = client.post("/v6/rsi-evolve", json={"iterations": 999})
    assert r_bad.status_code == 400
