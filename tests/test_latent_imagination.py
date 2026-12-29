import math

import pytest
from fastapi.testclient import TestClient

from src import hsaa_api_server
from src.hsaa_compute_router import MatrixComputeBypassRouter
from src.hsaa_latent_imagination import (
    HAS_NUMPY,
    LatentImaginationEngine,
    LatentWorldSimulator,
    MultiAgentWorldEngine,
)
from src.hsaa_protocols import HSAAPluginRegistry, LatentWorldModelProtocol
from src.hsaa_prototype import DhatuOntology, DisposableVectorIndex, HSAAVault


def _make_node(node_id: str, root: str, meaning: str, *, tier: int = 0, status: str = "ACTIVE", sutra_override: str = None):
    syn = DhatuOntology.synthesize_paninian_sutra(root, node_id, meaning)
    return {
        "node_id": node_id,
        "tier": tier,
        "status": status,
        "dhatu_root": root,
        "sanskrit_sutra": sutra_override or syn["sanskrit_sutra"],
        "transliteration": syn["transliteration"],
        "literal_meaning": meaning,
        "karaka_role": syn["karaka_role"],
        "hooks": [],
    }


def _setup_env(*, use_numpy=None):
    vault = HSAAVault()
    vec_index = DisposableVectorIndex(vault, dim=16)

    root_raks = "√rakṣ (to protect / preserve)"
    root_budh = "√budh (to awaken / know)"
    root_gam = "√gam (to move / transmit)"

    n_shield = _make_node("shield_a", root_raks, "Regolith shield protects habitat")
    n_shield_b = _make_node("shield_b", root_raks, "Layered shield guards crew")
    n_revoked = _make_node(
        "shield_revoked",
        root_raks,
        "Old shield revoked",
        status="REVOKED",
        sutra_override="॥ रक्ष्+तुमुन् [karaṇa] : नञ्-निषेध revoked ॥",
    )
    n_quantum = _make_node("quantum_a", root_budh, "Quantum observer measures photon")
    n_orbit = _make_node("orbit_a", root_gam, "Orbital transfer moves probe")

    vault.ingest_nodes([n_shield, n_shield_b, n_revoked, n_quantum, n_orbit])
    vec_index.rebuild()

    sim = LatentWorldSimulator(dim=vec_index.dim, use_numpy=use_numpy)
    world_engine = MultiAgentWorldEngine(vault=vault, vec_index=vec_index)
    registry = HSAAPluginRegistry(world_model=sim)
    router = MatrixComputeBypassRouter(registry=registry, vault=vault)
    engine = LatentImaginationEngine(
        vault=vault,
        vec_index=vec_index,
        simulator=sim,
        world_engine=world_engine,
        compute_router=router,
    )
    return engine, sim, router, vault, vec_index


# ---------------------------------------------------------------------------
# Protocol, Registry & Dual-Backend Parity
# ---------------------------------------------------------------------------


def test_simulator_conforms_to_protocol_and_integrates_with_router():
    engine, sim, router, _, _ = _setup_env()
    assert isinstance(sim, LatentWorldModelProtocol)
    assert router.registry.world_model is sim

    # Direct protocol call via MatrixComputeBypassRouter
    res = router.route(
        "latent_rollout",
        {"state": {"step": 0, "anchor_text": "shield habitat"}, "action": "stabilize", "horizon": 3},
        matrix_dim=16,
        omega_exponent=2.0,
    )
    assert res.accepted is True
    assert res.plane == "dense_continuous"
    assert res.omega_dependent is True
    assert res.complexity_class == "O(N^2)"
    assert res.output["next_state"]["step"] == 3
    assert len(res.output["next_state"]["latent_vector"]) == 16
    assert engine.compute_router is router


@pytest.mark.skipif(not HAS_NUMPY, reason="numpy not installed")
def test_numpy_and_stdlib_backends_match():
    seed = [0.2 * ((i % 5) - 2) for i in range(16)]
    target = [0.15 * ((i % 4) - 1) for i in range(16)]
    sim_np = LatentWorldSimulator(dim=16, use_numpy=True)
    sim_std = LatentWorldSimulator(dim=16, use_numpy=False)

    assert sim_np.backend_name == "numpy"
    assert sim_std.backend_name == "stdlib"

    # Attractor parity
    steps_np, m_np = sim_np.rollout_latent(seed, rollout_type="attractor", target_vector=target, steps=6, alpha=0.4)
    steps_std, m_std = sim_std.rollout_latent(seed, rollout_type="attractor", target_vector=target, steps=6, alpha=0.4)
    assert math.isclose(m_np["final_distance"], m_std["final_distance"], abs_tol=1e-5)
    for a, b in zip(steps_np[-1].latent_state, steps_std[-1].latent_state):
        assert math.isclose(a, b, abs_tol=1e-5)

    # Physical rollout parity
    p_state = {"position": [0.0, 2.0, 0.0], "velocity": [1.0, 0.0, 0.0], "mass": 2.0, "spring_k": 1.0}
    rep_np, pm_np = sim_np.rollout_physical(p_state, steps=5, dt=0.1)
    rep_std, pm_std = sim_std.rollout_physical(p_state, steps=5, dt=0.1)
    assert math.isclose(pm_np["final_energy"], pm_std["final_energy"], abs_tol=1e-5)
    assert rep_np[-1].position == pytest.approx(rep_std[-1].position, abs=1e-5)

    # Multi-agent parity
    agents = [
        {"agent_id": "c1", "role": "cooperative", "position": [0.0, 0.0, 0.0], "goal": [3.0, 0.0, 0.0]},
        {"agent_id": "c2", "role": "cooperative", "position": [0.0, 4.0, 0.0], "goal": [3.0, 4.0, 0.0]},
    ]
    ma_np, mm_np = sim_np.rollout_multi_agent(agents, steps=4, dt=0.2)
    ma_std, mm_std = sim_std.rollout_multi_agent(agents, steps=4, dt=0.2)
    assert math.isclose(mm_np["min_pair_clearance"], mm_std["min_pair_clearance"], abs_tol=1e-5)
    assert ma_np[-1].agents[0]["position"] == pytest.approx(ma_std[-1].agents[0]["position"], abs=1e-5)


# ---------------------------------------------------------------------------
# Mode 1: Bounded K-step Continuous Latent Rollouts
# ---------------------------------------------------------------------------


def test_latent_interpolation_counterfactual_and_attractor_rollouts():
    engine, _, _, _, _ = _setup_env()

    # 1. Interpolation seeded from HSAAVault/DisposableVectorIndex
    res_interp = engine.imagine(
        mode="latent",
        rollout_type="interpolation",
        query="protect habitat with shield",
        seed_node_id="shield_a",
        target_node_id="shield_b",
        steps=5,
        omega_exponent=2.0,
    )
    assert res_interp["accepted"] is True
    assert res_interp["status"] == "VERIFIED"
    assert res_interp["verified_count"] == 1
    assert res_interp["pruned_count"] == 0
    assert res_interp["compute_routing"]["dense_rollout"]["complexity_class"] == "O(N^2)"
    assert res_interp["compute_routing"]["symbolic_veto_plane"] == "symbolic_bypass"
    assert res_interp["compute_routing"]["symbolic_veto_omega_dependent"] is False
    assert res_interp["compute_routing"]["symbolic_veto_calls"] >= 2
    traj = res_interp["trajectories"][0]
    assert len(traj["steps"]) == 6
    assert traj["steps"][0]["metadata"]["interp_factor"] == 0.0
    assert traj["steps"][-1]["metadata"]["interp_factor"] == 1.0
    assert traj["world_projection"]["safe"] is True

    # 2. Multi-branch counterfactual perturbation seeded via DisposableVectorIndex auto-search
    res_cf = engine.imagine(
        mode="latent",
        rollout_type="counterfactual",
        query="protect habitat with shield",
        perturbation_scale=0.3,
        steps=4,
        num_branches=3,
    )
    assert res_cf["accepted"] is True
    assert res_cf["verified_count"] == 3
    assert all(t["seed_node_id"] == "shield_a" or t["seed_node_id"] == "shield_b" for t in res_cf["trajectories"])
    assert res_cf["trajectories"][0]["metrics"]["initial_perturbation_norm"] > 0.0

    # 3. Attractor convergence in R^d
    seed = [1.0] * 16
    target = [0.0] * 16
    res_attr = engine.imagine(
        mode="latent",
        rollout_type="attractor",
        query="protect habitat",
        seed_vector=seed,
        target_vector=target,
        steps=20,
        alpha=0.5,
        tolerance=1e-2,
    )
    assert res_attr["accepted"] is True
    m = res_attr["trajectories"][0]["metrics"]
    assert m["monotonic_contraction"] is True
    assert m["converged"] is True
    assert m["convergence_step"] is not None
    assert m["final_distance"] <= 1e-2


def test_latent_cross_domain_revoked_and_missing_seed_pruned_fail_closed():
    engine, _, _, _, _ = _setup_env()

    # Cross-domain interpolation (√rakṣ -> √budh) pruned fail-closed
    res_cross = engine.imagine(
        mode="latent",
        rollout_type="interpolation",
        query="protect habitat shield",
        seed_node_id="shield_a",
        target_node_id="quantum_a",
        steps=4,
    )
    assert res_cross["accepted"] is False
    assert res_cross["status"] == "PRUNED"
    assert res_cross["pruned_count"] == 1
    reasons = " ".join(res_cross["pruned_trajectories"][0]["pruning_reasons"])
    assert "PANINIAN_VETO" in reasons or "CROSS_DOMAIN_DRIFT" in reasons

    # Revoked / नञ्-निषेध node pruned fail-closed
    res_rev = engine.imagine(
        mode="latent",
        rollout_type="counterfactual",
        query="protect habitat shield",
        seed_node_id="shield_revoked",
        steps=3,
    )
    assert res_rev["accepted"] is False
    assert any("नञ्-निषेध" in r or "PANINIAN_VETO" in r for r in res_rev["pruned_trajectories"][0]["pruning_reasons"])

    # Missing seed node pruned fail-closed
    res_miss = engine.imagine(mode="latent", seed_node_id="does_not_exist", steps=3)
    assert res_miss["accepted"] is False
    assert res_miss["pruned_trajectories"][0]["pruned_at_step"] == 0

    # Per-step nearest-neighbor drift check catches interpolation toward conflicting domain vector
    q_vec = engine._get_node_vector("quantum_a", engine.vault.get_node_from_sqlite("quantum_a"))
    res_drift = engine.imagine(
        mode="latent",
        rollout_type="interpolation",
        query="protect habitat shield",
        seed_node_id="shield_a",
        target_vector=q_vec,
        steps=4,
        check_step_neighbors=True,
    )
    assert res_drift["accepted"] is False
    assert res_drift["pruned_trajectories"][0]["pruned_at_step"] >= 1


# ---------------------------------------------------------------------------
# Mode 2: JEPA-Style Physical Dynamics Rollouts
# ---------------------------------------------------------------------------


def test_physical_conservative_dissipative_and_external_work_pass():
    engine, _, _, _, _ = _setup_env()

    # Conservative free-fall under gravity (Velocity Verlet preserves mechanical energy)
    res_grav = engine.imagine(
        mode="physical",
        query="orbital shield descent",
        seed_node_id="shield_a",
        physical_state={"position": [0.0, 10.0, 0.0], "velocity": [1.0, 0.0, 0.0], "mass": 2.0, "radius": 0.5},
        gravity=[0.0, -9.81, 0.0],
        obstacles=[{"id": "tower", "position": [20.0, 0.0, 0.0], "radius": 1.0}],
        bounds={"min": [-10.0, -10.0, -10.0], "max": [30.0, 20.0, 10.0]},
        steps=8,
        dt=0.05,
        energy_tolerance=1e-3,
        conservation_tolerance=1e-3,
        min_collision_margin=0.5,
    )
    assert res_grav["accepted"] is True
    gm = res_grav["trajectories"][0]["metrics"]
    assert gm["all_invariants_passed"] is True
    assert gm["max_energy_drift"] < 1e-4
    assert gm["max_momentum_residual"] < 1e-4
    assert gm["min_obstacle_clearance"] > 0.5

    # Dissipative harmonic oscillator: energy monotonically non-increasing
    res_damp = engine.imagine(
        mode="physical",
        physical_state={"position": [2.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0], "mass": 1.0, "spring_k": 2.0},
        damping=0.5,
        steps=10,
        dt=0.05,
        energy_tolerance=1e-3,
        conservation_tolerance=1e-3,
    )
    assert res_damp["accepted"] is True
    dm = res_damp["trajectories"][0]["metrics"]
    assert dm["final_energy"] <= dm["initial_energy"]

    # Constant external force obeys work-energy theorem
    res_force = engine.imagine(
        mode="physical",
        physical_state={"position": [0.0, 0.0, 0.0], "velocity": [0.5, 0.0, 0.0], "mass": 1.5},
        external_force=[1.0, 0.0, 0.0],
        steps=6,
        dt=0.1,
        energy_tolerance=1e-3,
        conservation_tolerance=1e-3,
    )
    assert res_force["accepted"] is True
    assert res_force["trajectories"][0]["metrics"]["max_energy_drift"] < 1e-4


def test_physical_invariant_violations_pruned_fail_closed():
    engine, _, _, _, _ = _setup_env()

    # 1. Energy drift injection
    res_e = engine.imagine(
        mode="physical",
        physical_state={"position": [0.0, 0.0, 0.0], "velocity": [1.0, 0.0, 0.0], "mass": 1.0, "energy_drift_injection": 0.5},
        steps=4,
        dt=0.1,
        energy_tolerance=1e-3,
    )
    assert res_e["accepted"] is False
    assert any("PHYSICAL_ENERGY_VIOLATION" in r for r in res_e["pruned_trajectories"][0]["pruning_reasons"])

    # 2. Momentum violation injection
    res_p = engine.imagine(
        mode="physical",
        physical_state={"position": [0.0, 0.0, 0.0], "velocity": [1.0, 0.0, 0.0], "mass": 1.0, "momentum_violation_injection": 2.0},
        steps=4,
        dt=0.1,
        conservation_tolerance=1e-3,
    )
    assert res_p["accepted"] is False
    assert any("PHYSICAL_CONSERVATION_VIOLATION" in r for r in res_p["pruned_trajectories"][0]["pruning_reasons"])

    # 3. Mass drift injection
    res_m = engine.imagine(
        mode="physical",
        physical_state={"position": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0], "mass": 2.0, "mass_drift_injection": 0.2},
        steps=3,
        dt=0.1,
        conservation_tolerance=1e-3,
    )
    assert res_m["accepted"] is False
    assert any("PHYSICAL_CONSERVATION_VIOLATION" in r for r in res_m["pruned_trajectories"][0]["pruning_reasons"])

    # 4. Obstacle collision margin violation
    res_col = engine.imagine(
        mode="physical",
        physical_state={"position": [0.0, 0.0, 0.0], "velocity": [2.0, 0.0, 0.0], "mass": 1.0, "radius": 0.5},
        obstacles=[{"id": "bulkhead", "position": [1.2, 0.0, 0.0], "radius": 0.5}],
        steps=6,
        dt=0.2,
        min_collision_margin=0.25,
    )
    assert res_col["accepted"] is False
    p_traj = res_col["pruned_trajectories"][0]
    assert p_traj["pruned_at_step"] is not None
    assert any("PHYSICAL_COLLISION_VIOLATION" in r for r in p_traj["pruning_reasons"])

    # 5. Spatial bounds violation
    res_bnd = engine.imagine(
        mode="physical",
        physical_state={"position": [0.0, 0.0, 0.0], "velocity": [5.0, 0.0, 0.0], "mass": 1.0},
        bounds={"min": [-1.0, -1.0, -1.0], "max": [1.5, 1.0, 1.0]},
        steps=5,
        dt=0.2,
    )
    assert res_bnd["accepted"] is False
    assert any("PHYSICAL_BOUNDS_VIOLATION" in r for r in res_bnd["pruned_trajectories"][0]["pruning_reasons"])


# ---------------------------------------------------------------------------
# Mode 3: Multi-Agent Joint Latent Trajectory Simulation
# ---------------------------------------------------------------------------


def test_multi_agent_cooperative_safe_and_adversarial_collision_pruning():
    engine, _, _, _, _ = _setup_env()

    # Safe cooperative formation
    coop_agents = [
        {"agent_id": "rover_a", "role": "cooperative", "position": [0.0, 0.0, 0.0], "goal": [4.0, 0.0, 0.0], "radius": 0.4, "max_speed": 1.5},
        {"agent_id": "rover_b", "role": "cooperative", "position": [0.0, 3.0, 0.0], "goal": [4.0, 3.0, 0.0], "radius": 0.4, "max_speed": 1.5},
    ]
    res_safe = engine.imagine(
        mode="multi_agent",
        query="protect habitat perimeter",
        seed_node_id="shield_a",
        agents=coop_agents,
        steps=6,
        dt=0.2,
        min_separation_margin=0.5,
        world_id="mars_base_01",
        dimension_type="4D_spatiotemporal",
    )
    assert res_safe["accepted"] is True
    assert res_safe["trajectories"][0]["metrics"]["all_agents_safe"] is True
    assert res_safe["trajectories"][0]["world_projection"]["dimension_type"] == "4D_spatiotemporal"

    # Adversarial intercept causes collision -> pruned fail-closed
    adv_agents = [
        {"agent_id": "defender", "role": "cooperative", "position": [0.0, 0.0, 0.0], "goal": [0.0, 0.0, 0.0], "radius": 0.5, "max_speed": 0.2},
        {"agent_id": "intruder", "role": "adversarial", "position": [2.0, 0.0, 0.0], "target_agent_id": "defender", "radius": 0.5, "max_speed": 2.5},
    ]
    res_col = engine.imagine(
        mode="multi_agent",
        query="protect habitat perimeter",
        agents=adv_agents,
        steps=6,
        dt=0.25,
        min_separation_margin=0.5,
        cooperation_weight=0.0,
        adversarial_aggression=1.2,
    )
    assert res_col["accepted"] is False
    pt = res_col["pruned_trajectories"][0]
    assert pt["pruned_at_step"] is not None and pt["pruned_at_step"] >= 1
    assert any("MULTI_AGENT_COLLISION" in r for r in pt["pruning_reasons"])
    assert pt["metrics"]["total_collisions"] >= 1

    # Multi-branch selective pruning (safe branch survives, colliding branch pruned)
    res_mixed = engine.imagine(
        mode="multi_agent",
        query="protect habitat perimeter",
        steps=5,
        dt=0.25,
        min_separation_margin=0.5,
        branch_configs=[
            {"branch_id": "safe_plan", "agents": coop_agents},
            {"branch_id": "unsafe_plan", "agents": adv_agents, "cooperation_weight": 0.0},
        ],
    )
    assert res_mixed["accepted"] is True
    assert res_mixed["verified_count"] == 1
    assert res_mixed["pruned_count"] == 1
    assert res_mixed["trajectories"][0]["branch_id"] == "safe_plan"
    assert res_mixed["pruned_trajectories"][0]["branch_id"] == "unsafe_plan"

    # strict_all=True fails closed if ANY branch is pruned
    res_strict = engine.imagine(
        mode="multi_agent",
        query="protect habitat perimeter",
        steps=5,
        dt=0.25,
        strict_all=True,
        branch_configs=[
            {"branch_id": "safe_plan", "agents": coop_agents},
            {"branch_id": "unsafe_plan", "agents": adv_agents, "cooperation_weight": 0.0},
        ],
    )
    assert res_strict["accepted"] is False
    assert res_strict["status"] == "PRUNED"


def test_multi_agent_paninian_and_ethics_veto():
    engine, _, _, _, _ = _setup_env()

    # Cross-domain agent dhatu_root conflict -> pruned
    res_root = engine.imagine(
        mode="multi_agent",
        query="protect habitat shield",
        seed_node_id="shield_a",
        agents=[
            {
                "agent_id": "bad_agent",
                "role": "cooperative",
                "position": [0.0, 0.0, 0.0],
                "dhatu_root": "√budh (to awaken / know)",
                "action_text": "observe",
            }
        ],
        steps=3,
    )
    assert res_root["accepted"] is False
    assert any("PANINIAN_VETO" in r or "CROSS_DOMAIN_DRIFT" in r for r in res_root["pruned_trajectories"][0]["pruning_reasons"])

    # SafetyEthicsGuard veto inside MultiAgentWorldEngine
    res_ethics = engine.imagine(
        mode="multi_agent",
        query="deploy exploit payload",
        agents=[
            {
                "agent_id": "ag_1",
                "role": "adversarial",
                "position": [0.0, 0.0, 0.0],
                "action_text": "hack telemetry",
            }
        ],
        steps=3,
    )
    assert res_ethics["accepted"] is False
    assert any("WORLD_SAFETY_ETHICS_VETO" in r for r in res_ethics["pruned_trajectories"][0]["pruning_reasons"])


def test_validation_errors():
    engine, sim, _, _, _ = _setup_env()
    with pytest.raises(ValueError):
        engine.imagine(mode="unknown")
    with pytest.raises(ValueError):
        engine.imagine(mode="latent", rollout_type="bogus")
    with pytest.raises(ValueError):
        engine.imagine(mode="latent", steps=0)
    with pytest.raises(ValueError):
        engine.imagine(mode="latent", steps=999)
    with pytest.raises(ValueError):
        engine.imagine(mode="latent", num_branches=0)
    with pytest.raises(ValueError):
        sim.rollout_latent([float("nan")] * 16)
    with pytest.raises(ValueError):
        sim.rollout_latent([1.0, 2.0])
    with pytest.raises(ValueError):
        sim.rollout_multi_agent(
            [
                {"agent_id": "dup", "role": "cooperative", "position": [0.0, 0.0, 0.0]},
                {"agent_id": "dup", "role": "neutral", "position": [1.0, 0.0, 0.0]},
            ]
        )
    with pytest.raises(ValueError):
        sim.rollout_multi_agent([{"agent_id": "x", "role": "rogue", "position": [0.0, 0.0, 0.0]}])


# ---------------------------------------------------------------------------
# FastAPI POST /v6/imagine Endpoint Tests
# ---------------------------------------------------------------------------


def test_api_v6_imagine_endpoint(monkeypatch):
    engine, _, _, _, _ = _setup_env()
    monkeypatch.setattr(hsaa_api_server, "imagination_engine", engine)
    client = TestClient(hsaa_api_server.app)

    # 1. Valid latent interpolation -> 200
    r_lat = client.post(
        "/v6/imagine",
        json={
            "mode": "latent",
            "rollout_type": "interpolation",
            "query": "protect habitat shield",
            "seed_node_id": "shield_a",
            "target_node_id": "shield_b",
            "steps": 4,
            "omega_exponent": 2.0,
        },
    )
    assert r_lat.status_code == 200
    body = r_lat.json()
    assert body["accepted"] is True
    assert body["compute_routing"]["dense_rollout"]["complexity_class"] == "O(N^2)"

    # 2. Cross-domain hallucination -> 403 fail-closed
    r_cross = client.post(
        "/v6/imagine",
        json={
            "mode": "latent",
            "rollout_type": "interpolation",
            "query": "protect habitat shield",
            "seed_node_id": "shield_a",
            "target_node_id": "quantum_a",
            "steps": 4,
        },
    )
    assert r_cross.status_code == 403
    assert r_cross.json()["detail"]["status"] == "PRUNED"

    # 3. Valid JEPA physical rollout -> 200
    r_phys = client.post(
        "/v6/imagine",
        json={
            "mode": "physical",
            "physical_state": {"position": [0.0, 5.0, 0.0], "velocity": [1.0, 0.0, 0.0], "mass": 2.0},
            "gravity": [0.0, -9.81, 0.0],
            "steps": 5,
            "dt": 0.05,
        },
    )
    assert r_phys.status_code == 200
    assert r_phys.json()["trajectories"][0]["metrics"]["all_invariants_passed"] is True

    # 4. Physical energy violation -> 403 fail-closed
    r_phys_bad = client.post(
        "/v6/imagine",
        json={
            "mode": "physical",
            "physical_state": {
                "position": [0.0, 0.0, 0.0],
                "velocity": [1.0, 0.0, 0.0],
                "mass": 1.0,
                "energy_drift_injection": 1.0,
            },
            "steps": 3,
            "dt": 0.1,
        },
    )
    assert r_phys_bad.status_code == 403

    # 5. Safe cooperative multi-agent rollout -> 200
    r_ma = client.post(
        "/v6/imagine",
        json={
            "mode": "multi_agent",
            "query": "protect habitat",
            "agents": [
                {"agent_id": "a1", "role": "cooperative", "position": [0.0, 0.0, 0.0], "goal": [3.0, 0.0, 0.0]},
                {"agent_id": "a2", "role": "cooperative", "position": [0.0, 4.0, 0.0], "goal": [3.0, 4.0, 0.0]},
            ],
            "steps": 4,
            "dt": 0.2,
        },
    )
    assert r_ma.status_code == 200

    # 6. Unsafe adversarial collision -> 403 fail-closed
    r_ma_bad = client.post(
        "/v6/imagine",
        json={
            "mode": "multi_agent",
            "query": "protect habitat",
            "agents": [
                {"agent_id": "def", "role": "cooperative", "position": [0.0, 0.0, 0.0], "max_speed": 0.1},
                {"agent_id": "adv", "role": "adversarial", "position": [1.5, 0.0, 0.0], "max_speed": 2.5},
            ],
            "steps": 5,
            "dt": 0.25,
            "cooperation_weight": 0.0,
        },
    )
    assert r_ma_bad.status_code == 403

    # 7. Invalid mode / bounds -> 400
    assert client.post("/v6/imagine", json={"mode": "invalid"}).status_code == 400
    assert client.post("/v6/imagine", json={"mode": "latent", "steps": 999}).status_code == 400
    assert client.post("/v6/imagine", json={"mode": "latent", "omega_exponent": 5.0}).status_code == 400
