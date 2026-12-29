import pytest
from fastapi.testclient import TestClient

from src import hsaa_api_server
from src.hsaa_compute_router import (
    DEFAULT_OMEGA_EXPONENT,
    MatrixComputeBypassRouter,
    classify_omega_tier,
)
from src.hsaa_hyperscale import SambandhaBridgeGraph, ShardedKVStore
from src.hsaa_it_governance import InformationTheoreticGovernanceGuard
from src.hsaa_protocols import ReasoningResponse, create_default_registry
from src.hsaa_prototype import DhatuOntology, HSAAVault
from src.hsaa_sambandha_reasoner import SambandhaPathFinder


class _AltEncoder:
    dim = 8
    model_id = "alt-fast-encoder-v2"

    def encode(self, text: str):
        return [float(len(text))] + [0.0] * 7

    def encode_batch(self, texts):
        return [self.encode(t) for t in texts]


class _AltReasoner:
    model_id = "alt-frontier-reasoner-v2"

    def reason(self, prompt: str, context, max_tokens: int = 256) -> ReasoningResponse:
        return ReasoningResponse(
            answer=f"ALT::{prompt}",
            evidence_used=tuple(context),
            confidence=0.9,
            model_id=self.model_id,
        )


def _make_node(node_id: str, root: str, meaning: str, hooks=None):
    syn = DhatuOntology.synthesize_paninian_sutra(root, node_id, meaning)
    return {
        "node_id": node_id,
        "tier": 0,
        "dhatu_root": root,
        "sanskrit_sutra": syn["sanskrit_sutra"],
        "transliteration": syn["transliteration"],
        "literal_meaning": meaning,
        "karaka_role": syn["karaka_role"],
        "hooks": hooks or [],
    }


def _setup_router():
    vault = HSAAVault()
    store = ShardedKVStore(num_shards=4)
    graph = SambandhaBridgeGraph()
    it_gov = InformationTheoreticGovernanceGuard(poly_key=777777)
    registry = create_default_registry()

    root_raks = "√rakṣ (to protect / preserve)"
    root_budh = "√budh (to awaken / know)"
    n0 = _make_node("r0", root_raks, "Regolith shield protects habitat", hooks=[{"target_node_id": "r1"}])
    n1 = _make_node("r1", root_raks, "Secondary shield layer protects crew")
    b0 = _make_node("b0", root_budh, "Quantum theory observes radiation")
    vault.ingest_nodes([n0, n1, b0])
    for n in (n0, n1, b0):
        store.put(n)
    graph.link("r0", "r1", "reinforces")
    graph.link("r0", "b0", "cross_domain")

    path_finder = SambandhaPathFinder(vault=vault, bridge_graph=graph, store=store)
    router = MatrixComputeBypassRouter(
        registry=registry,
        vault=vault,
        path_finder=path_finder,
        it_gov=it_gov,
    )
    return router, registry, vault, it_gov, n0, b0


def test_omega_classification_and_dense_scaling_with_plugin_swaps():
    router, registry, _, _, _, _ = _setup_router()
    assert router.omega_exponent == DEFAULT_OMEGA_EXPONENT
    assert classify_omega_tier(2.0) == "optimal_quadratic_O(N^2)"
    assert classify_omega_tier(2.371339) == "subcubic_fast_O(N^omega)"
    assert classify_omega_tier(2.85) == "classical_O(N^omega)"

    # Dense encode at default ω (~2.371)
    r_enc = router.route("neural_encode", {"text": "regolith shield"}, matrix_dim=64)
    assert r_enc.plane == "dense_continuous"
    assert r_enc.omega_dependent is True
    assert r_enc.effective_exponent == DEFAULT_OMEGA_EXPONENT
    assert r_enc.scaling_tier == "subcubic_fast_O(N^omega)"
    assert r_enc.backend_id == registry.encoder.model_id
    ops_subcubic = r_enc.estimated_ops

    # Swap encoder plugin at runtime and scale ω down to optimal O(N^2)
    registry.swap("encoder", _AltEncoder())
    assert router.set_omega_exponent(2.0) == "optimal_quadratic_O(N^2)"
    r_enc_q = router.route("neural_encode", {"texts": ["a", "bb"]}, matrix_dim=64)
    assert r_enc_q.backend_id == "alt-fast-encoder-v2"
    assert r_enc_q.complexity_class == "O(N^2)"
    assert r_enc_q.estimated_ops == 64 * 64
    assert r_enc_q.estimated_ops < ops_subcubic
    assert r_enc_q.output["count"] == 2
    assert r_enc_q.output["speedup_vs_cubic"] == 64.0

    # Swap frontier reasoner plugin and route latent world rollout
    registry.swap("reasoner", _AltReasoner())
    r_rsn = router.route("frontier_reason", {"prompt": "shield?", "context": ["c1"]}, matrix_dim=32)
    assert r_rsn.backend_id == "alt-frontier-reasoner-v2"
    assert r_rsn.output["answer"] == "ALT::shield?"
    assert r_rsn.omega_dependent is True

    r_wm = router.route("latent_rollout", {"state": {"step": 0}, "action": "burn", "horizon": 2}, matrix_dim=32)
    assert r_wm.omega_dependent is True
    assert r_wm.output["next_state"]["step"] == 2


def test_symbolic_paths_bypass_omega_regardless_of_matrix_exponent():
    router, _, _, it_gov, n0, b0 = _setup_router()

    # Even if dense exponent changes drastically (3.0 vs 2.0), symbolic bypass stays O(1)/O(k), ω-independent
    for omega in (3.0, 2.371339, 2.0):
        router.set_omega_exponent(omega)

        r_mem = router.route("memory_lookup", {"node_id": "r0"}, matrix_dim=10_000)
        assert r_mem.plane == "symbolic_bypass"
        assert r_mem.omega_dependent is False
        assert r_mem.effective_exponent == 0.0
        assert r_mem.complexity_class == "O(1)"
        assert r_mem.estimated_ops == 1
        assert r_mem.accepted is True

        r_zoom = router.route("memory_lookup", {"node_id": "r0", "hook_index": 0}, matrix_dim=10_000)
        assert r_zoom.accepted is True and r_zoom.output["node"]["node_id"] == "r1"

        r_veto_ok = router.route("symbolic_veto", {"query": "protect with shield", "node": n0}, matrix_dim=10_000)
        assert r_veto_ok.omega_dependent is False and r_veto_ok.accepted is True

        r_veto_bad = router.route("symbolic_veto", {"query": "protect with shield", "node": b0}, matrix_dim=10_000)
        assert r_veto_bad.omega_dependent is False and r_veto_bad.accepted is False

        r_hop = router.route(
            "multihop_reasoning",
            {"start_node_id": "r0", "target_node_id": "r1", "query": "protect shield", "max_hops": 2},
            matrix_dim=10_000,
        )
        assert r_hop.omega_dependent is False
        assert r_hop.complexity_class == "O(k)"
        assert r_hop.accepted is True

        # IT governance fail-closed when unapproved, accepted once with valid WC tag
        r_gov_deny = router.route("it_governance", {"action_text": "sync", "operator_id": "op_1"})
        assert r_gov_deny.omega_dependent is False and r_gov_deny.accepted is False

        nonce = it_gov.issue_nonce()
        tag = it_gov.sign_command("op_1", "sync", nonce)
        r_gov_ok = router.route(
            "it_governance",
            {"action_text": "sync", "operator_id": "op_1", "approved": True, "nonce": nonce, "tag": tag},
        )
        assert r_gov_ok.omega_dependent is False
        assert r_gov_ok.complexity_class == "O(1)"
        assert r_gov_ok.accepted is True

    stats = router.get_routing_stats()
    assert stats["symbolic_bypass_calls"] == 21
    assert stats["dense_continuous_calls"] == 0
    assert stats["bypass_ratio"] == 1.0


def test_validation_and_missing_dependencies_fail_closed():
    bare_router = MatrixComputeBypassRouter()
    with pytest.raises(ValueError):
        bare_router.route("unknown_workload")
    with pytest.raises(ValueError):
        bare_router.route("neural_encode", matrix_dim=-5)
    with pytest.raises(ValueError):
        bare_router.set_omega_exponent(1.5)
    with pytest.raises(ValueError):
        bare_router.route("neural_encode", omega_exponent=4.0)

    assert bare_router.route("memory_lookup", {"node_id": "x"}).accepted is False
    assert bare_router.route("multihop_reasoning", {"start_node_id": "x", "query": "q"}).accepted is False

    router, _, _, _, _, _ = _setup_router()
    assert router.route("memory_lookup", {}).accepted is False
    assert router.route("memory_lookup", {"node_id": "missing"}).accepted is False
    assert router.route("memory_lookup", {"node_id": "r0", "hook_index": 9}).accepted is False


def test_api_v6_route_compute_endpoint(monkeypatch):
    router, _, _, it_gov, n0, b0 = _setup_router()
    monkeypatch.setattr(hsaa_api_server, "compute_router", router)
    client = TestClient(hsaa_api_server.app)

    # 1. Dense neural encoding with per-request ω=2.0 override -> 200
    r_dense = client.post(
        "/v6/route-compute",
        json={"workload_type": "neural_encode", "params": {"text": "habitat shield"}, "matrix_dim": 64, "omega_exponent": 2.0},
    )
    assert r_dense.status_code == 200
    d = r_dense.json()
    assert d["plane"] == "dense_continuous"
    assert d["omega_dependent"] is True
    assert d["complexity_class"] == "O(N^2)"
    # Router's default exponent remains untouched by per-request override
    assert router.omega_exponent == DEFAULT_OMEGA_EXPONENT

    # 2. O(1) memory lookup -> 200, ω-invariant
    r_mem = client.post("/v6/route-compute", json={"workload_type": "memory_lookup", "params": {"node_id": "r0"}})
    assert r_mem.status_code == 200
    assert r_mem.json()["omega_dependent"] is False
    assert r_mem.json()["complexity_class"] == "O(1)"

    # 3. Symbolic veto blocking cross-domain node -> 403 fail-closed
    r_veto = client.post(
        "/v6/route-compute",
        json={"workload_type": "symbolic_veto", "params": {"query": "protect with shield", "node": b0}},
    )
    assert r_veto.status_code == 403
    assert r_veto.json()["detail"]["omega_dependent"] is False

    # 4. Multi-hop causal path -> 200 O(k)
    r_hop = client.post(
        "/v6/route-compute",
        json={
            "workload_type": "multihop_reasoning",
            "params": {"start_node_id": "r0", "target_node_id": "r1", "query": "protect shield", "max_hops": 2},
        },
    )
    assert r_hop.status_code == 200
    assert r_hop.json()["complexity_class"] == "O(k)"

    # 5. IT governance signed -> 200; replay -> 403
    nonce = it_gov.issue_nonce()
    tag = it_gov.sign_command("op_api", "commit", nonce)
    r_gov = client.post(
        "/v6/route-compute",
        json={
            "workload_type": "it_governance",
            "params": {"action_text": "commit", "operator_id": "op_api", "approved": True, "nonce": nonce, "tag": tag},
        },
    )
    assert r_gov.status_code == 200
    r_gov_replay = client.post(
        "/v6/route-compute",
        json={
            "workload_type": "it_governance",
            "params": {"action_text": "commit", "operator_id": "op_api", "approved": True, "nonce": nonce, "tag": tag},
        },
    )
    assert r_gov_replay.status_code == 403

    # 6. Unknown workload -> 400
    r_bad = client.post("/v6/route-compute", json={"workload_type": "bogus"})
    assert r_bad.status_code == 400
