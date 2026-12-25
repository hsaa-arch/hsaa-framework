import pytest
from fastapi.testclient import TestClient

from src import hsaa_api_server
from src.hsaa_hyperscale import SambandhaBridgeGraph, ShardedKVStore
from src.hsaa_prototype import DhatuOntology, HSAAVault
from src.hsaa_sambandha_reasoner import SambandhaPathFinder


def _make_node(node_id: str, root: str, meaning: str, karaka_role: str = "", status: str = "ACTIVE", tier: int = 0):
    syn = DhatuOntology.synthesize_paninian_sutra(root, node_id, meaning)
    sutra = syn["sanskrit_sutra"]
    node = {
        "node_id": node_id,
        "tier": tier,
        "dhatu_root": root,
        "sanskrit_sutra": sutra,
        "transliteration": syn["transliteration"],
        "literal_meaning": meaning,
        "karaka_role": karaka_role or syn["karaka_role"],
        "status": status,
        "hooks": [],
    }
    return node


def _setup_graph():
    vault = HSAAVault()
    store = ShardedKVStore(num_shards=4)
    graph = SambandhaBridgeGraph()

    root_raks = "√rakṣ (to protect / preserve)"
    root_budh = "√budh (to awaken / know)"

    nodes = [
        _make_node("r0", root_raks, "Regolith shield protects habitat"),
        _make_node("r1", root_raks, "Secondary shield layer protects crew"),
        _make_node("r2", root_raks, "Bulkhead shield defends airlock"),
        _make_node("r3", root_raks, "Deep shield anchor protects core"),
        _make_node("r_revoked", root_raks, "Revoked shield policy", status="REVOKED"),
        _make_node("r_bad_role", root_raks, "Role mismatch shield", karaka_role="kartṛ"),
        _make_node("b0", root_budh, "Quantum theory observes radiation"),
    ]
    res = vault.ingest_nodes(nodes)
    assert len(res["accepted"]) == len(nodes)
    for n in nodes:
        store.put(n)

    finder = SambandhaPathFinder(vault=vault, bridge_graph=graph, store=store, max_hops_limit=5)
    return vault, store, graph, finder


def test_valid_bounded_multihop_causal_path():
    _, _, graph, finder = _setup_graph()
    graph.link("r0", "r1", "protects_next")
    graph.link("r1", "r2", "reinforces")
    graph.link("r2", "r3", "anchors")

    # 2-hop bound stops before r3
    res_2 = finder.find_causal_paths("r0", "protect habitat with shield", target_node_id="r3", max_hops=2)
    assert res_2["accepted"] is False
    assert res_2["paths"] == []

    # 3-hop bound finds exact path r0 -> r1 -> r2 -> r3
    res_3 = finder.find_causal_paths("r0", "protect habitat with shield", target_node_id="r3", max_hops=3)
    assert res_3["accepted"] is True
    assert len(res_3["paths"]) == 1
    assert res_3["paths"][0]["nodes"] == ["r0", "r1", "r2", "r3"]
    assert res_3["paths"][0]["hop_count"] == 3
    assert res_3["paths"][0]["dhatu_root"] == "√rakṣ (to protect / preserve)"
    assert res_3["paths"][0]["karaka_role"] == "karaṇa"
    assert res_3["symbolic_veto_active"] is True


def test_open_ended_traversal_and_zero_hop():
    _, _, graph, finder = _setup_graph()
    graph.link("r0", "r1", "causes")
    graph.link("r1", "r2", "enables")

    res_all = finder.find_causal_paths("r0", "protect habitat with shield", max_hops=2)
    assert res_all["accepted"] is True
    assert res_all["paths"][0]["nodes"] == ["r0", "r1", "r2"]

    res_zero_self = finder.find_causal_paths("r0", "protect with shield", target_node_id="r0", max_hops=0)
    assert res_zero_self["accepted"] is True
    assert res_zero_self["paths"][0]["hop_count"] == 0

    res_zero_miss = finder.find_causal_paths("r0", "protect with shield", target_node_id="r1", max_hops=0)
    assert res_zero_miss["accepted"] is False


def test_cross_domain_bridge_hop_rejected_fail_closed():
    _, _, graph, finder = _setup_graph()
    graph.link("r0", "b0", "cross_domain_jump")

    res = finder.find_causal_paths("r0", "protect with shield", max_hops=2)
    assert res["accepted"] is False
    assert res["paths"] == []
    assert len(res["rejected_hops"]) == 1
    assert "VETOED" in res["rejected_hops"][0]["reason"]

    # Also test cross-domain √dhātu rejection when query is neutral (√kṛ)
    res_neutral = finder.find_causal_paths("r0", "inspect bridge link", max_hops=2)
    assert res_neutral["accepted"] is False
    assert "cross-domain bridge hop" in res_neutral["rejected_hops"][0]["reason"]


def test_karaka_role_discontinuity_and_revoked_node_veto():
    _, _, graph, finder = _setup_graph()
    graph.link("r0", "r_bad_role", "bad_role_bridge")
    graph.link("r0", "r_revoked", "revoked_bridge")
    graph.link("r0", "missing_node", "dangling_bridge")

    res = finder.find_causal_paths("r0", "protect with shield", max_hops=2)
    assert res["accepted"] is False
    assert res["paths"] == []
    reasons = " | ".join(h["reason"] for h in res["rejected_hops"])
    assert "kāraka role discontinuity" in reasons
    assert "नञ्-निषेध" in reasons
    assert "missing target" in reasons


def test_cycle_detection_terminates_cleanly():
    _, _, graph, finder = _setup_graph()
    graph.link("r0", "r1", "step1")
    graph.link("r1", "r0", "back_edge_cycle")
    graph.link("r1", "r2", "forward")

    res = finder.find_causal_paths("r0", "protect with shield", target_node_id="r2", max_hops=4)
    assert res["accepted"] is True
    assert res["paths"][0]["nodes"] == ["r0", "r1", "r2"]
    assert len(res["cycles_detected"]) == 1
    assert res["cycles_detected"][0]["from"] == "r1"
    assert res["cycles_detected"][0]["to"] == "r0"


def test_invalid_bounds_and_missing_start_or_non_canonical_root():
    vault, store, graph, finder = _setup_graph()
    with pytest.raises(ValueError):
        finder.find_causal_paths("r0", "protect", max_hops=-1)
    with pytest.raises(ValueError):
        finder.find_causal_paths("r0", "protect", max_hops=99)

    missing = finder.find_causal_paths("no_such_node", "protect", max_hops=2)
    assert missing["accepted"] is False
    assert "not found" in missing["rejected_hops"][0]["reason"]

    # Persist non-canonical root directly to vault SQLite bypassing SchemaValidator
    vault._persist({"node_id": "bad_root", "tier": 0, "dhatu_root": "√fake", "sanskrit_sutra": "[karaṇa]", "hooks": []})
    res_bad = finder.find_causal_paths("bad_root", "inspect", max_hops=1)
    assert res_bad["accepted"] is False
    assert "non-canonical" in res_bad["rejected_hops"][0]["reason"]

    # Verify fallback to ShardedKVStore when node is absent from vault
    store_only_a = _make_node("sa", "√rakṣ (to protect / preserve)", "Store shield A")
    store_only_b = _make_node("sb", "√rakṣ (to protect / preserve)", "Store shield B")
    store.put(store_only_a)
    store.put(store_only_b)
    graph.link("sa", "sb", "store_link")
    res_store = finder.find_causal_paths("sa", "protect shield", target_node_id="sb", max_hops=2)
    assert res_store["accepted"] is True
    assert res_store["paths"][0]["nodes"] == ["sa", "sb"]


def test_api_v6_reason_multihop_endpoint(monkeypatch):
    vault, store, graph, finder = _setup_graph()
    graph.link("r0", "r1", "protects")
    graph.link("r1", "r2", "shields")
    graph.link("r1", "b0", "cross_domain")
    graph.link("r1", "r0", "cycle_back")

    monkeypatch.setattr(hsaa_api_server, "path_finder", finder)
    client = TestClient(hsaa_api_server.app)

    # 1. Valid multi-hop causal path -> 200
    r_ok = client.post(
        "/v6/reason-multihop",
        json={
            "start_node_id": "r0",
            "target_node_id": "r2",
            "query": "protect habitat with shield",
            "max_hops": 3,
        },
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["accepted"] is True
    assert body["paths"][0]["nodes"] == ["r0", "r1", "r2"]
    assert len(body["rejected_hops"]) >= 1
    assert len(body["cycles_detected"]) == 1

    # 2. Cross-domain target rejected fail-closed -> 403
    r_cross = client.post(
        "/v6/reason-multihop",
        json={
            "start_node_id": "r0",
            "target_node_id": "b0",
            "query": "protect habitat with shield",
            "max_hops": 3,
        },
    )
    assert r_cross.status_code == 403
    detail = r_cross.json()["detail"]
    assert detail["accepted"] is False
    assert detail["paths"] == []

    # 3. Invalid max_hops -> 400
    r_bad = client.post(
        "/v6/reason-multihop",
        json={"start_node_id": "r0", "query": "protect", "max_hops": -1},
    )
    assert r_bad.status_code == 400
