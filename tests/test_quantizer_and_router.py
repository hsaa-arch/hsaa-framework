import numpy as np
from src.hsaa_batch_quantizer import DynamicMicroBatcher, Int8EmbeddingQuantizer, BinaryHammingQuantizer
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex, HybridMemoryRouter, DhatuOntology


def test_int8_and_binary_quantizers_and_hybrid_router():
    vec = np.array([0.8, -0.4, 0.2, -0.9, 0.5, -0.1, 0.7, -0.3], dtype=np.float32)
    q8 = Int8EmbeddingQuantizer.quantize(vec)
    assert q8["compression_ratio"] == 4.0
    assert np.allclose(vec, Int8EmbeddingQuantizer.dequantize(q8), atol=0.02)

    bits = BinaryHammingQuantizer.quantize(vec)
    assert BinaryHammingQuantizer.hamming_similarity(bits, bits) == 1.0

    vault = HSAAVault()
    idx = DisposableVectorIndex(vault)
    router = HybridMemoryRouter(vault, idx)
    root = "√rakṣ (to protect / preserve)"
    sutra = DhatuOntology.synthesize_paninian_sutra(root, "shield", "Thermal shield")["sanskrit_sutra"]
    batcher = DynamicMicroBatcher(vault, idx)
    batcher.ingest_batch([
        {"node_id": "t0", "tier": 0, "dhatu_root": root, "sanskrit_sutra": sutra, "literal_meaning": "Thermal shield", "hooks": [{"target_node_id": "t1"}]},
        {"node_id": "t1", "tier": 1, "dhatu_root": root, "sanskrit_sutra": sutra, "literal_meaning": "Full thermal shield spec.", "hooks": []},
    ])
    routed = router.route_query("protect with thermal shield", top_k=1, auto_zoom_depth=1)
    assert routed["matches"][0]["payload"]["node_id"] == "t1"


def test_quantized_hybrid_rrf_embed_and_search_path():
    from src.hsaa_hyperscale import ShardedKVStore, TemporalVersionManager, QuantizedHybridRRFIndex

    store = ShardedKVStore(num_shards=4)
    idx = QuantizedHybridRRFIndex(dim=128)

    # Regression for bytes bitwise TypeError (`(h & 1)` -> `(h[-1] & 1)`):
    # verify int8 bounds, signed distribution (both + and - weights), and determinism.
    emb_a = idx._quantize_embed("thermal radiation shield protects orbital habitat")
    emb_a_repeat = idx._quantize_embed("thermal radiation shield protects orbital habitat")
    assert len(emb_a) == 128
    assert emb_a == emb_a_repeat
    assert all(isinstance(v, int) and -127 <= v <= 127 for v in emb_a)
    assert any(v > 0 for v in emb_a) and any(v < 0 for v in emb_a)

    # Populate sharded store and index (IDs deliberately ordered so unrelated node sorts last alphabetically)
    shield_node = {
        "node_id": "a_shield",
        "tier": 0,
        "dhatu_root": "√rakṣ (to protect / preserve)",
        "literal_meaning": "thermal radiation shield protects orbital habitat",
    }
    cooking_node = {
        "node_id": "z_cooking",
        "tier": 0,
        "dhatu_root": "√kṛ (to do / transform)",
        "literal_meaning": "recipe for lemon tart pastry baking oven",
    }
    store.put(shield_node)
    store.put(cooking_node)
    idx.add("a_shield", shield_node["literal_meaning"])
    idx.add("z_cooking", cooking_node["literal_meaning"])

    hits = idx.search_rrf("thermal radiation shield", store, top_k=2)
    assert len(hits) == 2
    assert hits[0][0] == "a_shield"
    assert hits[0][1] > hits[1][1]

    # Superseded node should be filtered out via TemporalVersionManager.is_active
    tm = TemporalVersionManager(store)
    replacement = {
        "node_id": "m_shield_v2",
        "tier": 0,
        "dhatu_root": "√rakṣ (to protect / preserve)",
        "literal_meaning": "updated thermal radiation shield for orbital habitat",
    }
    tm.supersede("a_shield", replacement, effective_ts=1.0)
    idx.add("m_shield_v2", replacement["literal_meaning"])

    active_hits = idx.search_rrf("thermal radiation shield", store, top_k=3)
    hit_ids = [nid for nid, _ in active_hits]
    assert "a_shield" not in hit_ids
    assert hit_ids[0] == "m_shield_v2"
    assert len(active_hits) == 2


def test_quantized_hybrid_rrf_wal_sharded_and_bridges(tmp_path):
    from src.hsaa_hyperscale import ShardedKVStore, QuantizedHybridRRFIndex, SambandhaBridgeGraph

    store = ShardedKVStore(num_shards=4, base_dir=str(tmp_path))
    idx = QuantizedHybridRRFIndex(dim=64)
    bridges = SambandhaBridgeGraph()

    docs = [
        {
            "node_id": "a_radiation",
            "tier": 0,
            "dhatu_root": "√rakṣ (to protect / preserve)",
            "literal_meaning": "regolith barrier attenuates cosmic radiation",
        },
        {
            "node_id": "b_thermal",
            "tier": 0,
            "dhatu_root": "√rakṣ (to protect / preserve)",
            "literal_meaning": "thermal blanket stabilizes cabin temperature",
        },
        {
            "node_id": "z_unrelated",
            "tier": 0,
            "dhatu_root": "√budh (to awaken / know)",
            "literal_meaning": "ancient poetry anthology verse meter",
        },
    ]
    for doc in docs:
        store.put(doc)
        idx.add(doc["node_id"], doc["literal_meaning"])
    bridges.link("a_radiation", "b_thermal", relation="mitigates_with")

    # Reload from SQLite WAL shards and verify end-to-end RRF lookup + bridges
    reloaded_store = ShardedKVStore(num_shards=4, base_dir=str(tmp_path))
    hits = idx.search_rrf("cosmic radiation barrier", reloaded_store, top_k=2)
    assert len(hits) == 2
    assert hits[0][0] == "a_radiation"
    assert bridges.get_bridges("a_radiation") == [{"target_node_id": "b_thermal", "relation": "mitigates_with"}]


def test_temporal_version_manager_active_bridges():
    from src.hsaa_hyperscale import ShardedKVStore, TemporalVersionManager

    store = ShardedKVStore(num_shards=4)
    tm = TemporalVersionManager(store)

    # Fresh manager must have initialized self.bridges and never raise AttributeError
    assert tm.bridges == {}
    assert tm.get_active_bridges("missing_node", at_ts=100.0) == []

    store.put({"node_id": "origin", "dhatu_root": "√rakṣ (to protect / preserve)", "valid_from": 10.0, "valid_until": None})
    store.put({"node_id": "old_target", "dhatu_root": "√rakṣ (to protect / preserve)", "valid_from": 10.0, "valid_until": None})
    store.put({"node_id": "live_target", "dhatu_root": "√rakṣ (to protect / preserve)", "valid_from": 10.0, "valid_until": None})

    tm.link_bridge("origin", "old_target", relation="legacy_dep")
    tm.link_bridge("origin", "live_target", relation="active_dep", shared_entity="habitat")
    tm.link_bridge("origin", "dangling_target", relation="broken_dep")

    # Supersede old_target at t=50.0; before t=50.0 both targets are active, after only live_target
    tm.supersede("old_target", {"node_id": "new_target", "dhatu_root": "√rakṣ (to protect / preserve)"}, effective_ts=50.0)

    before = tm.get_active_bridges("origin", at_ts=40.0)
    assert [b["target_node_id"] for b in before] == ["old_target", "live_target"]

    after = tm.get_active_bridges("origin", at_ts=60.0)
    assert [b["target_node_id"] for b in after] == ["live_target"]
    assert after[0]["shared_entity"] == "habitat"
    assert after[0]["target_node"]["node_id"] == "live_target"

    # Explicit initial bridges dict is respected cleanly
    preseeded = TemporalVersionManager(store, bridges={"origin": [{"target_node_id": "new_target", "relation": "upgraded"}]})
    assert [b["target_node_id"] for b in preseeded.get_active_bridges("origin", at_ts=60.0)] == ["new_target"]


def test_sambandha_bridge_graph_traverse_bridges():
    import pytest
    from src.hsaa_hyperscale import ShardedKVStore, SambandhaBridgeGraph

    store = ShardedKVStore(num_shards=4)
    for nid in ("n0", "n1", "n2", "n3"):
        store.put({"node_id": nid, "dhatu_root": "√rakṣ (to protect / preserve)", "literal_meaning": f"node {nid}"})

    graph = SambandhaBridgeGraph()
    graph.link("n0", "n0", relation="self_loop")
    graph.link("n0", "n1", relation="step1", shared_entity="shield")
    graph.link("n1", "n2", relation="step2")
    graph.link("n2", "n3", relation="step3")
    graph.link("n2", "n0", relation="back_edge_cycle")

    with pytest.raises(ValueError, match="max_hops"):
        graph.traverse_bridges("n0", max_hops=-1)

    assert graph.traverse_bridges("n0", max_hops=0) == []
    assert graph.traverse_bridges("unknown", max_hops=3) == []

    # Respects max_hops=2 and terminates cleanly despite self-loop & back-edge cycle
    two_hops = graph.traverse_bridges("n0", max_hops=2)
    assert [e["target_node_id"] for e in two_hops] == ["n1", "n2"]
    assert two_hops[0]["hop"] == 1
    assert two_hops[0]["shared_entity"] == "shield"
    assert two_hops[1]["hop"] == 2
    assert two_hops[1]["path"] == ["n0", "n1", "n2"]

    # Default max_hops=3 includes n3 and enriches target_node when store is provided
    three_hops = graph.traverse_bridges("n0", store=store)
    assert [e["target_node_id"] for e in three_hops] == ["n1", "n2", "n3"]
    assert three_hops[2]["target_node"]["node_id"] == "n3"


def test_hyperscale_bridge_and_query_fastapi_endpoints(monkeypatch):
    from fastapi.testclient import TestClient
    from src import hsaa_api_server
    from src.hsaa_hyperscale import ShardedKVStore, SambandhaBridgeGraph, QuantizedHybridRRFIndex

    fresh_vault = HSAAVault(":memory:")
    fresh_vec = DisposableVectorIndex(fresh_vault)
    fresh_store = ShardedKVStore(num_shards=4)
    fresh_graph = SambandhaBridgeGraph()
    fresh_rrf = QuantizedHybridRRFIndex(dim=64)

    monkeypatch.setattr(hsaa_api_server, "vault", fresh_vault)
    monkeypatch.setattr(hsaa_api_server, "vec_index", fresh_vec)
    monkeypatch.setattr(hsaa_api_server, "sharded_store", fresh_store)
    monkeypatch.setattr(hsaa_api_server, "bridge_graph", fresh_graph)
    monkeypatch.setattr(hsaa_api_server, "rrf_index", fresh_rrf)

    client = TestClient(hsaa_api_server.app)
    root = "√rakṣ (to protect / preserve)"
    sutra_a = DhatuOntology.synthesize_paninian_sutra(root, "shield", "Thermal shield protects crew")["sanskrit_sutra"]
    sutra_b = DhatuOntology.synthesize_paninian_sutra(root, "airlock", "Airlock seal preserves cabin pressure")["sanskrit_sutra"]

    ingest_res = client.post(
        "/ingest",
        json={
            "nodes": [
                {"node_id": "n_a", "tier": 0, "dhatu_root": root, "sanskrit_sutra": sutra_a, "literal_meaning": "Thermal shield protects crew", "hooks": []},
                {"node_id": "n_b", "tier": 0, "dhatu_root": root, "sanskrit_sutra": sutra_b, "literal_meaning": "Airlock seal preserves cabin pressure", "hooks": []},
            ]
        },
    )
    assert ingest_res.status_code == 200
    assert set(ingest_res.json()["accepted"]) == {"n_a", "n_b"}

    bridge_res = client.post(
        "/hyperscale/bridge",
        json={"from_node_id": "n_a", "relation": "protects", "to_node_id": "n_b", "shared_entity": "habitat"},
    )
    assert bridge_res.status_code == 200
    body = bridge_res.json()
    assert body["linked"] is True
    assert len(body["bridges"]) == 1
    assert body["bridges"][0]["target_node_id"] == "n_b"
    assert body["bridges"][0]["relation"] == "protects"
    assert body["bridges"][0]["shared_entity"] == "habitat"
    assert body["bridges"][0]["target_node"]["node_id"] == "n_b"

    query_res = client.get("/hyperscale/query", params={"q": "Thermal shield protects crew", "top_k": 2})
    assert query_res.status_code == 200
    matches = query_res.json()["matches"]
    assert matches[0]["node_id"] == "n_a"
    assert matches[0]["cross_tree_bridges"][0]["target_node_id"] == "n_b"


