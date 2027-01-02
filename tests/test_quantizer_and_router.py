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

