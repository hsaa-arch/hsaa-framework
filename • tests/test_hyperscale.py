from src.hsaa_hyperscale import (
    ShardedKVStore,
    TemporalVersionManager,
    SambandhaBridgeGraph,
    QuantizedHybridRRFIndex,
)


def test_sharded_kv_persistence(tmp_path):
    store = ShardedKVStore(num_shards=4, base_dir=str(tmp_path))
    node = {"node_id": "n_1", "dhatu_root": "√gaṇ (to compute)", "literal_meaning": "Quantum gate logic"}
    shard_id = store.put(node)
    assert 0 <= shard_id < 4

    reloaded = ShardedKVStore(num_shards=4, base_dir=str(tmp_path))
    assert reloaded.get("n_1")["literal_meaning"] == "Quantum gate logic"


def test_temporal_superseding_filters_outdated_facts():
    store = ShardedKVStore(num_shards=2)
    tm = TemporalVersionManager(store)
    rrf = QuantizedHybridRRFIndex(dim=64)

    old_node = {"node_id": "rule_2022", "dhatu_root": "√rakṣ", "literal_meaning": "ISO-26262-ASIL-B safety limit 80C"}
    new_node = {"node_id": "rule_2026", "dhatu_root": "√rakṣ", "literal_meaning": "ISO-26262-ASIL-D safety limit 105C"}

    store.put(old_node)
    rrf.add("rule_2022", old_node["literal_meaning"])

    tm.supersede("rule_2022", new_node)
    rrf.add("rule_2026", new_node["literal_meaning"])

    hits = rrf.search_rrf("ISO-26262 safety limit", store, top_k=2)
    hit_ids = [nid for nid, _ in hits]
    assert "rule_2026" in hit_ids
    assert "rule_2022" not in hit_ids


def test_sambandha_cross_tree_bridges():
    store = ShardedKVStore(num_shards=2)
    bridges = SambandhaBridgeGraph()

    store.put({"node_id": "docA_t1", "dhatu_root": "√kṛ", "literal_meaning": "Solid-state electrolyte cell"})
    store.put({"node_id": "docB_t1", "dhatu_root": "√rakṣ", "literal_meaning": "Thermal runaway test protocol"})

    bridges.link("docA_t1", "verified_by_test", "docB_t1", "solid-state battery")
    linked = bridges.traverse_bridges("docA_t1", store)
    assert len(linked) == 1
    assert linked["target_node"]["node_id"] == "docB_t1"
  
