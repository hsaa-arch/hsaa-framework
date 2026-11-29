from src.hsaa_prototype import HSAAVault, DisposableVectorIndex

def test_valid_ingestion_and_zoom():
    vault = HSAAVault()
    nodes = [
        {
            "node_id": "t0_test",
            "tier": 0,
            "tier_label": "Sūtra",
            "dhatu_root": "√jñā (to know)",
            "sanskrit_sutra": "सत्यज्ञानं मूलसूत्रेण सूक्ष्मरूपेण तिष्ठति।",
            "transliteration": "Satya-jñānaṃ mūla-sūtreṇa sūkṣma-rūpeṇa tiṣṭhati.",
            "literal_meaning": "True knowledge abides in subtle form through root aphorisms.",
            "hooks": [{"sanskrit_stem": "मूलसूत्र", "transliteration": "Mūla-sūtra", "concept": "Root Seed", "target_node_id": "t1_test"}]
        },
        {
            "node_id": "t1_test",
            "tier": 1,
            "tier_label": "Vṛtti",
            "dhatu_root": "√sthā (to stand)",
            "sanskrit_sutra": "विस्तृतार्थः शाखारूपेण प्रकटः भवति।",
            "transliteration": "Vistṛtārthaḥ śākhā-rūpeṇa prakaṭaḥ bhavati.",
            "literal_meaning": "Expanded meaning becomes manifest in branch form.",
            "hooks": []
        }
    ]
    res = vault.ingest_nodes(nodes)
    assert res["accepted"] == ["t0_test", "t1_test"]
    assert res["rejected"] == []

    vec = DisposableVectorIndex(vault)
    hits = vec.search("root aphorisms")
    assert hits == "t0_test"

    zoomed = vault.zoom("t0_test", 0)
    assert zoomed["target_node"]["node_id"] == "t1_test"

def test_rejects_dangling_hook():
    vault = HSAAVault()
    bad_node = [{
        "node_id": "bad_t0",
        "tier": 0,
        "tier_label": "Sūtra",
        "dhatu_root": "√gam (to go)",
        "sanskrit_sutra": "अपूर्णः मार्गः न सिध्यति।",
        "transliteration": "Apūrṇaḥ mārgaḥ na sidhyati.",
        "literal_meaning": "An incomplete path does not succeed.",
        "hooks": [{"sanskrit_stem": "मार्ग", "transliteration": "Mārga", "concept": "Broken Link", "target_node_id": "missing_node"}]
    }]
    res = vault.ingest_nodes(bad_node)
    assert res["accepted"] == []
    assert len(res["rejected"]) == 1
  
