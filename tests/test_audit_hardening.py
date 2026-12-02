import pytest
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex, DhatuOntology


def test_sqlite_zoom_incremental_index_and_paninian_morphology():
    vault = HSAAVault()
    idx = DisposableVectorIndex(vault)

    root = DhatuOntology.canonicalize("√rakṣ (to protect / preserve)", "regolith shield")
    syn = DhatuOntology.synthesize_paninian_sutra(root, "shielding", "Regolith radiation shield")
    assert "[karaṇa]" in syn["sanskrit_sutra"]

    n0 = {"node_id": "s0", "tier": 0, "dhatu_root": root, "sanskrit_sutra": syn["sanskrit_sutra"], "literal_meaning": "Regolith radiation shield", "hooks": [{"target_node_id": "s1"}]}
    n1 = {"node_id": "s1", "tier": 1, "dhatu_root": root, "sanskrit_sutra": syn["sanskrit_sutra"], "literal_meaning": "Detailed regolith radiation shield thickness model.", "hooks": []}
    res = vault.ingest_nodes([n0, n1], source_text="Regolith radiation shield thickness model.")
    assert res["accepted"] == ["s0", "s1"]

    idx.add_node("s0")
    assert idx.search("regolith shield")[0][0] == "s0"

    vault.nodes.clear()
    zoomed = vault.zoom("s0", 0)
    assert zoomed["node_id"] == "s1"

    bad = {"node_id": "bad", "tier": 0, "dhatu_root": "√fake", "sanskrit_sutra": "No devanagari", "literal_meaning": "Bad"}
    assert len(vault.ingest_nodes([bad])["rejected"]) == 1
  
