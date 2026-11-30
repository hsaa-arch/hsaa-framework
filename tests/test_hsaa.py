import pytest
from src.hsaa_prototype import (
    HSAAVault,
    DisposableVectorIndex,
    SchemaValidator,
    EntailmentGuard,
    DhatuOntology,
    HybridMemoryRouter,
)


def _sample_nodes():
    return [
        {
            "node_id": "t0_test",
            "tier": 0,
            "tier_label": "Sūtra",
            "dhatu_root": "√gaṇ (to compute)",
            "sanskrit_sutra": "सूक्ष्मकणः जटिलगणनां साधयति।",
            "transliteration": "Sūkṣma-kaṇaḥ jaṭila-gaṇanāṃ sādhayati.",
            "literal_meaning": "A subatomic particle accomplishes complex computation.",
            "hooks": [
                {
                    "sanskrit_stem": "जटिलगणना",
                    "transliteration": "Jaṭila-gaṇanā",
                    "concept": "Computation",
                    "target_node_id": "t1_test",
                }
            ],
        },
        {
            "node_id": "t1_test",
            "tier": 1,
            "tier_label": "Vṛtti",
            "dhatu_root": "√sthā (to exist)",
            "sanskrit_sutra": "अमापितः कणः उभयोः स्थित्योः तिष्ठति।",
            "transliteration": "Amāpitaḥ kaṇaḥ ubhayoḥ sthityoḥ tiṣṭhati.",
            "literal_meaning": "An unmeasured particle exists in both states.",
            "hooks": [],
        },
    ]


def test_ingest_and_deterministic_zoom(tmp_path):
    db_file = str(tmp_path / "test_vault.db")
    vault = HSAAVault(db_path=db_file)
    res = vault.ingest_nodes(_sample_nodes())
    assert res["accepted"] == ["t0_test", "t1_test"]
    assert res["rejected"] == []

    zoomed = vault.zoom("t0_test", 0)
    assert zoomed["target_node"]["node_id"] == "t1_test"

    # Verify WAL persistence survives restart
    reloaded = HSAAVault(db_path=db_file)
    assert "t0_test" in reloaded.nodes
    assert reloaded.nodes["t1_test"]["dhatu_root"] == "√sthā (to exist / stand)"


def test_dhatu_ontology_normalization():
    canonical = DhatuOntology.canonicalize("√loose", "quantum algorithm computation")
    assert canonical == "√gaṇ (to compute)"


def test_entailment_guard_blocks_hallucination():
    source = "An unmeasured particle exists in both states at the same time."
    ok, score = EntailmentGuard.verify_ingestion_entailment(
        source, "An unmeasured particle exists in both states."
    )
    assert ok is True and score >= 0.45

    bad_ok, _ = EntailmentGuard.verify_ingestion_entailment(
        source, "Mars has two small moons named Phobos and Deimos."
    )
    assert bad_ok is False

    vault = HSAAVault()
    vault.ingest_nodes(_sample_nodes())
    valid_syn, errs = EntailmentGuard.verify_grounded_synthesis(
        [{"node_id": "t1_test", "claim": "An unmeasured particle exists in both states."}],
        vault.nodes,
    )
    assert valid_syn is True and errs == []


def test_hybrid_memory_router():
    vault = HSAAVault()
    index = DisposableVectorIndex(vault)
    router = HybridMemoryRouter(vault, index)
    router.ingest_event("perm_1", False, _sample_nodes())
    router.ingest_event("stream_1", True, {"qpu_temp_mk": 14.8}, ttl_seconds=60)

    out = router.query_hybrid("particle computation qpu")
    assert len(out["permanent_vault_hits"]) >= 1
    assert len(out["live_stream_hits"]) == 1
    
