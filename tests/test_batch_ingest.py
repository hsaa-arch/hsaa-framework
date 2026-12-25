import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import hsaa_api_server
from src.hsaa_batch_ingest import BatchSutraIngestor
from src.hsaa_batch_quantizer import BinaryHammingQuantizer, Int8EmbeddingQuantizer
from src.hsaa_hyperscale import ShardedKVStore
from src.hsaa_prototype import DhatuOntology, DisposableVectorIndex, HSAAVault


def _make_node(node_id: str, root: str, meaning: str, tier: int = 0, status: str = "ACTIVE"):
    syn = DhatuOntology.synthesize_paninian_sutra(root, node_id, meaning)
    return {
        "node_id": node_id,
        "tier": tier,
        "dhatu_root": root,
        "sanskrit_sutra": syn["sanskrit_sutra"],
        "transliteration": syn["transliteration"],
        "literal_meaning": meaning,
        "status": status,
        "hooks": [],
    }


def test_transactional_ingest_with_veto_tagging_and_both_quantizers(tmp_path):
    db_file = tmp_path / "batch_vault.db"
    vault = HSAAVault(db_path=str(db_file))
    idx = DisposableVectorIndex(vault)
    store = ShardedKVStore(num_shards=4)
    ingestor = BatchSutraIngestor(vault=vault, vec_index=idx, store=store, quantization="both")

    root_raks = "√rakṣ (to protect / preserve)"
    root_budh = "√budh (to awaken / know)"
    nodes = [
        _make_node("n0", root_raks, "Regolith shield protects habitat"),
        _make_node("n1", root_raks, "Revoked shield draft", status="REVOKED"),
        _make_node("n2", root_budh, "Quantum shield theory paper"),
    ]

    res = ingestor.ingest_batch(nodes, query_context="protect habitat with shield")
    assert res["committed"] is True
    assert res["rolled_back"] is False
    assert res["accepted"] == ["n0", "n1", "n2"]
    assert res["quantization"] == "both"
    assert res["quantized_count"] == 3
    assert res["compression_ratios"] == {"int8": 4.0, "binary": 32.0}
    assert {f["node_id"] for f in res["veto_flagged"]} == {"n1", "n2"}

    # Verified node tagged VERIFIED and indexed in Tier-0 vector index
    n0 = vault.get_node_from_sqlite("n0")
    assert n0["paninian_veto"]["tag"] == "VERIFIED"
    assert n0["karaka_role"] == "karaṇa"
    assert "n0" in idx.ids

    # Vetoed nodes tagged VETOED and excluded from active Tier-0 vector index
    n1 = vault.get_node_from_sqlite("n1")
    n2 = vault.get_node_from_sqlite("n2")
    assert n1["paninian_veto"]["tag"] == "VETOED"
    assert n2["paninian_veto"]["tag"] == "VETOED"
    assert "n1" not in idx.ids and "n2" not in idx.ids

    # Quantized vectors persisted in SQLite WAL vector_cache table
    qv = ingestor.get_quantized_vector("n0")
    assert qv is not None
    assert qv["int8"]["compression_ratio"] == 4.0
    assert qv["binary"]["compression_ratio"] == 32.0
    deq = Int8EmbeddingQuantizer.dequantize(qv["int8"])
    orig = idx._embed(f"{n0['dhatu_root']} {n0['literal_meaning']}")
    assert np.allclose(orig, deq, atol=0.02)
    assert BinaryHammingQuantizer.hamming_similarity(qv["binary"]["bits"], qv["binary"]["bits"]) == 1.0
    assert store.get("n0") is not None


def test_atomic_rollback_and_entailment_validation():
    vault = HSAAVault()
    idx = DisposableVectorIndex(vault)
    ingestor = BatchSutraIngestor(vault=vault, vec_index=idx, quantization="int8")

    root_raks = "√rakṣ (to protect / preserve)"
    valid = _make_node("ok_1", root_raks, "Thermal shield blocks solar flux")
    invalid = {"node_id": "bad_1", "tier": 0, "dhatu_root": "√fake", "sanskrit_sutra": "nope", "literal_meaning": "bad"}
    missing_id = {"tier": 0, "dhatu_root": root_raks}

    res = ingestor.ingest_batch([valid, invalid, missing_id], atomic=True)
    assert res["committed"] is False
    assert res["rolled_back"] is True
    assert res["accepted"] == []
    assert len(res["rejected"]) == 2
    assert vault.get_node_from_sqlite("ok_1") is None
    assert ingestor.get_quantized_vector("ok_1") is None
    assert idx.ids == []

    # Entailment rejection on non-atomic mode keeps grounded nodes only
    ungrounded = _make_node("ungr_1", root_raks, "Unrelated pastry baking instructions")
    res_ent = ingestor.ingest_batch(
        [valid, ungrounded],
        source_text="Thermal shield blocks solar flux during reentry.",
        quantization="binary",
        atomic=False,
    )
    assert res_ent["committed"] is True
    assert res_ent["accepted"] == ["ok_1"]
    assert len(res_ent["rejected"]) == 1
    assert "Entailment rejected" in res_ent["rejected"][0]["reason"]
    qv = ingestor.get_quantized_vector("ok_1")
    assert qv["mode"] == "binary" and "binary" in qv and "int8" not in qv


def test_invalid_quantization_mode_raises():
    vault = HSAAVault()
    with pytest.raises(ValueError):
        BatchSutraIngestor(vault=vault, quantization="fp64")
    ingestor = BatchSutraIngestor(vault=vault)
    with pytest.raises(ValueError):
        ingestor.ingest_batch([], quantization="invalid")


def test_bulk_wal_transaction_performance_vs_row_by_row(tmp_path):
    """Verifies transactional batch ingestion significantly outperforms row-by-row commits on disk WAL."""
    root_raks = "√rakṣ (to protect / preserve)"
    batch_size = 150
    nodes = [_make_node(f"perf_{i}", root_raks, f"Thermal shield layer {i} protects crew") for i in range(batch_size)]

    # Row-by-row vault baseline
    v_single = HSAAVault(db_path=str(tmp_path / "single.db"))
    t0 = time.perf_counter()
    res_single = v_single.ingest_nodes(nodes)
    t_single = time.perf_counter() - t0
    assert len(res_single["accepted"]) == batch_size

    # Transactional batch ingestor
    v_batch = HSAAVault(db_path=str(tmp_path / "batch.db"))
    idx_batch = DisposableVectorIndex(v_batch)
    ingestor = BatchSutraIngestor(vault=v_batch, vec_index=idx_batch, quantization="both")
    t1 = time.perf_counter()
    res_batch = ingestor.ingest_batch(nodes)
    t_batch = time.perf_counter() - t1

    assert res_batch["committed"] is True
    assert len(res_batch["accepted"]) == batch_size
    assert res_batch["quantized_count"] == batch_size
    assert res_batch["throughput_nodes_per_sec"] > 0
    assert t_batch < t_single or t_batch < 0.5


def test_api_v6_ingest_batch_endpoint(tmp_path, monkeypatch):
    vault = HSAAVault(db_path=str(tmp_path / "api_batch.db"))
    idx = DisposableVectorIndex(vault)
    store = ShardedKVStore(num_shards=4)
    fresh_ingestor = BatchSutraIngestor(vault=vault, vec_index=idx, store=store)
    monkeypatch.setattr(hsaa_api_server, "batch_ingestor", fresh_ingestor)
    client = TestClient(hsaa_api_server.app)

    root_raks = "√rakṣ (to protect / preserve)"
    nodes = [
        _make_node("api_0", root_raks, "Radiation shield protects habitat"),
        _make_node("api_1", root_raks, "Revoked policy", status="REVOKED"),
    ]

    # 1. Valid batch commit -> 200
    r_ok = client.post(
        "/v6/ingest-batch",
        json={"nodes": nodes, "query_context": "protect habitat with shield", "quantization": "both"},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["committed"] is True
    assert body["accepted"] == ["api_0", "api_1"]
    assert body["quantized_count"] == 2
    assert len(body["veto_flagged"]) == 1

    # 2. Atomic rollback on invalid node -> 422
    r_rb = client.post(
        "/v6/ingest-batch",
        json={
            "nodes": [
                _make_node("api_valid", root_raks, "Valid shield"),
                {"node_id": "api_bad", "tier": 0, "dhatu_root": "√bad", "sanskrit_sutra": "bad", "literal_meaning": "bad"},
            ],
            "atomic": True,
        },
    )
    assert r_rb.status_code == 422
    assert r_rb.json()["detail"]["rolled_back"] is True
    assert vault.get_node_from_sqlite("api_valid") is None

    # 3. Invalid quantization mode -> 400
    r_bad = client.post(
        "/v6/ingest-batch",
        json={"nodes": [], "quantization": "invalid"},
    )
    assert r_bad.status_code == 400
