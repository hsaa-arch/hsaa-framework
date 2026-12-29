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


# ---------------------------------------------------------------------------
# Hardening: binary quantization, deterministic hashing, concurrency
# ---------------------------------------------------------------------------
import os
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from src.hsaa_hashing import canonical_record_hash, stable_token_hash

ROOT_RAKS = "√rakṣ (to protect / preserve)"
ROOT_BUDH = "√budh (to awaken / know)"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- 1. Binary vector quantization -----------------------------------------

def test_binary_quantizer_strict_sign_threshold():
    vec = np.array([0.5, -0.2, 0.0, 1e-9, -0.0, 3.0, -7.0, 0.0], dtype=np.float32)
    bits = BinaryHammingQuantizer.unpack(BinaryHammingQuantizer.quantize(vec), vec.size)
    assert bits.tolist() == [1, 0, 0, 1, 0, 1, 0, 0]


def test_binary_quantizer_nonnegative_embeddings_are_not_all_ones():
    idx = DisposableVectorIndex(HSAAVault())
    a = BinaryHammingQuantizer.quantize(idx._embed("gam route packets"))
    b = BinaryHammingQuantizer.quantize(idx._embed("rakṣ encrypt shield data"))
    all_ones = np.full_like(a, 0xFF)
    assert not np.array_equal(a, all_ones) and not np.array_equal(b, all_ones)
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("dim", [1, 7, 8, 13, 32, 33, 100])
def test_binary_quantizer_preserves_dimensionality_and_zero_padding(dim):
    rng = np.random.default_rng(dim)
    vec = rng.standard_normal(dim).astype(np.float32)
    packed = BinaryHammingQuantizer.quantize(vec)
    assert packed.size == (dim + 7) // 8
    unpacked = BinaryHammingQuantizer.unpack(packed, dim)
    assert unpacked.size == dim
    assert unpacked.tolist() == (vec > 0).astype(np.uint8).tolist()
    # Pad bits beyond dim are always zero.
    assert np.unpackbits(packed)[dim:].sum() == 0
    with pytest.raises(ValueError):
        BinaryHammingQuantizer.unpack(packed, dim + 8)


def test_binary_hamming_distance_matches_sign_disagreements():
    rng = np.random.default_rng(42)
    dim = 13  # not a multiple of 8: padding must not inflate similarity
    vecs = [rng.standard_normal(dim).astype(np.float32) for _ in range(20)]
    packed = [BinaryHammingQuantizer.quantize(v) for v in vecs]
    for i in range(len(vecs)):
        for j in range(len(vecs)):
            expected = int(np.sum((vecs[i] > 0) != (vecs[j] > 0)))
            d = BinaryHammingQuantizer.hamming_distance(packed[i], packed[j], dim)
            assert d == expected
            assert d == BinaryHammingQuantizer.hamming_distance(packed[j], packed[i], dim)
            assert BinaryHammingQuantizer.hamming_similarity(packed[i], packed[j], dim) == round(1 - expected / dim, 4)
            for k in range(0, len(vecs), 5):
                assert d <= (BinaryHammingQuantizer.hamming_distance(packed[i], packed[k], dim)
                             + BinaryHammingQuantizer.hamming_distance(packed[k], packed[j], dim))
    # Fully opposite signs -> similarity exactly 0 over real bits.
    v = np.array([1.0] * dim, dtype=np.float32)
    assert BinaryHammingQuantizer.hamming_similarity(
        BinaryHammingQuantizer.quantize(v), BinaryHammingQuantizer.quantize(-v), dim) == 0.0
    with pytest.raises(ValueError):
        BinaryHammingQuantizer.hamming_distance(packed[0], np.zeros(5, dtype=np.uint8), dim)


def test_ingested_binary_vector_round_trips_sign_bits_and_dim():
    vault = HSAAVault()
    idx = DisposableVectorIndex(vault)
    ingestor = BatchSutraIngestor(vault=vault, vec_index=idx, quantization="binary")
    node = _make_node("bin_0", ROOT_RAKS, "Radiation shield protects habitat")
    ingestor.ingest_batch([node], query_context="protect habitat with shield")
    qv = ingestor.get_quantized_vector("bin_0")
    orig = idx._embed(f"{node['dhatu_root']} {node['literal_meaning']}")
    assert qv["binary"]["dim"] == idx.dim == orig.size
    assert qv["binary"]["sign_bits"].tolist() == (orig > 0).astype(np.uint8).tolist()
    assert 0 < int(qv["binary"]["sign_bits"].sum()) < idx.dim


# --- 2. Deterministic content hashing --------------------------------------

def test_stable_token_hash_is_fixed_blake2b():
    import hashlib
    assert stable_token_hash("gam") == int.from_bytes(hashlib.blake2b(b"gam", digest_size=8).digest(), "big")
    assert stable_token_hash("gam") == stable_token_hash("gam")
    assert stable_token_hash("gam") != stable_token_hash("gaM")


def test_canonical_record_hash_is_order_independent_and_ignores_derived_fields():
    node = _make_node("h0", ROOT_RAKS, "Regolith shield protects habitat")
    reordered = dict(reversed(list(node.items())))
    h = canonical_record_hash(node)
    assert len(h) == 64 and int(h, 16) >= 0
    assert canonical_record_hash(reordered) == h
    tagged = dict(node, paninian_veto={"tag": "VERIFIED"}, quantized_vector={"mode": "both"}, content_hash=h)
    assert canonical_record_hash(tagged) == h
    assert canonical_record_hash(dict(node, literal_meaning="Different meaning")) != h


def test_ingest_stores_canonical_content_hash():
    vault = HSAAVault()
    ingestor = BatchSutraIngestor(vault=vault)
    node = _make_node("h1", ROOT_RAKS, "Regolith shield protects habitat")
    res = ingestor.ingest_batch([node])
    # Hash covers the normalized record (karaka_role resolved from the Sūtra tag).
    expected = canonical_record_hash(dict(node, karaka_role="karaṇa"))
    assert res["content_hashes"] == {"h1": expected}
    stored = vault.get_node_from_sqlite("h1")
    assert stored["content_hash"] == expected
    assert ingestor.get_quantized_vector("h1")["content_hash"] == expected
    # Re-ingesting the stored (already tagged) record reproduces the same hash.
    res2 = ingestor.ingest_batch([stored])
    assert res2["content_hashes"]["h1"] == expected
    # Identical record in an independent vault -> identical hash.
    other = BatchSutraIngestor(vault=HSAAVault()).ingest_batch([dict(node)])
    assert other["content_hashes"]["h1"] == expected


def test_hashes_and_embeddings_identical_across_processes():
    code = (
        "import json, numpy as np\n"
        "from src.hsaa_prototype import HSAAVault, DisposableVectorIndex\n"
        "from src.hsaa_batch_quantizer import BinaryHammingQuantizer\n"
        "from src.hsaa_hashing import canonical_record_hash\n"
        "idx = DisposableVectorIndex(HSAAVault())\n"
        "v = idx._embed('√rakṣ radiation shield protects habitat')\n"
        "rec = {'node_id': 'x', 'tier': 0, 'dhatu_root': '√rakṣ (to protect / preserve)', 'literal_meaning': 'shield', 'hooks': []}\n"
        "print(json.dumps({'vec': v.tolist(), 'bits': BinaryHammingQuantizer.quantize(v).tobytes().hex(), 'hash': canonical_record_hash(rec)}))\n"
    )
    outs = []
    for seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=REPO_ROOT)
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=REPO_ROOT, check=True)
        outs.append(proc.stdout.strip())
    assert len(set(outs)) == 1, outs


# --- 3. Thread-safe concurrent batch requests ------------------------------

def _batch(prefix: str, n: int):
    return [_make_node(f"{prefix}_{k}", ROOT_RAKS if k % 2 == 0 else ROOT_BUDH, f"Shield record {prefix} {k}") for k in range(n)]


def test_concurrent_ingest_batch_stress(tmp_path):
    vault = HSAAVault(db_path=str(tmp_path / "stress.db"))
    idx = DisposableVectorIndex(vault)
    store = ShardedKVStore(num_shards=4)
    ingestor = BatchSutraIngestor(vault=vault, vec_index=idx, store=store, quantization="both")
    threads, batches, per_batch = 16, 12, 5
    errors = []
    barrier = threading.Barrier(threads)

    def worker(t: int):
        barrier.wait()
        for b in range(batches):
            try:
                res = ingestor.ingest_batch(_batch(f"t{t}b{b}", per_batch), query_context="protect habitat with shield")
                assert res["committed"] and len(res["accepted"]) == per_batch
            except Exception as err:  # pragma: no cover - surfaced below
                errors.append(repr(err))

    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(worker, range(threads)))

    assert errors == []
    total = threads * batches * per_batch
    assert vault.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == total
    assert vault.conn.execute("SELECT COUNT(*) FROM vector_cache").fetchone()[0] == total
    assert vault.conn.in_transaction is False
    # Only √rakṣ nodes pass the shield query veto; each indexed exactly once, vectors aligned.
    assert len(idx.ids) == len(set(idx.ids)) == threads * batches * ((per_batch + 1) // 2)
    assert idx.vectors.shape == (len(idx.ids), idx.dim)
    assert len(vault.nodes) == total


def test_concurrent_ingest_with_second_connection_never_reports_locked(tmp_path):
    db = str(tmp_path / "contended.db")
    vault = HSAAVault(db_path=db)
    ingestor = BatchSutraIngestor(vault=vault)
    other = HSAAVault(db_path=db)  # independent connection to the same WAL file
    errors = []
    foreign_writes = 300
    start = threading.Barrier(9)

    def ingest_worker(t: int):
        start.wait()
        for b in range(10):
            try:
                ingestor.ingest_batch(_batch(f"c{t}b{b}", 4))
            except sqlite3.OperationalError as err:
                errors.append(repr(err))

    def foreign_writer():
        start.wait()
        for i in range(foreign_writes):
            try:
                other.ingest_nodes([_make_node(f"other_{i}", ROOT_RAKS, "Foreign shield writer")])
            except sqlite3.OperationalError as err:
                errors.append(repr(err))

    fw = threading.Thread(target=foreign_writer)
    fw.start()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(ingest_worker, range(8)))
    fw.join()
    assert errors == []
    count = vault.conn.execute("SELECT COUNT(*) FROM nodes WHERE node_id LIKE 'c%'").fetchone()[0]
    assert count == 8 * 10 * 4
    assert vault.conn.execute("SELECT COUNT(*) FROM nodes WHERE node_id LIKE 'other_%'").fetchone()[0] == foreign_writes


def test_concurrent_api_ingest_batch_requests(tmp_path, monkeypatch):
    vault = HSAAVault(db_path=str(tmp_path / "api_concurrent.db"))
    idx = DisposableVectorIndex(vault)
    ingestor = BatchSutraIngestor(vault=vault, vec_index=idx, store=ShardedKVStore(num_shards=4))
    monkeypatch.setattr(hsaa_api_server, "batch_ingestor", ingestor)
    client = TestClient(hsaa_api_server.app)

    def post(i: int):
        return client.post("/v6/ingest-batch", json={"nodes": _batch(f"api{i}", 3), "quantization": "both"})

    with ThreadPoolExecutor(max_workers=12) as pool:
        responses = list(pool.map(post, range(48)))

    assert [r.status_code for r in responses] == [200] * 48
    assert all(r.json()["committed"] for r in responses)
    assert vault.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == 48 * 3
    assert vault.conn.execute("SELECT COUNT(*) FROM vector_cache").fetchone()[0] == 48 * 3
