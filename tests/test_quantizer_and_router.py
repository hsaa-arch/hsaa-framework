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
    routed = router.route_query("protect with thermal shield", top_k=1, auto_zoom_depth=0)
    assert routed["matches"][0]["payload"]["node_id"] == "t1"
