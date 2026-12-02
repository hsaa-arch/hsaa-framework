import time
from typing import Dict, List, Any, Optional
import numpy as np
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex


class DynamicMicroBatcher:
    """Micro-batches concurrent queries and incremental Tier-0 embeddings for low-latency throughput."""

    def __init__(self, vault: HSAAVault, index: Optional[DisposableVectorIndex] = None, max_batch_size: int = 16):
        self.vault = vault
        self.index = index or DisposableVectorIndex(vault)
        self.max_batch_size = max_batch_size
        self.queue: List[Dict[str, Any]] = []

    def enqueue_query(self, query_id: str, query_text: str, top_k: int = 3) -> None:
        self.queue.append({"query_id": query_id, "query_text": query_text, "top_k": top_k})

    def flush_queries(self) -> List[Dict[str, Any]]:
        batch = self.queue[:self.max_batch_size]
        self.queue = self.queue[self.max_batch_size:]
        results = []
        for item in batch:
            t0 = time.perf_counter()
            hits = self.index.search(item["query_text"], top_k=item["top_k"])
            results.append({
                "query_id": item["query_id"],
                "matches": hits,
                "latency_us": round((time.perf_counter() - t0) * 1_000_000, 3),
            })
        return results

    def ingest_batch(self, nodes: List[Dict[str, Any]], source_text: str = "") -> Dict[str, Any]:
        res = self.vault.ingest_nodes(nodes, source_text=source_text)
        for nid in res.get("accepted", []):
            node = self.vault.get_node_from_sqlite(nid)
            if node and node.get("tier") == 0:
                self.index.add_node(nid)
        return res


class Int8EmbeddingQuantizer:
    """Symmetric Int8 scalar quantizer compressing float32 embeddings by 4x with cosine fidelity."""

    @staticmethod
    def quantize(vec: np.ndarray) -> Dict[str, Any]:
        arr = np.asarray(vec, dtype=np.float32)
        max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
        scale = max_abs / 127.0 if max_abs > 0 else 1.0
        q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        return {"quantized": q, "scale": scale, "compression_ratio": 4.0}

    @staticmethod
    def dequantize(payload: Dict[str, Any]) -> np.ndarray:
        return payload["quantized"].astype(np.float32) * float(payload["scale"])


class BinaryHammingQuantizer:
    """1-bit sign-threshold binary quantizer achieving 32x RAM compression with fast Hamming similarity."""

    @staticmethod
    def quantize(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        return np.packbits((arr >= 0).astype(np.uint8))

    @staticmethod
    def hamming_similarity(bits_a: np.ndarray, bits_b: np.ndarray) -> float:
        xor = np.bitwise_xor(bits_a, bits_b)
        dist = int(sum(bin(int(b)).count("1") for b in xor))
        total_bits = max(bits_a.size * 8, 1)
        return round(1.0 - (dist / total_bits), 4)
        
