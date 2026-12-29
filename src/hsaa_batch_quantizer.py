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
    """1-bit sign-threshold binary quantizer achieving 32x RAM compression with fast Hamming similarity.

    Bit ``i`` is ``1`` iff ``vec[i] > 0`` (strict sign threshold: zero and negative components map
    to ``0``). Bits are packed big-endian with ``np.packbits``; when ``dim`` is not a multiple of 8
    the trailing pad bits are always ``0``, and ``dim`` must be passed to ``unpack`` /
    ``hamming_distance`` / ``hamming_similarity`` so padding never counts toward the result.
    """

    @staticmethod
    def sign_bits(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32).ravel()
        return (arr > 0).astype(np.uint8)

    @staticmethod
    def quantize(vec: np.ndarray) -> np.ndarray:
        return np.packbits(BinaryHammingQuantizer.sign_bits(vec))

    @staticmethod
    def unpack(bits: np.ndarray, dim: int) -> np.ndarray:
        packed = np.asarray(bits, dtype=np.uint8).ravel()
        if dim < 0 or (dim + 7) // 8 != packed.size:
            raise ValueError(f"dim={dim} incompatible with {packed.size} packed bytes.")
        return np.unpackbits(packed, count=dim)

    @staticmethod
    def _check_pair(bits_a: np.ndarray, bits_b: np.ndarray, dim: Optional[int]) -> int:
        a = np.asarray(bits_a, dtype=np.uint8).ravel()
        b = np.asarray(bits_b, dtype=np.uint8).ravel()
        if a.shape != b.shape:
            raise ValueError(f"Packed bit vectors differ in length ({a.size} vs {b.size} bytes).")
        if dim is None:
            return a.size * 8
        dim = int(dim)
        if dim < 0 or (dim + 7) // 8 != a.size:
            raise ValueError(f"dim={dim} incompatible with {a.size} packed bytes.")
        return dim

    @staticmethod
    def hamming_distance(bits_a: np.ndarray, bits_b: np.ndarray, dim: Optional[int] = None) -> int:
        total = BinaryHammingQuantizer._check_pair(bits_a, bits_b, dim)
        xor = np.bitwise_xor(np.asarray(bits_a, dtype=np.uint8).ravel(), np.asarray(bits_b, dtype=np.uint8).ravel())
        return int(np.unpackbits(xor, count=total).sum())

    @staticmethod
    def hamming_similarity(bits_a: np.ndarray, bits_b: np.ndarray, dim: Optional[int] = None) -> float:
        total = BinaryHammingQuantizer._check_pair(bits_a, bits_b, dim)
        dist = BinaryHammingQuantizer.hamming_distance(bits_a, bits_b, dim)
        return round(1.0 - (dist / max(total, 1)), 4)
