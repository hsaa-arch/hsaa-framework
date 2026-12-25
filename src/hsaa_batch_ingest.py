import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.hsaa_batch_quantizer import BinaryHammingQuantizer, Int8EmbeddingQuantizer
from src.hsaa_hyperscale import ShardedKVStore
from src.hsaa_prototype import (
    DhatuOntology,
    DisposableVectorIndex,
    EntailmentGuard,
    HSAAVault,
    PaninianConstraintVeto,
    SchemaValidator,
)

_VALID_QUANTIZATION_MODES = {"int8", "binary", "both"}
_KARAKA_TAG_RE = re.compile(r"\[([^\]]+)\]")


def _resolve_karaka_role(node: Dict[str, Any]) -> str:
    explicit = (node.get("karaka_role") or "").strip()
    if explicit:
        return explicit
    match = _KARAKA_TAG_RE.search(node.get("sanskrit_sutra") or "")
    if match:
        return match.group(1).strip()
    entry = DhatuOntology.ROOTS.get(node.get("dhatu_root") or "")
    return entry[2] if entry else ""


class BatchSutraIngestor:
    """Transactional SQLite WAL bulk ingestor with automatic PaninianConstraintVeto tagging
    and Int8 (4x) / Binary (32x) vector quantization.
    """

    def __init__(
        self,
        vault: HSAAVault,
        vec_index: Optional[DisposableVectorIndex] = None,
        store: Optional[ShardedKVStore] = None,
        quantization: str = "both",
    ):
        mode = (quantization or "").strip().lower()
        if mode not in _VALID_QUANTIZATION_MODES:
            raise ValueError(f"Unsupported quantization mode '{quantization}'. Allowed: {sorted(_VALID_QUANTIZATION_MODES)}")
        self.vault = vault
        self.vec_index = vec_index or DisposableVectorIndex(vault)
        self.store = store
        self.quantization = mode
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        self.vault.conn.execute(
            "CREATE TABLE IF NOT EXISTS vector_cache ("
            "node_id TEXT PRIMARY KEY, "
            "mode TEXT NOT NULL, "
            "int8_json TEXT, "
            "binary_hex TEXT)"
        )
        self.vault.conn.commit()

    def _quantize_node(self, node: Dict[str, Any], mode: str) -> Tuple[Optional[str], Optional[str], Dict[str, Any]]:
        text = f"{node.get('dhatu_root', '')} {node.get('literal_meaning', '')}"
        vec = self.vec_index._embed(text)
        int8_json: Optional[str] = None
        binary_hex: Optional[str] = None
        meta: Dict[str, Any] = {"mode": mode}

        if mode in {"int8", "both"}:
            q8 = Int8EmbeddingQuantizer.quantize(vec)
            int8_payload = {
                "values": q8["quantized"].tolist(),
                "scale": float(q8["scale"]),
                "compression_ratio": float(q8["compression_ratio"]),
            }
            int8_json = json.dumps(int8_payload)
            meta["int8"] = int8_payload

        if mode in {"binary", "both"}:
            bits = BinaryHammingQuantizer.quantize(vec)
            binary_hex = bits.tobytes().hex()
            meta["binary"] = {"hex": binary_hex, "compression_ratio": 32.0}

        return int8_json, binary_hex, meta

    def get_quantized_vector(self, node_id: str) -> Optional[Dict[str, Any]]:
        row = self.vault.conn.execute(
            "SELECT mode, int8_json, binary_hex FROM vector_cache WHERE node_id = ?",
            (node_id,),
        ).fetchone()
        if not row:
            return None
        mode, int8_json, binary_hex = row
        result: Dict[str, Any] = {"node_id": node_id, "mode": mode}
        if int8_json is not None:
            parsed = json.loads(int8_json)
            result["int8"] = {
                "quantized": np.asarray(parsed["values"], dtype=np.int8),
                "scale": parsed["scale"],
                "compression_ratio": parsed["compression_ratio"],
            }
        if binary_hex is not None:
            result["binary"] = {
                "bits": np.frombuffer(bytes.fromhex(binary_hex), dtype=np.uint8),
                "hex": binary_hex,
                "compression_ratio": 32.0,
            }
        return result

    def ingest_batch(
        self,
        nodes: List[Dict[str, Any]],
        source_text: str = "",
        query_context: Optional[str] = None,
        quantization: Optional[str] = None,
        atomic: bool = False,
    ) -> Dict[str, Any]:
        """Validates, veto-tags, quantizes, and commits a batch in one SQLite WAL transaction."""
        mode = (quantization or self.quantization).strip().lower()
        if mode not in _VALID_QUANTIZATION_MODES:
            raise ValueError(f"Unsupported quantization mode '{mode}'. Allowed: {sorted(_VALID_QUANTIZATION_MODES)}")

        t0 = time.perf_counter()
        accepted_nodes: List[Dict[str, Any]] = []
        accepted_ids: List[str] = []
        rejected: List[Dict[str, Any]] = []
        veto_flagged: List[Dict[str, Any]] = []
        node_rows: List[Tuple[str, int, str, str]] = []
        vec_rows: List[Tuple[str, str, Optional[str], Optional[str]]] = []

        for raw in nodes:
            if not isinstance(raw, dict) or not raw.get("node_id"):
                rejected.append({"node_id": None if not isinstance(raw, dict) else raw.get("node_id"), "reason": "Missing node_id."})
                continue

            ok_schema, msg_schema = SchemaValidator.validate_node(raw)
            if not ok_schema:
                rejected.append({"node_id": raw.get("node_id"), "reason": msg_schema})
                continue

            if source_text:
                ok_ent, score = EntailmentGuard.verify_ingestion_entailment(source_text, raw.get("literal_meaning", ""))
                if not ok_ent:
                    rejected.append({"node_id": raw.get("node_id"), "reason": f"Entailment rejected ({score})"})
                    continue

            node = dict(raw)
            if not node.get("karaka_role"):
                node["karaka_role"] = _resolve_karaka_role(node)

            veto_query = query_context if query_context is not None else node.get("literal_meaning", "")
            ok_veto, veto_reason = PaninianConstraintVeto.evaluate_retrieval(veto_query, node)
            node["paninian_veto"] = {
                "tag": "VERIFIED" if ok_veto else "VETOED",
                "verified": ok_veto,
                "reason": veto_reason,
                "query_context": query_context or "",
            }
            if not ok_veto:
                veto_flagged.append({"node_id": node["node_id"], "reason": veto_reason})

            int8_json, binary_hex, q_meta = self._quantize_node(node, mode)
            node["quantized_vector"] = q_meta

            nid = node["node_id"]
            accepted_nodes.append(node)
            accepted_ids.append(nid)
            node_rows.append((nid, int(node.get("tier", 0)), node.get("dhatu_root", ""), json.dumps(node)))
            vec_rows.append((nid, mode, int8_json, binary_hex))

        compression_ratios: Dict[str, float] = {}
        if mode in {"int8", "both"}:
            compression_ratios["int8"] = 4.0
        if mode in {"binary", "both"}:
            compression_ratios["binary"] = 32.0

        if atomic and rejected:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "accepted": [],
                "rejected": rejected,
                "veto_flagged": [],
                "quantization": mode,
                "quantized_count": 0,
                "compression_ratios": compression_ratios,
                "committed": False,
                "rolled_back": True,
                "elapsed_ms": elapsed_ms,
                "throughput_nodes_per_sec": 0.0,
            }

        # Single atomic SQLite WAL transaction for both canonical nodes and quantized vectors.
        conn = self.vault.conn
        try:
            conn.execute("BEGIN IMMEDIATE")
            if node_rows:
                conn.executemany(
                    "INSERT INTO nodes (node_id, tier, dhatu_root, payload_json) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(node_id) DO UPDATE SET "
                    "tier=excluded.tier, dhatu_root=excluded.dhatu_root, payload_json=excluded.payload_json",
                    node_rows,
                )
                conn.executemany(
                    "INSERT INTO vector_cache (node_id, mode, int8_json, binary_hex) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(node_id) DO UPDATE SET "
                    "mode=excluded.mode, int8_json=excluded.int8_json, binary_hex=excluded.binary_hex",
                    vec_rows,
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        # Update in-memory caches strictly after successful SQLite WAL commit.
        for node in accepted_nodes:
            nid = node["node_id"]
            self.vault.nodes[nid] = node
            if self.store is not None:
                self.store.put(node)
            if node.get("tier") == 0 and node["paninian_veto"]["verified"]:
                self.vec_index.add_node(nid)

        elapsed_s = max(time.perf_counter() - t0, 1e-9)
        return {
            "accepted": accepted_ids,
            "rejected": rejected,
            "veto_flagged": veto_flagged,
            "quantization": mode,
            "quantized_count": len(vec_rows),
            "compression_ratios": compression_ratios,
            "committed": True,
            "rolled_back": False,
            "elapsed_ms": round(elapsed_s * 1000.0, 3),
            "throughput_nodes_per_sec": round(len(accepted_ids) / elapsed_s, 1),
        }
