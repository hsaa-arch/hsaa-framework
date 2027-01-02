import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter
from typing import Dict, List, Any, Tuple, Optional, Protocol


class KVClusterDriver(Protocol):
    """Pluggable driver interface for multi-server clusters (Redis, TiKV, PostgreSQL, ScyllaDB)."""

    def get_node(self, shard_id: int, node_id: str) -> Optional[Dict[str, Any]]: ...
    def put_node(self, shard_id: int, node_id: str, node: Dict[str, Any]) -> None: ...


class RedisClusterAdapter:
    """Drop-in multi-server network KV adapter for Redis / Valkey / DragonflyDB clusters."""

    def __init__(self, redis_client: Any, namespace: str = "hsaa"):
        self.client = redis_client
        self.ns = namespace

    def get_node(self, shard_id: int, node_id: str) -> Optional[Dict[str, Any]]:
        raw = self.client.hget(f"{self.ns}:shard:{shard_id}", node_id)
        return json.loads(raw) if raw else None

    def put_node(self, shard_id: int, node_id: str, node: Dict[str, Any]) -> None:
        self.client.hset(f"{self.ns}:shard:{shard_id}", node_id, json.dumps(node, ensure_ascii=False))


class ShardedKVStore:
    """Consistent-hash sharded KV store supporting local WAL shards or 100+ server cloud clusters."""

    def __init__(
        self,
        num_shards: int = 16,
        base_dir: Optional[str] = None,
        cluster_driver: Optional[KVClusterDriver] = None,
    ):
        self.num_shards = num_shards
        self.cluster_driver = cluster_driver
        self.shards: List[Dict[str, Dict[str, Any]]] = [{} for _ in range(num_shards)]
        self.conns: List[Optional[sqlite3.Connection]] = [None] * num_shards
        if base_dir and cluster_driver is None:
            for i in range(num_shards):
                conn = sqlite3.connect(f"{base_dir}/hsaa_shard_{i}.db", check_same_thread=False)
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("CREATE TABLE IF NOT EXISTS kv (node_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
                conn.commit()
                self.conns[i] = conn
                for nid, raw in conn.execute("SELECT node_id, payload FROM kv").fetchall():
                    self.shards[i][nid] = json.loads(raw)

    def _shard_for(self, routing_key: str) -> int:
        digest = hashlib.blake2b(routing_key.encode("utf-8"), digest_size=4).digest()
        return int.from_bytes(digest, "big") % self.num_shards

    def put(self, node: Dict[str, Any]) -> int:
        rk = node.get("dhatu_root", node["node_id"])
        sid = self._shard_for(rk)
        self.shards[sid][node["node_id"]] = node
        if self.cluster_driver is not None:
            self.cluster_driver.put_node(sid, node["node_id"], node)
        elif self.conns[sid] is not None:
            self.conns[sid].execute(
                "INSERT OR REPLACE INTO kv (node_id, payload) VALUES (?, ?)",
                (node["node_id"], json.dumps(node, ensure_ascii=False)),
            )
            self.conns[sid].commit()
        return sid

    def get(self, node_id: str, dhatu_hint: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if self.cluster_driver is not None and dhatu_hint:
            sid = self._shard_for(dhatu_hint)
            remote = self.cluster_driver.get_node(sid, node_id)
            if remote is not None:
                self.shards[sid][node_id] = remote
                return remote
        for sid, shard in enumerate(self.shards):
            if node_id in shard:
                return shard[node_id]
            if self.cluster_driver is not None:
                remote = self.cluster_driver.get_node(sid, node_id)
                if remote is not None:
                    shard[node_id] = remote
                    return remote
        return None


class TemporalVersionManager:
    """Tracks valid-time windows and superseding chains so agents always retrieve current truth."""

    def __init__(self, store: ShardedKVStore):
        self.store = store

    def supersede(self, old_node_id: str, new_node: Dict[str, Any], effective_ts: Optional[float] = None) -> Dict[str, Any]:
        now = effective_ts or time.time()
        old = self.store.get(old_node_id)
        if old:
            old["valid_until"] = now
            old["superseded_by"] = new_node["node_id"]
            self.store.put(old)
        new_node.setdefault("valid_from", now)
        new_node["valid_until"] = None
        new_node["supersedes"] = old_node_id
        self.store.put(new_node)
        return {"superseded": old_node_id, "active_node": new_node["node_id"], "effective_ts": now}

    @staticmethod
    def is_active(node: Dict[str, Any], at_ts: Optional[float] = None) -> bool:
        t = at_ts or time.time()
        v_from = node.get("valid_from", 0.0)
        v_until = node.get("valid_until")
        return v_from <= t and (v_until is None or t < v_until)

    def get_active_bridges(self, node_id: str, at_ts: Optional[float] = None) -> List[Dict[str, Any]]:
        t = at_ts or time.time()
        return [
            {**b, "target_node": self.store.get(b["target_node_id"])}
            for b in self.bridges.get(node_id, [])
            if self.store.get(b["target_node_id"]) and self.is_active(self.store.get(b["target_node_id"]), t)
        ]
        

class QuantizedHybridRRFIndex:
    """Int8 Scalar-Quantized Dense Vectors + Sparse BM25 fused via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, dim: int = 128, rrf_k: int = 60):
        self.dim = dim
        self.rrf_k = rrf_k
        self.docs: Dict[str, str] = {}
        self.q_vecs: Dict[str, List[int]] = {}
        self.df: Counter = Counter()

    def _quantize_embed(self, text: str) -> List[int]:
        vec = [0.0] * self.dim
        for tok in re.findall(r"[a-z0-9_-]+", text.lower()):
            h = hashlib.sha256(tok.encode("utf-8")).digest()
            vec[int.from_bytes(h[:4], "big") % self.dim] += 1.0 if (h[-1] & 1) == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [max(-127, min(127, int(round((v / norm) * 127)))) for v in vec]

    def add(self, node_id: str, text: str):
        self.docs[node_id] = text
        self.q_vecs[node_id] = self._quantize_embed(text)
        self.df.clear()
        for doc in self.docs.values():
            for tok in set(re.findall(r"[a-z0-9_-]+", doc.lower())):
                self.df[tok] += 1

    def search_rrf(self, query: str, store: ShardedKVStore, top_k: int = 3) -> List[Tuple[str, float]]:
        q_tokens = re.findall(r"[a-z0-9_-]+", query.lower())
        q_vec = self._quantize_embed(query)
        n_docs = max(1, len(self.docs))

        dense_scores, bm25_scores = [], []
        for nid, doc in self.docs.items():
            node = store.get(nid)
            if node and not TemporalVersionManager.is_active(node):
                continue
            d_sim = sum(a * b for a, b in zip(q_vec, self.q_vecs[nid]))
            dense_scores.append((nid, d_sim))

            tf = Counter(re.findall(r"[a-z0-9_-]+", doc.lower()))
            b_sc = sum(
                math.log(1 + (n_docs - self.df[t] + 0.5) / (self.df[t] + 0.5)) * (tf[t] * 2.5) / (tf[t] + 1.5)
                for t in q_tokens if t in tf
            )
            bm25_scores.append((nid, b_sc))

        dense_rank = {nid: r + 1 for r, (nid, _) in enumerate(sorted(dense_scores, key=lambda x: x[1], reverse=True))}
        bm25_rank = {nid: r + 1 for r, (nid, _) in enumerate(sorted(bm25_scores, key=lambda x: x[1], reverse=True))}

        fused = []
        for nid in dense_rank:
            rrf = (1.0 / (self.rrf_k + dense_rank[nid])) + (1.0 / (self.rrf_k + bm25_rank[nid]))
            fused.append((nid, round(rrf, 5)))
        fused.sort(key=lambda x: x[1], reverse=True)
        return fused[:top_k]
        
class SambandhaBridgeGraph:
    """Cross-tree Pāṇinian sambandha relational bridge graph."""

    def __init__(self):
        self.edges: Dict[str, List[Dict[str, str]]] = {}

    def link(self, from_node_id: str, to_node_id: str, relation: str = "sambandha") -> List[Dict[str, str]]:
        self.edges.setdefault(from_node_id, []).append({"target_node_id": to_node_id, "relation": relation})
        return self.edges[from_node_id]

    def get_bridges(self, node_id: str) -> List[Dict[str, str]]:
        return self.edges.get(node_id, [])
        
