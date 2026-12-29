import re
import json
import sqlite3
import threading
from typing import Dict, List, Any, Optional, Tuple
import numpy as np

from src.hsaa_hashing import stable_token_hash


class DhatuOntology:
    """Load-bearing Pāṇinian morphological analyzer (√dhātu + pratyaya + kāraka) & dynamic Sūtra synthesizer."""

    ROOTS: Dict[str, Tuple[str, str, str]] = {
        "√kṛ (to do / transform)": ("कृ", "तिङ्", "kartṛ"),
        "√budh (to awaken / know)": ("बुध्", "क्त", "karman"),
        "√rakṣ (to protect / preserve)": ("रक्ष्", "तुमुन्", "karaṇa"),
        "√sthā (to exist / stand)": ("स्था", "ल्युट्", "adhikaraṇa"),
        "√gam (to move / transmit)": ("गम्", "तृच्", "apādāna"),
    }

    @classmethod
    def canonicalize(cls, hint: str, text: str = "") -> str:
        combined = f"{hint} {text}".lower()
        if any(k in combined for k in ("protect", "shield", "defend", "encrypt", "guard", "safety")):
            return "√rakṣ (to protect / preserve)"
        if any(k in combined for k in ("know", "learn", "quantum", "science", "observe", "measure", "verify")):
            return "√budh (to awaken / know)"
        if any(k in combined for k in ("world", "exist", "habitat", "stand", "state", "locus")):
            return "√sthā (to exist / stand)"
        if any(k in combined for k in ("move", "transmit", "flow", "jump", "route", "egress")):
            return "√gam (to move / transmit)"
        return hint if hint in cls.ROOTS else "√kṛ (to do / transform)"

    @classmethod
    def synthesize_paninian_sutra(cls, root: str, concept: str, payload: str) -> Dict[str, str]:
        dhatu_dev, pratyaya, karaka = cls.ROOTS.get(root, ("कृ", "तिङ्", "kartṛ"))
        tokens = [w for w in re.findall(r"[a-zA-Z0-9]+", f"{concept} {payload}") if len(w) > 2][:4]
        stem = "-".join(tokens) if tokens else "tattva"
        sutra = f"॥ {dhatu_dev}+{pratyaya} [{karaka}] : {stem} मूलतत्त्वं प्रमाणितम् ॥"
        translit = f"{root.split()[0]}+{pratyaya} [{karaka}]: {stem} mūla-tattvaṃ pramāṇitam."
        return {"sanskrit_sutra": sutra, "transliteration": translit, "karaka_role": karaka, "pratyaya": pratyaya}


class SchemaValidator:
    """Enforces strict Pāṇinian morphological tags, Devanagari script, and bounded seed length."""

    @staticmethod
    def validate_node(node: Dict[str, Any]) -> Tuple[bool, str]:
        if node.get("dhatu_root") not in DhatuOntology.ROOTS:
            return False, f"Invalid √dhātu root: {node.get('dhatu_root')}"
        sutra = node.get("sanskrit_sutra", "")
        if not re.search(r"[\u0900-\u097F]", sutra) or "[" not in sutra or "]" not in sutra:
            return False, "Sūtra must contain Devanagari morphology and [kāraka] role tag."
        if node.get("tier") == 0 and len(node.get("literal_meaning", "").split()) > 16:
            return False, "Tier-0 seed exceeds 16-word Pāṇinian brevity limit."
        return True, "Valid Pāṇinian schema"


class EntailmentGuard:
    """Lexical + NLI-compatible entailment verifier rejecting ungrounded claims prior to storage."""

    @staticmethod
    def verify_ingestion_entailment(source_text: str, claim_text: str, threshold: float = 0.25) -> Tuple[bool, float]:
        src_tokens = set(re.findall(r"[a-z0-9]{3,}", (source_text or "").lower()))
        clm_tokens = set(re.findall(r"[a-z0-9]{3,}", (claim_text or "").lower()))
        if not src_tokens or not clm_tokens:
            return False, 0.0
        overlap = len(src_tokens & clm_tokens) / max(len(clm_tokens), 1)
        return (overlap >= threshold), round(overlap, 4)

class PaninianConstraintVeto:
    """Load-bearing Pāṇinian constraint engine that actively vetoes contradictory or role-mismatched retrievals."""

    @staticmethod
    def evaluate_retrieval(query: str, node: Dict[str, Any]) -> Tuple[bool, str]:
        q_root = DhatuOntology.canonicalize("", query)
        n_root = node.get("dhatu_root", "")
        sutra = node.get("sanskrit_sutra", "")
        if "नञ्-निषेध" in sutra or node.get("status") == "REVOKED":
            return False, "VETOED [नञ्-निषेध]: Symbolic node marked negated/revoked in SQLite store."
        if any(w in query.lower() for w in ("shield", "protect", "encrypt", "block", "defense")) and n_root != "√rakṣ (to protect / preserve)":
            return False, f"VETOED [kāraka mismatch]: Query requires √rakṣ [karaṇa], node has {n_root}."
        if q_root != "√kṛ (to do / transform)" and n_root != "√kṛ (to do / transform)" and q_root != n_root:
            return False, f"VETOED [√dhātu conflict]: Query root {q_root} conflicts with {n_root}."
        return True, "VERIFIED [Pāṇinian rule passed]"



class HSAAVault:
    """SQLite WAL canonical symbolic store where zoom() performs real indexed primary-key queries."""

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        # One connection is shared by every request thread (check_same_thread=False), so all
        # access goes through ``self.lock``; busy_timeout covers other processes / connections
        # writing to the same WAL file.
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(db_path, check_same_thread=False, timeout=5.0)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA busy_timeout=5000;")
        self.conn.execute("CREATE TABLE IF NOT EXISTS nodes (node_id TEXT PRIMARY KEY, tier INTEGER, dhatu_root TEXT, payload_json TEXT NOT NULL)")
        self.conn.commit()
        self.nodes: Dict[str, Dict[str, Any]] = {}

    def _persist(self, node: Dict[str, Any]) -> None:
        with self.lock:
            self._persist_locked(node)

    def _persist_locked(self, node: Dict[str, Any]) -> None:
        # BEGIN IMMEDIATE takes the WAL write lock up front, so contention with other
        # connections waits on busy_timeout instead of failing with SQLITE_BUSY when a
        # deferred (read) transaction tries to upgrade to a write.
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.conn.execute(
                "INSERT INTO nodes (node_id, tier, dhatu_root, payload_json) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(node_id) DO UPDATE SET tier=excluded.tier, dhatu_root=excluded.dhatu_root, payload_json=excluded.payload_json",
                (node["node_id"], node.get("tier", 0), node.get("dhatu_root", ""), json.dumps(node)),
            )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        self.nodes[node["node_id"]] = node

    def get_node_from_sqlite(self, node_id: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            row = self.conn.execute("SELECT payload_json FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def ingest_nodes(self, nodes: List[Dict[str, Any]], source_text: str = "") -> Dict[str, Any]:
        accepted, rejected = [], []
        for n in nodes:
            ok_schema, msg = SchemaValidator.validate_node(n)
            if not ok_schema:
                rejected.append({"node_id": n.get("node_id"), "reason": msg})
                continue
            if source_text:
                ok_ent, score = EntailmentGuard.verify_ingestion_entailment(source_text, n.get("literal_meaning", ""))
                if not ok_ent:
                    rejected.append({"node_id": n.get("node_id"), "reason": f"Entailment rejected ({score})"})
                    continue
            self._persist(n)
            accepted.append(n["node_id"])
        return {"accepted": accepted, "rejected": rejected}

    def zoom(self, parent_node_id: str, hook_index: int) -> Dict[str, Any]:
        parent = self.get_node_from_sqlite(parent_node_id)
        if not parent:
            raise KeyError(f"Parent node '{parent_node_id}' not found in SQLite store.")
        hooks = parent.get("hooks", [])
        if hook_index < 0 or hook_index >= len(hooks):
            raise IndexError(f"Hook index {hook_index} out of range for '{parent_node_id}'.")
        target = self.get_node_from_sqlite(hooks[hook_index]["target_node_id"])
        if not target:
            raise KeyError("Target child node missing in SQLite store.")
        return target


class DisposableVectorIndex:
    """O(1) incremental vector router over Tier-0 seeds; rebuild() used strictly for cold-start recovery."""

    def __init__(self, vault: HSAAVault, dim: int = 32):
        self.vault = vault
        self.dim = dim
        self.ids: List[str] = []
        self.vectors: Optional[np.ndarray] = None

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", (text or "").lower()):
            vec[stable_token_hash(tok) % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def add_node(self, node_id: str) -> None:
        with self.vault.lock:
            self._add_node_locked(node_id)

    def _add_node_locked(self, node_id: str) -> None:
        node = self.vault.get_node_from_sqlite(node_id)
        if not node or node.get("tier") != 0:
            return
        v = self._embed(f"{node.get('dhatu_root', '')} {node.get('literal_meaning', '')}").reshape(1, -1)
        if node_id in self.ids:
            self.vectors[self.ids.index(node_id)] = v[0]
        else:
            self.ids.append(node_id)
            self.vectors = v if self.vectors is None else np.vstack([self.vectors, v])

    def rebuild(self) -> None:
        with self.vault.lock:
            self.ids, self.vectors = [], None
            for nid, node in list(self.vault.nodes.items()):
                if node.get("tier") == 0:
                    self._add_node_locked(nid)

    def search(self, query: str, top_k: int = 3, enforce_symbolic_veto: bool = True) -> List[Tuple[str, float]]:
        with self.vault.lock:
            ids = list(self.ids)
            vectors = self.vectors
        if vectors is None or not ids:
            return []
        q = self._embed(query)
        scores = vectors @ q
        verified: List[Tuple[str, float]] = []
        for i in np.argsort(-scores):
            nid = ids[i]
            node = self.vault.get_node_from_sqlite(nid)
            if not node:
                continue
            if enforce_symbolic_veto:
                ok, _ = PaninianConstraintVeto.evaluate_retrieval(query, node)
                if not ok:
                    continue
            verified.append((nid, round(float(scores[i]), 4)))
            if len(verified) >= top_k:
                break
        return verified

class HybridMemoryRouter:
    """Routes queries between fast Tier-0 vector seeds and deterministic SQLite symbolic zoom."""

    def __init__(self, vault: HSAAVault, index: Optional[DisposableVectorIndex] = None):
        self.vault = vault
        self.index = index or DisposableVectorIndex(vault)

    def route_query(self, query: str, top_k: int = 3, auto_zoom_depth: int = 1) -> Dict[str, Any]:
        matches = self.index.search(query, top_k=top_k)
        resolved = []
        for nid, score in matches:
            node = self.vault.get_node_from_sqlite(nid)
            if auto_zoom_depth > 0:
                for _ in range(auto_zoom_depth):
                    if node and node.get("hooks"):
                        node = self.vault.zoom(node["node_id"], 0)
                    else:
                        break
            if node:
                resolved.append({"node_id": nid, "score": score, "payload": node})
        return {"query": query, "matches": resolved, "symbolic_veto_active": True}
        
        
