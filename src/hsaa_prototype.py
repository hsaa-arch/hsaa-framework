import hashlib
import json
import math
import re
import sqlite3
import time
from typing import Dict, List, Any, Tuple, Optional, Callable

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import faiss
except ImportError:  # pragma: no cover
    faiss = None

try:
    from sentence_transformers import SentenceTransformer, CrossEncoder
except ImportError:  # pragma: no cover
    SentenceTransformer = None
    CrossEncoder = None


class DhatuOntology:
    """Canonical concept-to-dhātu lookup registry preventing root drift across distributed distillers."""

    CANONICAL_ROOTS: Dict[str, str] = {
        "compute": "√gaṇ (to compute)",
        "algorithm": "√gaṇ (to compute)",
        "quantum": "√gaṇ (to compute)",
        "state": "√sthā (to exist / stand)",
        "superposition": "√sthā (to exist / stand)",
        "stability": "√sthā (to exist / stand)",
        "knowledge": "√budh (to awaken / know)",
        "ai": "√budh (to awaken / know)",
        "intelligence": "√budh (to awaken / know)",
        "memory": "√smṛ (to remember / retain)",
        "archive": "√smṛ (to remember / retain)",
        "preserve": "√rakṣ (to protect / preserve)",
        "security": "√rakṣ (to protect / preserve)",
        "transform": "√kṛ (to do / transform)",
        "energy": "√kṛ (to do / transform)",
        "network": "√vah (to carry / transmit)",
        "communication": "√vah (to carry / transmit)",
        "genetics": "√jan (to generate / originate)",
        "evolution": "√jan (to generate / originate)",
    }

    @classmethod
    def canonicalize(cls, dhatu_root: str, concept_hint: str = "") -> str:
        """Maps domain concepts or loose roots to a standardized canonical √dhātu entry."""
        hint_tokens = re.findall(r"[a-z]+", f"{dhatu_root} {concept_hint}".lower())
        for tok in hint_tokens:
            if tok in cls.CANONICAL_ROOTS:
                return cls.CANONICAL_ROOTS[tok]
        return dhatu_root.strip()


class EntailmentGuard:
    """Closed-loop neuro-symbolic verifier (DeBERTa Cross-Encoder NLI + lexical grounding fallback)."""

    _nli_model = None
    _nli_attempted = False

    @classmethod
    def _get_nli(cls):
        if not cls._nli_attempted:
            cls._nli_attempted = True
            if CrossEncoder is not None:
                try:
                    cls._nli_model = CrossEncoder("cross-encoder/nli-deberta-v3-small")
                except Exception:
                    cls._nli_model = None
        return cls._nli_model

    @staticmethod
    def _tokenize(text: str) -> set:
        stopwords = {"the", "a", "an", "is", "are", "in", "of", "to", "and", "via", "at", "that"}
        return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in stopwords}

    @classmethod
    def verify_ingestion_entailment(
        cls, source_text: str, literal_meaning: str, min_overlap: float = 0.45
    ) -> Tuple[bool, float]:
        """Verifies distilled node meaning against source using DeBERTa NLI or token grounding."""
        nli = cls._get_nli()
        if nli is not None:
            logits = nli.predict([(source_text, literal_meaning)])[0]
            # cross-encoder/nli-deberta-v3-small label order: [contradiction, entailment, neutral]
            exps = [math.exp(float(x)) for x in logits]
            entail_prob = exps[1] / sum(exps)
            return entail_prob >= 0.70, round(entail_prob, 3)

        src_tokens = cls._tokenize(source_text)
        node_tokens = cls._tokenize(literal_meaning)
        if not node_tokens:
            return False, 0.0
        grounding_score = len(src_tokens & node_tokens) / len(node_tokens)
        return grounding_score >= min_overlap, round(grounding_score, 3)

    @classmethod
    def verify_grounded_synthesis(
        cls, cited_claims: List[Dict[str, str]], vault_nodes: Dict[str, Dict[str, Any]], min_overlap: float = 0.40
    ) -> Tuple[bool, List[str]]:
        """Enforces citation-locked synthesis: every output claim must cite and entail a retrieved node."""
        errors = []
        for idx, item in enumerate(cited_claims):
            nid = item.get("node_id")
            claim = item.get("claim", "")
            if nid not in vault_nodes:
                errors.append(f"Claim {idx}: Unknown cited node_id '{nid}'.")
                continue
            ok, score = cls.verify_ingestion_entailment(vault_nodes[nid]["literal_meaning"], claim, min_overlap)
            if not ok:
                errors.append(f"Claim {idx}: Unsupported extrapolation (entailment={score}) for node '{nid}'.")
        return len(errors) == 0, errors


class SchemaValidator:
    """Automated gatekeeper verifying Pāṇinian structural and Unicode integrity."""
    DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
    DHATU_RE = re.compile(r"^√\S+")

    @classmethod
    def validate_node(
        cls, node: Dict[str, Any], all_ids: set, source_text: Optional[str] = None
    ) -> Tuple[bool, List[str]]:
        errors = []
        required = [
            "node_id", "tier", "tier_label", "dhatu_root",
            "sanskrit_sutra", "transliteration", "literal_meaning", "hooks"
        ]
        for field in required:
            if field not in node:
                errors.append(f"Missing required field: {field}")
        if errors:
            return False, errors

        if not cls.DEVANAGARI_RE.search(node["sanskrit_sutra"]):
            errors.append(f"{node['node_id']}: sanskrit_sutra must contain Devanagari script.")
        if not cls.DHATU_RE.match(node["dhatu_root"]):
            errors.append(f"{node['node_id']}: dhatu_root must begin with '√'.")

        words = node["sanskrit_sutra"].split()
        if node["tier"] == 0 and len(words) > 16:
            errors.append(f"{node['node_id']}: Tier 0 Sūtra exceeds 16-word compression limit ({len(words)} words).")
        if node["tier"] == 0 and not node["hooks"]:
            errors.append(f"{node['node_id']}: Tier 0 Sūtra must include at least one drill-down root hook.")

        if source_text:
            grounded, score = EntailmentGuard.verify_ingestion_entailment(source_text, node["literal_meaning"])
            if not grounded:
                errors.append(f"{node['node_id']}: Failed ingestion entailment check (score={score}).")

        for hook in node["hooks"]:
            target = hook.get("target_node_id")
            if target == node["node_id"]:
                errors.append(f"{node['node_id']}: Circular self-reference in hook '{hook.get('sanskrit_stem')}'.")
            if target not in all_ids:
                errors.append(f"{node['node_id']}: Dangling hook target '{target}' not found in vault.")

        return len(errors) == 0, errors


class HSAAVault:
    """Layer A: Persistent WAL Key-Value Pāṇinian Symbolic Core."""
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self._conn: Optional[sqlite3.Connection] = None
        if db_path:
            self._conn = sqlite3.connect(db_path, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS hsaa_kv (node_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
            )
            self._conn.commit()
            self._load_from_disk()

    def _load_from_disk(self):
        if self._conn is None:
            return
        cur = self._conn.execute("SELECT node_id, payload FROM hsaa_kv")
        for nid, raw in cur.fetchall():
            self.nodes[nid] = json.loads(raw)

    def _persist_node(self, node: Dict[str, Any]):
        if self._conn is None:
            return
        self._conn.execute(
            "INSERT OR REPLACE INTO hsaa_kv (node_id, payload) VALUES (?, ?)",
            (node["node_id"], json.dumps(node, ensure_ascii=False)),
        )
        self._conn.commit()

    def ingest_nodes(
        self, nodes: List[Dict[str, Any]], source_text: Optional[str] = None, normalize_dhatu: bool = True
    ) -> Dict[str, Any]:
        candidate_ids = set(self.nodes.keys()) | {n["node_id"] for n in nodes if "node_id" in n}
        accepted, rejected = [], []
        for raw_node in nodes:
            node = dict(raw_node)
            if normalize_dhatu and "dhatu_root" in node:
                node["dhatu_root"] = DhatuOntology.canonicalize(
                    node["dhatu_root"], node.get("literal_meaning", "")
                )
            valid, errs = SchemaValidator.validate_node(node, candidate_ids, source_text=source_text)
            if valid:
                self.nodes[node["node_id"]] = node
                self._persist_node(node)
                accepted.append(node["node_id"])
            else:
                rejected.append({"node_id": node.get("node_id", "unknown"), "errors": errs})
        return {"accepted": accepted, "rejected": rejected}

    def zoom(self, node_id: str, hook_index: int = 0) -> Dict[str, Any]:
        node = self.nodes.get(node_id)
        if not node:
            raise KeyError(f"Node '{node_id}' not found.")
        if hook_index >= len(node["hooks"]):
            raise IndexError(f"Hook index {hook_index} out of range for '{node_id}'.")
        hook = node["hooks"][hook_index]
        return {"from_node": node_id, "hook": hook, "target_node": self.nodes[hook["target_node_id"]]}


class DisposableVectorIndex:
    """Layer B: Billion-Scale Disposable ANN Index (FAISS HNSW + Dense Neural Embeddings)."""
    def __init__(self, vault: HSAAVault, model_name: str = "all-MiniLM-L6-v2", dim: int = 384, hnsw_m: int = 32):
        self.vault = vault
        self.model_name = model_name
        self.dim = dim
        self.hnsw_m = hnsw_m
        self.encoder = SentenceTransformer(model_name) if SentenceTransformer is not None else None
        self.ann_engine = "faiss-hnsw" if (faiss is not None and np is not None) else "dense-exact-l2"
        enc_label = f"sentence-transformers:{model_name}" if self.encoder else f"hashed-dense-l2:{dim}d"
        self.backend = f"{self.ann_engine}+{enc_label}"
        self.node_ids: List[str] = []
        self.vectors: List[List[float]] = []
        self.faiss_index = None
        self.rebuild()

    def _embed(self, texts: List[str]) -> List[List[float]]:
        if self.encoder is not None:
            embs = self.encoder.encode(texts, normalize_embeddings=True)
            return embs.tolist()
        result = []
        for text in texts:
            vec = [0.0] * self.dim
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if (digest & 1) == 0 else -1.0
                vec[idx] += sign
            norm = sum(v * v for v in vec) ** 0.5
            result.append([v / norm for v in vec] if norm > 0 else vec)
        return result

    @staticmethod
    def _cosine_sim(a: List[float], b: List[float]) -> float:
        if np is not None:
            return float(np.dot(a, b))
        return sum(x * y for x, y in zip(a, b))

    def rebuild(self):
        self.node_ids.clear()
        self.vectors.clear()
        self.faiss_index = None
        tier0_items = [
            (nid, f"{node['literal_meaning']} | {node['dhatu_root']}")
            for nid, node in self.vault.nodes.items()
            if node["tier"] == 0
        ]
        if not tier0_items:
            return
        self.node_ids = [nid for nid, _ in tier0_items]
        self.vectors = self._embed([txt for _, txt in tier0_items])
        if faiss is not None and np is not None:
            mat = np.array(self.vectors, dtype="float32")
            index = faiss.IndexHNSWFlat(mat.shape, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            index.add(mat)
            self.faiss_index = index

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        if not self.node_ids:
            return []
        q_vec = self._embed([query])
        if self.faiss_index is not None and np is not None:
            q_mat = np.array([q_vec], dtype="float32")
            k = min(top_k, len(self.node_ids))
            scores, indices = self.faiss_index.search(q_mat, k)
            return [
                (self.node_ids[idx], round(float(sc), 4))
                for sc, idx in zip(scores, indices)
                if idx != -1 and sc > 0.0
            ]
        scored = [
            (nid, round(self._cosine_sim(q_vec, vec), 4))
            for nid, vec in zip(self.node_ids, self.vectors)
        ]
        scored.sort(key=lambda x: x, reverse=True)
        return [item for item in scored[:top_k] if item > 0.0]


class TieredDistillationRouter:
    """Cost-optimized batch distiller: 7B local extraction first, frontier LLM only on rejections."""
    def __init__(self, vault: HSAAVault, vec_index: DisposableVectorIndex):
        self.vault = vault
        self.vec_index = vec_index

    def distill_batch(
        self,
        passages: List[Dict[str, str]],
        small_model_fn: Callable[[str], List[Dict[str, Any]]],
        frontier_model_fn: Optional[Callable[[str, List[str]], List[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        stats = {"total_passages": len(passages), "small_model_accepted": 0, "frontier_escalated": 0, "rejected": []}
        for item in passages:
            src = item["text"]
            draft_nodes = small_model_fn(src)
            res = self.vault.ingest_nodes(draft_nodes, source_text=src)
            if not res["rejected"]:
                stats["small_model_accepted"] += 1
            elif frontier_model_fn is not None:
                stats["frontier_escalated"] += 1
                err_msgs = [e for r in res["rejected"] for e in r["errors"]]
                repaired_nodes = frontier_model_fn(src, err_msgs)
                retry_res = self.vault.ingest_nodes(repaired_nodes, source_text=src)
                if retry_res["rejected"]:
                    stats["rejected"].extend(retry_res["rejected"])
            else:
                stats["rejected"].extend(res["rejected"])
        self.vec_index.rebuild()
        return stats


class HybridMemoryRouter:
    """Routes volatile live streams to an ephemeral TTL cache and lasting facts into HSAAVault."""
    def __init__(self, vault: HSAAVault, vec_index: DisposableVectorIndex):
        self.vault = vault
        self.vec_index = vec_index
        self.ephemeral_cache: Dict[str, Dict[str, Any]] = {}

    def ingest_event(
        self,
        event_id: str,
        is_volatile_stream: bool,
        payload: Any,
        ttl_seconds: int = 300,
        source_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        if is_volatile_stream:
            self.ephemeral_cache[event_id] = {
                "payload": payload,
                "expires_at": time.time() + ttl_seconds,
            }
            return {"routed_to": "ephemeral_stream_cache", "event_id": event_id, "ttl_seconds": ttl_seconds}
        res = self.vault.ingest_nodes(payload, source_text=source_text)
        self.vec_index.rebuild()
        return {"routed_to": "hsaa_permanent_vault", **res}

    def query_hybrid(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        now = time.time()
        self.ephemeral_cache = {k: v for k, v in self.ephemeral_cache.items() if v["expires_at"] > now}
        q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        live_hits = [
            {"event_id": eid, "payload": entry["payload"]}
            for eid, entry in self.ephemeral_cache.items()
            if q_tokens & set(re.findall(r"[a-z0-9]+", json.dumps(entry["payload"]).lower()))
        ]
        vault_hits = [
            {"node_id": nid, "score": sc, "node": self.vault.nodes[nid]}
            for nid, sc in self.vec_index.search(query, top_k=top_k)
        ]
        return {"live_stream_hits": live_hits, "permanent_vault_hits": vault_hits}


if __name__ == "__main__":
    source = (
        "Subatomic particles use simultaneous dual-state superposition and entanglement "
        "to accomplish complex computation swiftly; an unmeasured particle exists in both states at the same time."
    )
    sample = [
        {
            "node_id": "qc_t0_root",
            "tier": 0,
            "tier_label": "Sūtra",
            "dhatu_root": "√gaṇ (to compute)",
            "sanskrit_sutra": "सूक्ष्मकणः युगपत्-द्विभाव-सम्बन्धाभ्यां जटिलगणनां शीघ्रं साधयति।",
            "transliteration": "Sūkṣma-kaṇaḥ yugapat-dvibhāva-sambandhābhyāṃ jaṭila-gaṇanāṃ śīghraṃ sādhayati.",
            "literal_meaning": "A subatomic particle, via simultaneous dual-state and entanglement, swiftly accomplishes complex computation.",
            "hooks": [{"sanskrit_stem": "युगपत्-द्विभाव", "transliteration": "Yugapat-dvibhāva", "concept": "Superposition", "target_node_id": "qc_t1_superposition"}]
        },
        {
            "node_id": "qc_t1_superposition",
            "tier": 1,
            "tier_label": "Vṛtti",
            "dhatu_root": "√sthā (to exist / stand)",
            "sanskrit_sutra": "अमापितः सूक्ष्मकणः एकस्मिन् एव काले उभयोः स्थित्योः तिष्ठति।",
            "transliteration": "Amāpitaḥ sūkṣma-kaṇaḥ ekasmin eva kāle ubhayoḥ sthityoḥ tiṣṭhati.",
            "literal_meaning": "An unmeasured subatomic particle exists in both states at the very same time.",
            "hooks": []
        }
    ]
    vault = HSAAVault(db_path="hsaa_vault.db")
    index = DisposableVectorIndex(vault)
    router = HybridMemoryRouter(vault, index)
    print("v6.0 NLI + Persistent Ingest:", router.ingest_event("qc_batch_1", False, sample, source_text=source))
    print("v6.0 Backend:", index.backend)
        
