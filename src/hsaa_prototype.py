import json
import re
from typing import Dict, List, Any, Tuple, Optional


class EntailmentGuard:
    """Closed-loop neuro-symbolic verifier preventing distillation and synthesis hallucinations."""

    @staticmethod
    def _tokenize(text: str) -> set:
        stopwords = {"the", "a", "an", "is", "are", "in", "of", "to", "and", "via", "at", "that"}
        return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in stopwords}

    @classmethod
    def verify_ingestion_entailment(
        cls, source_text: str, literal_meaning: str, min_overlap: float = 0.45
    ) -> Tuple[bool, float]:
        """Verifies that distilled node meaning is grounded in the original source passage."""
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
                errors.append(f"Claim {idx}: Unsupported extrapolation (grounding={score}) for node '{nid}'.")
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
    """Layer A: Permanent Pāṇinian Symbolic Core."""
    def __init__(self):
        self.nodes: Dict[str, Dict[str, Any]] = {}

    def ingest_nodes(self, nodes: List[Dict[str, Any]], source_text: Optional[str] = None) -> Dict[str, Any]:
        candidate_ids = set(self.nodes.keys()) | {n["node_id"] for n in nodes if "node_id" in n}
        accepted, rejected = [], []
        for node in nodes:
            valid, errs = SchemaValidator.validate_node(node, candidate_ids, source_text=source_text)
            if valid:
                self.nodes[node["node_id"]] = node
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
    """Layer B: Lightweight disposable lexical/vector search index over Tier-0 Sūtras."""
    def __init__(self, vault: HSAAVault):
        self.vault = vault
        self.index: Dict[str, set] = {}
        self.rebuild()

    def rebuild(self):
        self.index.clear()
        for nid, node in self.vault.nodes.items():
            if node["tier"] == 0:
                text = f"{node['literal_meaning']} {node['transliteration']}".lower()
                self.index[nid] = set(re.findall(r"[a-z]+", text))

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, int]]:
        q_tokens = set(re.findall(r"[a-z]+", query.lower()))
        scored = [(nid, len(q_tokens & tokens)) for nid, tokens in self.index.items()]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [item for item in scored[:top_k] if item[1] > 0]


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
    vault = HSAAVault()
    print("v4.1 Grounded Ingestion Audit:", vault.ingest_nodes(sample, source_text=source))
    synthesis_check = EntailmentGuard.verify_grounded_synthesis(
        [{"node_id": "qc_t1_superposition", "claim": "An unmeasured subatomic particle exists in both states simultaneously."}],
        vault.nodes
    )
    print("v4.1 Citation-Locked Synthesis Check:", synthesis_check)
        
