import json
import re
from typing import Dict, List, Any, Tuple

class SchemaValidator:
    """Automated gatekeeper verifying Pāṇinian structural and Unicode integrity."""
    DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
    DHATU_RE = re.compile(r"^√\S+")

    @classmethod
    def validate_node(cls, node: Dict[str, Any], all_ids: set) -> Tuple[bool, List[str]]:
        errors = []
        required = ["node_id", "tier", "tier_label", "dhatu_root", "sanskrit_sutra", "transliteration", "literal_meaning", "hooks"]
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

    def ingest_nodes(self, nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
        candidate_ids = set(self.nodes.keys()) | {n["node_id"] for n in nodes if "node_id" in n}
        accepted, rejected = [], []
        for node in nodes:
            valid, errs = SchemaValidator.validate_node(node, candidate_ids)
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
    print("Ingestion audit:", vault.ingest_nodes(sample))
    vec = DisposableVectorIndex(vault)
    print("Search ('subatomic computation'):", vec.search("subatomic computation"))
    print("Deterministic Zoom:", vault.zoom("qc_t0_root", 0)["target_node"]["literal_meaning"])
  
