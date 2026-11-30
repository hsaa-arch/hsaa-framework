import re
from collections import deque
from typing import Dict, List, Any, Optional
from src.hsaa_prototype import HSAAVault, DhatuOntology
from src.hsaa_hyperscale import SambandhaBridgeGraph, ShardedKVStore


class UniversalOmniRootMesh:
    """Unified Zero-Schema, Image/Video-Frame OCR, Star-Hub, Emergent-Root & O(1) OmniRoot Mesh."""

    def __init__(self, vault: HSAAVault, graph: Optional[SambandhaBridgeGraph] = None, sharded_store: Optional[ShardedKVStore] = None, max_peers_per_tag: int = 256):
        self.vault = vault
        self.graph = graph or SambandhaBridgeGraph()
        self.sharded_store = sharded_store
        self.max_peers_per_tag = max_peers_per_tag
        self.concept_index: Dict[str, List[str]] = {}
        self.dhatu_index: Dict[str, List[str]] = {}

    @staticmethod
    def _compress_seed(text: str, max_words: int = 10) -> str:
        return " ".join([w for w in re.split(r"\s+", (text or "").strip()) if w][:max_words])

    @staticmethod
    def _extract_tags(text: str, fallback: str = "general") -> List[str]:
        words = re.findall(r"[a-zA-Z]{4,}", (text or "").lower())
        return list(dict.fromkeys(words[:6])) or [fallback]

    def ingest_as_omni_root(self, node_id: str, raw_content: str, domain: str, concept_tags: List[str], dhatu_hint: str = "√kṛ (to do / transform)", media_ref: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Compresses any text, image, or video-frame item into a Tier-0 OmniRoot with O(1) cross-domain links."""
        root = DhatuOntology.canonicalize(dhatu_hint, f"{domain} {' '.join(concept_tags)} {raw_content}")
        compressed = self._compress_seed(raw_content, max_words=10)
        norm_tags = sorted({t.strip().lower() for t in concept_tags if t.strip()} | {domain.strip().lower()})
        node = {
            "node_id": node_id, "tier": 0, "tier_label": "OmniRoot", "domain": domain, "dhatu_root": root,
            "sanskrit_sutra": "सर्वं मूलरूपेण संक्षिप्तं परस्परं च प्रत्यक्षं सम्बद्धम्।",
            "transliteration": "Sarvaṃ mūla-rūpeṇa saṃkṣiptaṃ parasparaṃ ca pratyakṣaṃ sambaddham.",
            "literal_meaning": compressed, "full_payload": raw_content, "concept_tags": norm_tags, "hooks": [],
        }
        if media_ref:
            node["media_ref"] = media_ref
        self.vault.nodes[node_id] = node
        self.dhatu_index.setdefault(root, [])
        if node_id not in self.dhatu_index[root]:
            self.dhatu_index[root].append(node_id)
        for tag in norm_tags:
            peers = self.concept_index.setdefault(tag, [])
            for peer_id in peers[: self.max_peers_per_tag]:
                if peer_id != node_id:
                    self.graph.link(node_id, f"omni:{tag}", peer_id, tag)
                    self.graph.link(peer_id, f"omni:{tag}", node_id, tag)
            if node_id not in peers and len(peers) < self.max_peers_per_tag:
                peers.append(node_id)
        if self.sharded_store is not None:
            self.sharded_store.put_node(node)
        return {"node_id": node_id, "compressed_seed": compressed, "dhatu_root": root, "connected_tags": norm_tags}

    def auto_ingest_unstructured(self, node_id: str, messy_text: str, domain: str = "unstructured") -> Dict[str, Any]:
        """Zero-Schema Ingestion: dump raw messy text/PDF chunks directly with zero manual tags or schema setup."""
        return self.ingest_as_omni_root(node_id, messy_text, domain=domain, concept_tags=self._extract_tags(messy_text))

    def ingest_image_text_as_omni_root(self, node_id: str, image_uri: str, extracted_ocr_text: str, bbox: Optional[List[float]] = None, domain: str = "image_text") -> Dict[str, Any]:
        """Closes the image-vs-text gap: distills OCR/screenshot text into a lightweight O(1) token root once."""
        media_ref = {"modality": "image_text", "uri": image_uri, "bbox": bbox or [0.0, 0.0, 1.0, 1.0]}
        return self.ingest_as_omni_root(node_id, extracted_ocr_text, domain=domain, concept_tags=self._extract_tags(extracted_ocr_text, "image_text"), media_ref=media_ref)

    def ingest_video_frame_text_as_omni_root(self, node_id: str, video_uri: str, timestamp_sec: float, extracted_frame_text: str, frame_index: Optional[int] = None, bbox: Optional[List[float]] = None, domain: str = "video_frame_text") -> Dict[str, Any]:
        """Closes the video-frame-vs-text gap: distills video frame OCR/subtitles into an O(1) token root with timestamp."""
        media_ref = {"modality": "video_frame_text", "uri": video_uri, "timestamp_sec": float(timestamp_sec), "frame_index": frame_index, "bbox": bbox or [0.0, 0.0, 1.0, 1.0]}
        return self.ingest_as_omni_root(node_id, extracted_frame_text, domain=domain, concept_tags=self._extract_tags(extracted_frame_text, "video_frame_text"), media_ref=media_ref)

    def weave_existing_vault(self) -> Dict[str, int]:
        """Promotes all existing vault nodes into interconnected O(1) OmniRoots so nothing stands alone."""
        woven = 0
        for nid, node in list(self.vault.nodes.items()):
            self.auto_ingest_unstructured(nid, node.get("full_payload") or node.get("literal_meaning", ""), node.get("domain", "unified"))
            woven += 1
        return {"omni_roots_woven": woven, "total_concept_channels": len(self.concept_index)}

    def synthesize_emergent_root(self, meta_node_id: str, connected_node_ids: List[str], synthesis_concept: str) -> Dict[str, Any]:
        """Mints a new Tier-0 √dhātu meta-root unifying multiple connected roots into one O(1) entry point."""
        valid = [self.vault.nodes[nid] for nid in connected_node_ids if nid in self.vault.nodes]
        if len(valid) < 2:
            raise ValueError("At least two existing nodes are required to synthesize an emergent root.")
        emergent_root = DhatuOntology.canonicalize(valid[0].get("dhatu_root", "√kṛ (to do / transform)"), synthesis_concept)
        res = self.ingest_as_omni_root(meta_node_id, f"Unified {synthesis_concept} bridging {len(valid)} roots.", domain="emergent_synthesis", concept_tags=self._extract_tags(synthesis_concept, "synthesis"), dhatu_hint=emergent_root)
        self.vault.nodes[meta_node_id]["hooks"] = [{"sanskrit_stem": "शाखासम्बन्धः", "transliteration": "Śākhā-sambandhaḥ", "concept": n["node_id"], "target_node_id": n["node_id"]} for n in valid]
        return {**res, "bridged_roots": [n["node_id"] for n in valid]}

    def omni_jump(self, node_id: str, filter_tag: Optional[str] = None, include_full_nuance: bool = True) -> List[Dict[str, Any]]:
        """Direct O(1) jump across domains, automatically returning full_payload & media_ref so nuance is preserved."""
        if node_id not in self.vault.nodes:
            raise KeyError(f"Unknown OmniRoot '{node_id}'")
        seen, results = set(), []
        for b in self.graph.bridges.get(node_id, []):
            tid = b["target_node_id"]
            if filter_tag and b["shared_concept"] != filter_tag.lower():
                continue
            if tid in self.vault.nodes and tid not in seen:
                seen.add(tid)
                target = self.vault.nodes[tid]
                item = {"target_node_id": tid, "domain": target.get("domain", "unified"), "via_concept": b["shared_concept"], "compressed_seed": target["literal_meaning"]}
                if include_full_nuance:
                    item["full_payload"] = target.get("full_payload", target["literal_meaning"])
                if "media_ref" in target:
                    item["media_ref"] = target["media_ref"]
                results.append(item)
        return results

    def find_cross_tree_path(self, start_node_id: str, goal_node_id: str, max_hops: int = 6) -> Optional[List[Dict[str, str]]]:
        """Bounded BFS shortest-path finder across OmniRoots, bridges, and vertical root hooks."""
        if start_node_id == goal_node_id:
            return [{"node_id": start_node_id, "via": "origin"}]
        visited, queue = {start_node_id}, deque([[{"node_id": start_node_id, "via": "origin"}]])
        while queue:
            path = queue.popleft()
            if len(path) > max_hops:
                continue
            curr = path[-1]["node_id"]
            neighbors = [(b["target_node_id"], b["relation"]) for b in self.graph.bridges.get(curr, [])]
            neighbors.extend((h["target_node_id"], f"hook:{h.get('concept', '')}") for h in self.vault.nodes.get(curr, {}).get("hooks", []))
            for nxt, rel in neighbors:
                if nxt in self.vault.nodes and nxt not in visited:
                    new_path = path + [{"node_id": nxt, "via": rel}]
                    if nxt == goal_node_id:
                        return new_path
                    visited.add(nxt)
                    queue.append(new_path)
        return None
          
