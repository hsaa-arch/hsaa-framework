import re
from typing import Dict, List, Any, Optional
from src.hsaa_prototype import HSAAVault, DhatuOntology


def compress_to_omni_root(text: str, max_words: int = 10) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    words = clean.split()
    return " ".join(words[:max_words])


class UniversalOmniRootMesh:
    """Promotes text, pre-extracted image OCR & video-frame OCR into dynamic Pāṇinian OmniRoots with O(1) wormholes."""

    def __init__(self, vault: HSAAVault):
        self.vault = vault
        self.concept_index: Dict[str, List[str]] = {}
        self.dhatu_index: Dict[str, List[str]] = {}

    def ingest_as_omni_root(self, node_id: str, raw_payload: str, domain: str = "general", concept_tags: Optional[List[str]] = None, root_hint: str = "", media_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        seed = compress_to_omni_root(raw_payload, max_words=10)
        root = DhatuOntology.canonicalize(root_hint or domain, f"{domain} {raw_payload}")
        tags = sorted(set((concept_tags or []) + [domain.lower()]))
        syn = DhatuOntology.synthesize_paninian_sutra(root, domain, raw_payload)

        related_ids: List[str] = []
        for t in tags:
            for existing in self.concept_index.get(t, []):
                if existing != node_id and existing not in related_ids:
                    related_ids.append(existing)
        for existing in self.dhatu_index.get(root, []):
            if existing != node_id and existing not in related_ids:
                related_ids.append(existing)

        hooks = [{"hook_type": "omni_jump", "target_node_id": rid, "semantic_label": f"Cross-domain jump -> {rid}"} for rid in related_ids]
        node = {
            "node_id": node_id, "tier": 0, "dhatu_root": root,
            "sanskrit_sutra": syn["sanskrit_sutra"],
            "transliteration": syn["transliteration"],
            "karaka_role": syn["karaka_role"],
            "literal_meaning": seed, "full_payload": raw_payload,
            "domain": domain, "concept_tags": tags, "media_meta": media_meta or {}, "hooks": hooks,
        }
        self.vault.ingest_nodes([node])

        for rid in related_ids:
            peer = self.vault.get_node_from_sqlite(rid)
            if peer and not any(h["target_node_id"] == node_id for h in peer.get("hooks", [])):
                peer.setdefault("hooks", []).append({"hook_type": "omni_jump", "target_node_id": node_id, "semantic_label": f"Cross-domain jump -> {node_id}"})
                self.vault._persist(peer)

        for t in tags:
            self.concept_index.setdefault(t, []).append(node_id)
        self.dhatu_index.setdefault(root, []).append(node_id)
        return {"node_id": node_id, "omni_root_seed": seed, "dhatu_root": root, "karaka_role": syn["karaka_role"], "connected_roots": related_ids}

    def auto_ingest_unstructured(self, node_id: str, raw_text: str, domain: str = "general") -> Dict[str, Any]:
        words = [w.lower() for w in re.findall(r"[a-zA-Z0-9]{4,}", raw_text or "")]
        auto_tags = list(dict.fromkeys(words))[:6] or [domain.lower()]
        return self.ingest_as_omni_root(node_id, raw_text, domain=domain, concept_tags=auto_tags)

    def ingest_image_text_as_omni_root(self, node_id: str, image_uri: str, ocr_text: str, bbox: Optional[List[float]] = None, domain: str = "image_ocr") -> Dict[str, Any]:
        words = [w.lower() for w in re.findall(r"[a-zA-Z0-9]{4,}", ocr_text or "")]
        tags = list(dict.fromkeys(["image", "ocr"] + words[:5]))
        return self.ingest_as_omni_root(node_id, ocr_text, domain=domain, concept_tags=tags, media_meta={"modality": "image_ocr", "uri": image_uri, "bbox": bbox or [0.0, 0.0, 1.0, 1.0]})

    def ingest_video_frame_text_as_omni_root(self, node_id: str, video_uri: str, timestamp_sec: float, ocr_text: str, bbox: Optional[List[float]] = None, domain: str = "video_ocr") -> Dict[str, Any]:
        words = [w.lower() for w in re.findall(r"[a-zA-Z0-9]{4,}", ocr_text or "")]
        tags = list(dict.fromkeys(["video", "ocr"] + words[:5]))
        return self.ingest_as_omni_root(node_id, ocr_text, domain=domain, concept_tags=tags, media_meta={"modality": "video_frame_ocr", "uri": video_uri, "timestamp_sec": float(timestamp_sec), "bbox": bbox or [0.0, 0.0, 1.0, 1.0]})

    def omni_jump(self, source_node_id: str, include_full_nuance: bool = True) -> List[Dict[str, Any]]:
        src = self.vault.get_node_from_sqlite(source_node_id)
        if not src:
            raise KeyError(f"OmniRoot '{source_node_id}' not found.")
        results = []
        for idx, hook in enumerate(src.get("hooks", [])):
            target = self.vault.zoom(source_node_id, idx)
            entry = {"target_node_id": target["node_id"], "domain": target.get("domain", "general"), "omni_root_seed": target["literal_meaning"], "dhatu_root": target["dhatu_root"], "karaka_role": target.get("karaka_role", ""), "media_meta": target.get("media_meta", {})}
            if include_full_nuance:
                entry["full_payload"] = target.get("full_payload", target["literal_meaning"])
            results.append(entry)
        return results

    def synthesize_emergent_root(self, new_meta_id: str, source_node_ids: List[str], synthesis_statement: str) -> Dict[str, Any]:
        combined_tags: List[str] = ["emergent_synthesis"]
        for nid in source_node_ids:
            n = self.vault.get_node_from_sqlite(nid)
            if n:
                combined_tags.extend(n.get("concept_tags", []))
        return self.ingest_as_omni_root(new_meta_id, synthesis_statement, domain="emergent_meta", concept_tags=combined_tags)
        
