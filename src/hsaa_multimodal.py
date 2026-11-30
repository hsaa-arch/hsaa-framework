from typing import Dict, List, Any, Optional
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex


class MultimodalMediaAdapter:
    """Extends HSAAVault to index images (bounding boxes) and videos (temporal clips) via Tier 0-2 trees."""

    def __init__(self, vault: HSAAVault, vec_index: DisposableVectorIndex):
        self.vault = vault
        self.vec_index = vec_index

    def register_image_tree(
        self,
        media_uri: str,
        nodes: List[Dict[str, Any]],
        regions: Optional[Dict[str, List[float]]] = None,
        source_caption: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Attaches external image URI and normalized [x1, y1, x2, y2] bounding boxes to Pāṇinian nodes."""
        regions = regions or {}
        enriched = []
        for raw in nodes:
            node = dict(raw)
            node["media_ref"] = {
                "modality": "image",
                "uri": media_uri,
                "bbox": regions.get(node["node_id"], [0.0, 0.0, 1.0, 1.0]),
            }
            enriched.append(node)
        res = self.vault.ingest_nodes(enriched, source_text=source_caption)
        self.vec_index.rebuild()
        return {"modality": "image", "media_uri": media_uri, **res}

    def register_video_tree(
        self,
        media_uri: str,
        nodes: List[Dict[str, Any]],
        timestamps: Optional[Dict[str, Dict[str, float]]] = None,
        source_transcript: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Attaches external video URI and chapter/event [start_sec, end_sec] ranges to Pāṇinian nodes."""
        timestamps = timestamps or {}
        enriched = []
        for raw in nodes:
            node = dict(raw)
            span = timestamps.get(node["node_id"], {"start_sec": 0.0, "end_sec": 0.0})
            node["media_ref"] = {
                "modality": "video",
                "uri": media_uri,
                "start_sec": span["start_sec"],
                "end_sec": span["end_sec"],
            }
            enriched.append(node)
        res = self.vault.ingest_nodes(enriched, source_text=source_transcript)
        self.vec_index.rebuild()
        return {"modality": "video", "media_uri": media_uri, **res}

    def zoom_to_media_clip(self, node_id: str, hook_index: int = 0) -> Dict[str, Any]:
        """Deterministically traverses a root hook and returns exact image bbox or video timestamp pointer."""
        hop = self.vault.zoom(node_id, hook_index)
        target = hop["target_node"]
        return {
            "from_node": node_id,
            "concept": hop["hook"].get("concept"),
            "target_node_id": target["node_id"],
            "literal_meaning": target["literal_meaning"],
            "media_pointer": target.get("media_ref", {"modality": "text"}),
      }
      
