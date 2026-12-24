from typing import Dict, List, Any, Optional
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex

SUPPORTED_AUDIO_CATEGORIES = {
    "voice",
    "instrument_sound",
    "background_sound",
    "sound_effects",
    "animal_sound",
    "music",
    "tunes",
    "other_sound",
}


class MultimodalMediaAdapter:
    """Extends HSAAVault to index images (bboxes), videos (clips), and multi-track audio features."""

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

    def register_audio_tree(
        self,
        media_uri: str,
        nodes: List[Dict[str, Any]],
        acoustic_events: Optional[Dict[str, Dict[str, Any]]] = None,
        source_summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Indexes multi-layer audio features (voice, instrument, music, tunes, SFX, animal, background, other)."""
        acoustic_events = acoustic_events or {}
        enriched = []
        for raw in nodes:
            node = dict(raw)
            ev = acoustic_events.get(node["node_id"], {})
            category = ev.get("sound_category", "other_sound")
            if category not in SUPPORTED_AUDIO_CATEGORIES:
                category = "other_sound"
            node["media_ref"] = {
                "modality": "audio",
                "uri": media_uri,
                "sound_category": category,
                "start_sec": float(ev.get("start_sec", 0.0)),
                "end_sec": float(ev.get("end_sec", 0.0)),
                "acoustic_tags": ev.get("acoustic_tags", []),
                "source_label": ev.get("source_label", ""),
            }
            enriched.append(node)
        res = self.vault.ingest_nodes(enriched, source_text=source_summary)
        self.vec_index.rebuild()
        return {"modality": "audio", "media_uri": media_uri, **res}

    def zoom_to_media_clip(self, node_id: str, hook_index: int = 0) -> Dict[str, Any]:
        """Deterministically traverses a root hook and returns exact image, video, or audio pointer."""
        target = self.vault.zoom(node_id, hook_index)
        parent = self.vault.get_node_from_sqlite(node_id) or {}
        hook = parent.get("hooks", [])[hook_index] if hook_index < len(parent.get("hooks", [])) else {}
        return {
            "from_node": node_id,
            "concept": hook.get("concept"),
            "target_node_id": target["node_id"],
            "literal_meaning": target["literal_meaning"],
            "media_pointer": target.get("media_ref", {"modality": "text"}),
        }
        
