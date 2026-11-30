from typing import Dict, List, Any, Optional
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex

VALID_GENDERS = {"male", "female", "non_binary", "neutral"}
VALID_AGES = {"child", "teen", "adult", "elderly"}
VALID_PITCHES = {"very_low", "low", "medium", "high", "very_high"}
VALID_EMOTIONS = {
    "neutral", "calm", "joyful", "excited", "sad", "angry",
    "fearful", "suspenseful", "whisper", "authoritative", "emotional",
}


class ProductionStudioDirector:
    """Manages character bibles, vocal synthesis profiles, scene direction, and emotional cues in HSAA."""

    def __init__(self, vault: HSAAVault, vec_index: DisposableVectorIndex):
        self.vault = vault
        self.vec_index = vec_index
        self.characters: Dict[str, Dict[str, Any]] = {}

    def register_character(
        self,
        character_id: str,
        name: str,
        gender: str,
        age_group: str,
        base_pitch: str,
        archetype: str,
        vocal_notes: str = "",
    ) -> Dict[str, Any]:
        """Stores a persistent character bible & voice profile so vocal traits stay consistent across scenes."""
        profile = {
            "character_id": character_id,
            "name": name,
            "gender": gender if gender in VALID_GENDERS else "neutral",
            "age_group": age_group if age_group in VALID_AGES else "adult",
            "base_pitch": base_pitch if base_pitch in VALID_PITCHES else "medium",
            "archetype": archetype,
            "vocal_notes": vocal_notes,
        }
        self.characters[character_id] = profile
        return profile

    def direct_scene_tree(
        self,
        media_uri: str,
        nodes: List[Dict[str, Any]],
        direction_cues: Dict[str, Dict[str, Any]],
        scene_summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Attaches directorial blocking, camera/lighting notes, and character emotion/pitch cues to nodes."""
        enriched = []
        for raw in nodes:
            node = dict(raw)
            cue = direction_cues.get(node["node_id"], {})
            char_id = cue.get("character_id")
            char_profile = self.characters.get(char_id, {})

            emotion = cue.get("emotion", "neutral")
            if emotion not in VALID_EMOTIONS:
                emotion = "neutral"

            pitch_override = cue.get("pitch", char_profile.get("base_pitch", "medium"))
            if pitch_override not in VALID_PITCHES:
                pitch_override = "medium"

            node["production_cue"] = {
                "media_uri": media_uri,
                "start_sec": float(cue.get("start_sec", 0.0)),
                "end_sec": float(cue.get("end_sec", 0.0)),
                "scenario": cue.get("scenario", "general_scene"),
                "camera_and_direction": cue.get("direction", ""),
                "background_audio": cue.get("background_audio", ""),
                "character_id": char_id,
                "character_name": char_profile.get("name", "Narrator"),
                "gender": cue.get("gender", char_profile.get("gender", "neutral")),
                "age_group": cue.get("age_group", char_profile.get("age_group", "adult")),
                "pitch": pitch_override,
                "emotion": emotion,
                "dialogue_or_action": cue.get("dialogue", node.get("literal_meaning", "")),
            }
            enriched.append(node)

        res = self.vault.ingest_nodes(enriched, source_text=scene_summary)
        self.vec_index.rebuild()
        return {"media_uri": media_uri, **res}

    def get_performance_cue(self, node_id: str, hook_index: int = 0) -> Dict[str, Any]:
        """Deterministically zooms into a scene beat and returns exact voice, pitch, emotion & direction specs."""
        hop = self.vault.zoom(node_id, hook_index)
        target = hop["target_node"]
        return {
            "scene_beat": hop["hook"].get("concept"),
            "target_node_id": target["node_id"],
            "production_cue": target.get("production_cue", {}),
      }
      
