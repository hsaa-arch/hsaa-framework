import re
from typing import Dict, List, Any, Optional, Tuple
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex

VALID_GENDERS = {"male", "female", "non_binary", "neutral"}
VALID_AGES = {"young_adult", "adult", "elderly"}
VALID_PITCHES = {"very_low", "low", "medium", "high", "very_high"}
VALID_EMOTIONS = {
    "neutral", "calm", "joyful", "excited", "sad", "angry",
    "fearful", "suspenseful", "whisper", "authoritative", "emotional",
}


class SafetyEthicsGuard:
    """Enforces ethical AI boundaries: protects minors, blocks illegal/harmful scenarios & real-person voice cloning."""

    BLOCKED_PATTERNS = re.compile(
        r"\b(minor|child|children|kid|kids|underage|teen|teenager|juvenile|explicit|nsfw|weapon|bomb|illegal|hack|exploit|deepfake|impersonate)\b",
        re.IGNORECASE,
    )

    @classmethod
    def check_text(cls, text: str) -> Tuple[bool, str]:
        match = cls.BLOCKED_PATTERNS.search(text or "")
        if match:
            return False, f"Blocked by SafetyEthicsGuard: prohibited term '{match.group(0)}' detected."
        return True, "ok"


class ProductionStudioDirector:
    """Manages ethical fictional character bibles, vocal performance cues, and scene direction in HSAA."""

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
        """Stores a fictional adult character voice profile after passing SafetyEthicsGuard."""
        safe, reason = SafetyEthicsGuard.check_text(f"{name} {age_group} {archetype} {vocal_notes}")
        if not safe:
            raise ValueError(reason)
        if age_group not in VALID_AGES:
            raise ValueError(f"age_group must be one of {sorted(VALID_AGES)} (minors are strictly excluded).")

        profile = {
            "character_id": character_id,
            "name": name,
            "gender": gender if gender in VALID_GENDERS else "neutral",
            "age_group": age_group,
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
        """Attaches ethical directorial cues and character emotion/pitch specs after safety verification."""
        safe_sum, reason_sum = SafetyEthicsGuard.check_text(scene_summary or "")
        if not safe_sum:
            return {"media_uri": media_uri, "accepted": [], "rejected": [{"error": reason_sum}]}

        enriched = []
        for raw in nodes:
            node = dict(raw)
            cue = direction_cues.get(node["node_id"], {})
            combined = f"{cue.get('scenario', '')} {cue.get('direction', '')} {cue.get('dialogue', '')} {node.get('literal_meaning', '')}"
            safe_cue, reason_cue = SafetyEthicsGuard.check_text(combined)
            if not safe_cue:
                return {"media_uri": media_uri, "accepted": [], "rejected": [{"node_id": node["node_id"], "error": reason_cue}]}

            char_id = cue.get("character_id")
            char_profile = self.characters.get(char_id, {})
            emotion = cue.get("emotion", "neutral") if cue.get("emotion") in VALID_EMOTIONS else "neutral"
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
                "age_group": char_profile.get("age_group", "adult"),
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
        target = self.vault.zoom(node_id, hook_index)
        parent = self.vault.get_node_from_sqlite(node_id) or {}
        hook = parent.get("hooks", [])[hook_index] if hook_index < len(parent.get("hooks", [])) else {}
        return {
            "scene_beat": hook.get("concept"),
            "target_node_id": target["node_id"],
            "production_cue": target.get("production_cue", {}),
        }
  
