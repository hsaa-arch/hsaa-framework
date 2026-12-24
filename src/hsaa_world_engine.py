from typing import Dict, List, Any, Optional
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex
from src.hsaa_production_studio import SafetyEthicsGuard

SUPPORTED_DIMENSIONS = {
    "2D_flat",
    "3D_spatial",
    "4D_spatiotemporal",
    "VR_immersive",
    "quantum_branching",
    "mythic_astral",
}


class MultiDimensionalWorldEngine:
    """Models ethical multi-dimensional worlds, character actions, and reactive surrounding environments."""

    def __init__(self, vault: HSAAVault, vec_index: DisposableVectorIndex):
        self.vault = vault
        self.vec_index = vec_index
        self.worlds: Dict[str, Dict[str, Any]] = {}

    def define_world(
        self,
        world_id: str,
        name: str,
        dimension_type: str,
        physics_rules: str,
        atmosphere_and_soundscape: str,
    ) -> Dict[str, Any]:
        """Registers a dimensional setting after passing SafetyEthicsGuard."""
        safe, reason = SafetyEthicsGuard.check_text(f"{name} {physics_rules} {atmosphere_and_soundscape}")
        if not safe:
            raise ValueError(reason)
        dim = dimension_type if dimension_type in SUPPORTED_DIMENSIONS else "3D_spatial"
        world = {
            "world_id": world_id,
            "name": name,
            "dimension_type": dim,
            "physics_rules": physics_rules,
            "atmosphere_and_soundscape": atmosphere_and_soundscape,
        }
        self.worlds[world_id] = world
        return world

    def simulate_action_reaction_tree(
        self,
        world_id: str,
        nodes: List[Dict[str, Any]],
        event_dynamics: Dict[str, Dict[str, Any]],
        event_summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Attaches character actions, spatial coordinates, and reactive environment/NPC responses to nodes."""
        safe_sum, reason_sum = SafetyEthicsGuard.check_text(event_summary or "")
        if not safe_sum:
            return {"world_id": world_id, "accepted": [], "rejected": [{"error": reason_sum}]}

        world = self.worlds.get(world_id, {"world_id": world_id, "dimension_type": "3D_spatial"})
        enriched = []
        for raw in nodes:
            node = dict(raw)
            dyn = event_dynamics.get(node["node_id"], {})
            combined = f"{dyn.get('character_action', '')} {dyn.get('environment_reaction', '')} {dyn.get('npc_crowd_reaction', '')} {node.get('literal_meaning', '')}"
            safe_dyn, reason_dyn = SafetyEthicsGuard.check_text(combined)
            if not safe_dyn:
                return {"world_id": world_id, "accepted": [], "rejected": [{"node_id": node["node_id"], "error": reason_dyn}]}

            node["world_state"] = {
                "world_id": world_id,
                "world_name": world.get("name", world_id),
                "dimension_type": world.get("dimension_type", "3D_spatial"),
                "coordinates": dyn.get("coordinates", [0.0, 0.0, 0.0]),
                "character_id": dyn.get("character_id", "protagonist"),
                "character_action": dyn.get("character_action", "observe"),
                "action_intensity": dyn.get("action_intensity", "moderate"),
                "surrounding_response": {
                    "environment_reaction": dyn.get("environment_reaction", "ambient equilibrium maintained"),
                    "npc_crowd_reaction": dyn.get("npc_crowd_reaction", "attentive"),
                    "dynamic_sound_trigger": dyn.get("dynamic_sound_trigger", "background_sound"),
                    "lighting_and_fx": dyn.get("lighting_and_fx", "natural_shift"),
                },
            }
            enriched.append(node)

        res = self.vault.ingest_nodes(enriched, source_text=event_summary)
        self.vec_index.rebuild()
        return {"world_id": world_id, "dimension": world.get("dimension_type"), **res}

    def zoom_world_reaction(self, node_id: str, hook_index: int = 0) -> Dict[str, Any]:
        """Deterministically zooms from a world event seed into exact character action & surrounding response."""
        target = self.vault.zoom(node_id, hook_index)
        parent = self.vault.get_node_from_sqlite(node_id) or {}
        hook = parent.get("hooks", [])[hook_index] if hook_index < len(parent.get("hooks", [])) else {}
        return {
            "event_hook": hook.get("concept"),
            "target_node_id": target["node_id"],
            "world_state": target.get("world_state", {}),
        }
              
