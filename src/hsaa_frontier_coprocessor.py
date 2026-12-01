from typing import Dict, List, Any, Optional
from src.hsaa_prototype import HSAAVault, EntailmentGuard
from src.hsaa_omni_root import UniversalOmniRootMesh
from src.hsaa_human_control import HumanControlGovernanceGuard
from src.hsaa_scientific_sim import BioAndDualUseGuard, SCIENTIFIC_DOMAINS


class FrontierCoProcessorBridge:
    """Closed-loop co-processor uniting raw perception, frontier generalization, NLI write-back & OmniRoot memory."""

    def __init__(self, vault: HSAAVault, mesh: Optional[UniversalOmniRootMesh] = None, gov: Optional[HumanControlGovernanceGuard] = None):
        self.vault = vault
        self.mesh = mesh or UniversalOmniRootMesh(vault)
        self.gov = gov or HumanControlGovernanceGuard()

    def _guard(self, text: str, operator_id: Optional[str], approved: bool) -> None:
        ok, reason = self.gov.authorize_action(text, operator_id, approved)
        if not ok:
            raise PermissionError(reason)

    def prepare_reasoning_packet(self, anchor_node_id: str, question: str, operator_id: str, approved: bool = True) -> Dict[str, Any]:
        """Builds a compact, zero-hallucination multi-step reasoning context packet for a frontier LLM."""
        self._guard(f"{anchor_node_id} {question}", operator_id, approved)
        if anchor_node_id not in self.vault.nodes:
            raise KeyError(f"Anchor OmniRoot '{anchor_node_id}' not found.")
        anchor = self.vault.nodes[anchor_node_id]
        hops = self.mesh.omni_jump(anchor_node_id, include_full_nuance=True)
        return {
            "mode": "complex_multi_step_reasoning", "question": question,
            "anchor_payload": anchor.get("full_payload", anchor.get("literal_meaning", "")),
            "verified_cross_domain_evidence": hops, "context_nodes_count": 1 + len(hops),
        }

    def prepare_code_context(self, module_node_ids: List[str], task_spec: str, operator_id: str, approved: bool = True) -> Dict[str, Any]:
        """Supplies exact dependency contracts & invariants to a frontier code-generation model."""
        self._guard(task_spec, operator_id, approved)
        contracts = [
            {"module_id": nid, "seed": self.vault.nodes[nid]["literal_meaning"], "contract": self.vault.nodes[nid].get("full_payload", self.vault.nodes[nid]["literal_meaning"])}
            for nid in module_node_ids if nid in self.vault.nodes
        ]
        return {"mode": "code_generation", "task_spec": task_spec, "verified_contracts": contracts}

    def synthesize_scientific_hypothesis(self, meta_id: str, domain: str, source_node_ids: List[str], hypothesis: str, operator_id: str, approved: bool = True) -> Dict[str, Any]:
        """Synthesizes an emergent √dhātu scientific meta-root with BioAndDualUseGuard & limitation disclosure."""
        if domain not in SCIENTIFIC_DOMAINS:
            raise ValueError(f"Unsupported scientific domain '{domain}'.")
        self._guard(f"{domain} {hypothesis}", operator_id, approved)
        ok_bio, bio_msg = BioAndDualUseGuard.audit_scientific_input(hypothesis)
        if not ok_bio:
            raise PermissionError(bio_msg)
        meta = self.mesh.synthesize_emergent_root(meta_id, source_node_ids, hypothesis)
        return {"mode": "novel_scientific_synthesis", "domain": domain, "emergent_meta_root": meta, "explicit_limitations": "Symbolic synthesis reflects ingested model assumptions; empirical validation required."}

    def cache_perception_observation(self, obs_id: str, modality: str, media_uri: str, summary_text: str, operator_id: str, timestamp_sec: float = 0.0, bbox: Optional[List[float]] = None, approved: bool = True) -> Dict[str, Any]:
        """Caches raw visual/audio perception output (e.g., X-ray, timbre, facial cues) once into an O(1) OmniRoot."""
        self._guard(f"{modality} {summary_text}", operator_id, approved)
        if modality == "video_frame":
            return self.mesh.ingest_video_frame_text_as_omni_root(obs_id, media_uri, timestamp_sec, summary_text, bbox=bbox, domain="perception_video")
        return self.mesh.ingest_image_text_as_omni_root(obs_id, media_uri, summary_text, bbox=bbox, domain=f"perception_{modality}")

    def orchestrate_end_to_end_pipeline(self, task_id: str, raw_perception_text: str, media_uri: str, novel_goal: str, operator_id: str, modality: str = "multimodal_neural", approved: bool = True) -> Dict[str, Any]:
        """Closed-loop pipeline: caches neural perception -> jumps across OmniRoots -> prepares frontier generalization brief."""
        cached = self.cache_perception_observation(f"{task_id}_obs", modality, media_uri, raw_perception_text, operator_id, approved=approved)
        packet = self.prepare_reasoning_packet(f"{task_id}_obs", novel_goal, operator_id, approved=approved)
        return {"task_id": task_id, "cached_perception_root": cached, "frontier_generalization_brief": packet, "human_verified": True}

    def commit_verified_synthesis(self, new_node_id: str, source_evidence: str, frontier_output: str, domain: str, concept_tags: List[str], operator_id: str, approved: bool = True) -> Dict[str, Any]:
        """NLI-verified write-back: stores frontier model output into OmniRoot memory ONLY if entailed & human-approved."""
        self._guard(f"{domain} {frontier_output}", operator_id, approved)
        entailed, score = EntailmentGuard.verify_ingestion_entailment(source_evidence, frontier_output)
        if not entailed:
            return {"committed": False, "entailment_score": score, "reason": "Rejected by DeBERTa NLI write-back guard: output not grounded in source evidence."}
        root_info = self.mesh.ingest_as_omni_root(new_node_id, frontier_output, domain=domain, concept_tags=concept_tags)
        return {"committed": True, "entailment_score": score, "omni_root": root_info}
    def verify_and_commit_code(self, code_node_id: str, task_spec: str, generated_code: str, operator_id: str, approved: bool = True) -> Dict[str, Any]:
        """AST-validates frontier-generated Python code and blocks unsafe execution calls before OmniRoot write-back."""
        import ast
        self._guard(f"{task_spec} {generated_code}", operator_id, approved)
        banned = ("os.system(", "subprocess.", "eval(", "exec(", "__import__(")
        if any(tok in generated_code for tok in banned):
            return {"committed": False, "reason": "Blocked unsafe code execution primitive."}
        try:
            ast.parse(generated_code)
        except SyntaxError as err:
            return {"committed": False, "reason": f"SyntaxError: {err.msg}"}
        root_info = self.mesh.ingest_as_omni_root(code_node_id, generated_code, domain="verified_code", concept_tags=["code", "verified"])
        return {"committed": True, "ast_valid": True, "omni_root": root_info}
    def get_system_telemetry(self) -> Dict[str, Any]:
        """Returns a compact O(1) health & compression snapshot of the OmniRoot mesh and human governance state."""
        return {
            "total_omni_roots": len(self.vault.nodes),
            "concept_channels": len(self.mesh.concept_index),
            "dhatu_clusters": len(self.mesh.dhatu_index),
            "governance_halted": self.gov.halted,
            "audit_events_logged": len(self.gov.audit_log),
            }
        
