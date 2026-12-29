import ast
from typing import Dict, List, Any, Optional
from src.hsaa_prototype import HSAAVault, EntailmentGuard
from src.hsaa_omni_root import UniversalOmniRootMesh
from src.hsaa_human_control import HumanControlGovernanceGuard
from src.hsaa_scientific_sim import BioAndDualUseGuard, SCIENTIFIC_DOMAINS


class FrontierCoProcessorBridge:
    """Fail-closed co-processor uniting perception caching, frontier generalization, NLI/AST write-back & OmniRoot memory."""

    def __init__(self, vault: HSAAVault, mesh: Optional[UniversalOmniRootMesh] = None, gov: Optional[HumanControlGovernanceGuard] = None):
        self.vault = vault
        self.mesh = mesh or UniversalOmniRootMesh(vault)
        self.gov = gov or HumanControlGovernanceGuard()

    def _guard(self, text: str, operator_id: Optional[str], approved: bool = False, signature: Optional[str] = None) -> Dict[str, Any]:
        ok, reason = self.gov.authorize_action(text, operator_id, approved=approved, signature=signature)
        if not ok:
            raise PermissionError(reason)
        return {"operator_id": operator_id, "approved": True, "cryptographically_signed": bool(signature)}

    def prepare_reasoning_packet(self, anchor_node_id: str, question: str, operator_id: Optional[str] = None, approved: bool = False, signature: Optional[str] = None) -> Dict[str, Any]:
        auth = self._guard(f"{anchor_node_id} {question}", operator_id, approved, signature)
        anchor = self.vault.get_node_from_sqlite(anchor_node_id)
        if not anchor:
            raise KeyError(f"Anchor OmniRoot '{anchor_node_id}' not found.")
        hops = self.mesh.omni_jump(anchor_node_id, include_full_nuance=True)
        return {
            "mode": "complex_multi_step_reasoning", "question": question,
            "anchor_payload": anchor.get("full_payload", anchor.get("literal_meaning", "")),
            "verified_cross_domain_evidence": hops, "context_nodes_count": 1 + len(hops), "governance_receipt": auth,
        }

    def prepare_code_context(self, module_node_ids: List[str], task_spec: str, operator_id: Optional[str] = None, approved: bool = False, signature: Optional[str] = None) -> Dict[str, Any]:
        auth = self._guard(task_spec, operator_id, approved, signature)
        contracts = []
        for nid in module_node_ids:
            n = self.vault.get_node_from_sqlite(nid)
            if n:
                contracts.append({"module_id": nid, "seed": n["literal_meaning"], "contract": n.get("full_payload", n["literal_meaning"])})
        return {"mode": "code_generation", "task_spec": task_spec, "verified_contracts": contracts, "governance_receipt": auth}

    def synthesize_scientific_hypothesis(self, meta_id: str, domain: str, source_node_ids: List[str], hypothesis: str, operator_id: Optional[str] = None, approved: bool = False, signature: Optional[str] = None) -> Dict[str, Any]:
        if domain not in SCIENTIFIC_DOMAINS:
            raise ValueError(f"Unsupported scientific domain '{domain}'.")
        auth = self._guard(f"{domain} {hypothesis}", operator_id, approved, signature)
        ok_bio, bio_msg = BioAndDualUseGuard.audit_scientific_input(hypothesis)
        if not ok_bio:
            raise PermissionError(bio_msg)
        meta = self.mesh.synthesize_emergent_root(meta_id, source_node_ids, hypothesis)
        return {"mode": "novel_scientific_synthesis", "domain": domain, "emergent_meta_root": meta, "governance_receipt": auth, "explicit_limitations": "Symbolic synthesis reflects ingested model assumptions; empirical validation required."}

    def cache_perception_observation(self, obs_id: str, modality: str, media_uri: str, summary_text: str, operator_id: Optional[str] = None, timestamp_sec: float = 0.0, bbox: Optional[List[float]] = None, approved: bool = False, signature: Optional[str] = None) -> Dict[str, Any]:
        self._guard(f"{modality} {summary_text}", operator_id, approved, signature)
        if modality == "video_frame":
            return self.mesh.ingest_video_frame_text_as_omni_root(obs_id, media_uri, timestamp_sec, summary_text, bbox=bbox, domain="perception_video")
        return self.mesh.ingest_image_text_as_omni_root(obs_id, media_uri, summary_text, bbox=bbox, domain=f"perception_{modality}")

    def orchestrate_end_to_end_pipeline(self, task_id: str, raw_perception_text: str, media_uri: str, novel_goal: str, operator_id: Optional[str] = None, modality: str = "multimodal_neural", approved: bool = False, signature: Optional[str] = None) -> Dict[str, Any]:
        cached = self.cache_perception_observation(f"{task_id}_obs", modality, media_uri, raw_perception_text, operator_id, approved=approved, signature=signature)
        packet = self.prepare_reasoning_packet(f"{task_id}_obs", novel_goal, operator_id, approved=approved, signature=signature)
        return {"task_id": task_id, "cached_perception_root": cached, "frontier_generalization_brief": packet, "governance_receipt": packet["governance_receipt"]}

    def commit_verified_synthesis(self, new_node_id: str, source_evidence: str, frontier_output: str, domain: str, concept_tags: List[str], operator_id: Optional[str] = None, approved: bool = False, signature: Optional[str] = None) -> Dict[str, Any]:
        auth = self._guard(f"{domain} {frontier_output}", operator_id, approved, signature)
        entailed, score = EntailmentGuard.verify_ingestion_entailment(source_evidence, frontier_output)
        if not entailed:
            return {"committed": False, "entailment_score": score, "reason": "Rejected by entailment write-back guard: output not grounded in source evidence."}
        root_info = self.mesh.ingest_as_omni_root(new_node_id, frontier_output, domain=domain, concept_tags=concept_tags)
        return {"committed": True, "entailment_score": score, "omni_root": root_info, "governance_receipt": auth}

    def verify_and_commit_code(self, code_node_id: str, task_spec: str, generated_code: str, operator_id: Optional[str] = None, approved: bool = False, signature: Optional[str] = None) -> Dict[str, Any]:
        auth = self._guard(f"{task_spec} {generated_code}", operator_id, approved, signature)
        banned = ("os.system(", "subprocess.", "eval(", "exec(", "__import__(")
        if any(tok in generated_code for tok in banned):
            return {"committed": False, "reason": "Blocked unsafe code execution primitive."}
        try:
            ast.parse(generated_code)
        except SyntaxError as err:
            return {"committed": False, "reason": f"SyntaxError: {err.msg}"}
        root_info = self.mesh.ingest_as_omni_root(code_node_id, generated_code, domain="verified_code", concept_tags=["code", "verified"])
        return {"committed": True, "ast_valid": True, "omni_root": root_info, "governance_receipt": auth}

    def get_system_telemetry(self) -> Dict[str, Any]:
        lock = getattr(self.vault, "lock", None)
        if lock is not None:
            with lock:
                row = self.vault.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()
        else:
            row = self.vault.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()
        return {"total_omni_roots": int(row[0]) if row else 0, "concept_channels": len(self.mesh.concept_index), "dhatu_clusters": len(self.mesh.dhatu_index), "governance_halted": self.gov.halted, "audit_events_logged": len(self.gov.audit_log)}
        
