import re
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

from src.hsaa_hyperscale import SambandhaBridgeGraph, ShardedKVStore
from src.hsaa_prototype import DhatuOntology, HSAAVault, PaninianConstraintVeto

_KARAKA_TAG_RE = re.compile(r"\[([^\]]+)\]")


def _extract_karaka_role(node: Dict[str, Any]) -> Optional[str]:
    """Resolves a node's kāraka role from explicit metadata, its sūtra tag, or canonical √dhātu."""
    explicit = (node.get("karaka_role") or "").strip()
    if explicit:
        return explicit
    sutra = node.get("sanskrit_sutra") or ""
    match = _KARAKA_TAG_RE.search(sutra)
    if match:
        role = match.group(1).strip()
        if role:
            return role
    root = node.get("dhatu_root") or ""
    entry = DhatuOntology.ROOTS.get(root)
    if entry:
        return entry[2]
    return None


class SambandhaPathFinder:
    """Bounded k-hop causal traversal over SambandhaBridgeGraph gated by PaninianConstraintVeto.

    Enforces at every hop (fail-closed):
    - Node existence in HSAAVault (or optional ShardedKVStore fallback).
    - PaninianConstraintVeto.evaluate_retrieval(query, node) (blocks revoked/negated and conflicting nodes).
    - Strict canonical √dhātu and kāraka role continuity (rejects cross-domain bridge hops).
    - Active-path cycle detection.
    - Explicit hop bound (0 <= max_hops <= max_hops_limit).
    """

    def __init__(
        self,
        vault: HSAAVault,
        bridge_graph: SambandhaBridgeGraph,
        store: Optional[ShardedKVStore] = None,
        max_hops_limit: int = 8,
    ):
        if max_hops_limit < 0:
            raise ValueError("max_hops_limit must be non-negative.")
        self.vault = vault
        self.bridge_graph = bridge_graph
        self.store = store
        self.max_hops_limit = max_hops_limit

    def _get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        node = self.vault.get_node_from_sqlite(node_id)
        if node is None and self.store is not None:
            node = self.store.get(node_id)
        return node

    @staticmethod
    def _validate_node_identity(node: Dict[str, Any], query: str) -> Tuple[bool, str, str, str]:
        """Validates PaninianConstraintVeto, canonical √dhātu, and kāraka role for a node."""
        ok_veto, reason_veto = PaninianConstraintVeto.evaluate_retrieval(query, node)
        if not ok_veto:
            return False, reason_veto, "", ""
        root = (node.get("dhatu_root") or "").strip()
        if root not in DhatuOntology.ROOTS:
            return False, f"VETOED [non-canonical √dhātu]: '{root}' not in DhatuOntology.ROOTS.", "", ""
        role = _extract_karaka_role(node)
        if not role:
            return False, f"VETOED [missing kāraka]: Node '{node.get('node_id')}' lacks kāraka role.", "", ""
        return True, "VERIFIED", root, role

    def _check_hop_constraints(
        self,
        query: str,
        src_node: Dict[str, Any],
        src_root: str,
        src_role: str,
        dst_node: Dict[str, Any],
    ) -> Tuple[bool, str, str, str]:
        ok_dst, reason_dst, dst_root, dst_role = self._validate_node_identity(dst_node, query)
        if not ok_dst:
            return False, reason_dst, "", ""
        if dst_root != src_root:
            return (
                False,
                (
                    f"VETOED [cross-domain bridge hop]: '{src_node.get('node_id')}' ({src_root}) "
                    f"-> '{dst_node.get('node_id')}' ({dst_root}) violates canonical √dhātu continuity."
                ),
                dst_root,
                dst_role,
            )
        if dst_role != src_role:
            return (
                False,
                (
                    f"VETOED [kāraka role discontinuity]: '{src_node.get('node_id')}' [{src_role}] "
                    f"-> '{dst_node.get('node_id')}' [{dst_role}] breaks causal role continuity."
                ),
                dst_root,
                dst_role,
            )
        return True, "VERIFIED [√dhātu + kāraka continuity passed]", dst_root, dst_role

    def find_causal_paths(
        self,
        start_node_id: str,
        query: str,
        target_node_id: Optional[str] = None,
        max_hops: int = 3,
    ) -> Dict[str, Any]:
        """Finds all veto-passing, cycle-free causal paths up to max_hops edges."""
        if max_hops < 0 or max_hops > self.max_hops_limit:
            raise ValueError(f"max_hops must satisfy 0 <= max_hops <= {self.max_hops_limit}.")

        rejected_hops: List[Dict[str, Any]] = []
        cycles_detected: List[Dict[str, Any]] = []
        verified_paths: List[Dict[str, Any]] = []

        start_node = self._get_node(start_node_id)
        if start_node is None:
            rejected_hops.append(
                {
                    "from": start_node_id,
                    "to": None,
                    "relation": None,
                    "reason": f"Start node '{start_node_id}' not found in vault or store.",
                }
            )
            return {
                "start_node_id": start_node_id,
                "target_node_id": target_node_id,
                "query": query,
                "max_hops": max_hops,
                "paths": [],
                "rejected_hops": rejected_hops,
                "cycles_detected": cycles_detected,
                "accepted": False,
                "symbolic_veto_active": True,
            }

        ok_start, reason_start, start_root, start_role = self._validate_node_identity(start_node, query)
        if not ok_start:
            rejected_hops.append(
                {
                    "from": start_node_id,
                    "to": start_node_id,
                    "relation": "start",
                    "reason": reason_start,
                }
            )
            return {
                "start_node_id": start_node_id,
                "target_node_id": target_node_id,
                "query": query,
                "max_hops": max_hops,
                "paths": [],
                "rejected_hops": rejected_hops,
                "cycles_detected": cycles_detected,
                "accepted": False,
                "symbolic_veto_active": True,
            }

        # Handle 0-hop self query
        if target_node_id is not None and start_node_id == target_node_id:
            verified_paths.append(
                {
                    "nodes": [start_node_id],
                    "hops": [],
                    "hop_count": 0,
                    "dhatu_root": start_root,
                    "karaka_role": start_role,
                }
            )
            return {
                "start_node_id": start_node_id,
                "target_node_id": target_node_id,
                "query": query,
                "max_hops": max_hops,
                "paths": verified_paths,
                "rejected_hops": rejected_hops,
                "cycles_detected": cycles_detected,
                "accepted": True,
                "symbolic_veto_active": True,
            }

        if max_hops == 0:
            if target_node_id is None:
                verified_paths.append(
                    {
                        "nodes": [start_node_id],
                        "hops": [],
                        "hop_count": 0,
                        "dhatu_root": start_root,
                        "karaka_role": start_role,
                    }
                )
            return {
                "start_node_id": start_node_id,
                "target_node_id": target_node_id,
                "query": query,
                "max_hops": max_hops,
                "paths": verified_paths,
                "rejected_hops": rejected_hops,
                "cycles_detected": cycles_detected,
                "accepted": len(verified_paths) > 0,
                "symbolic_veto_active": True,
            }

        # Bounded breadth-first traversal with per-path cycle detection.
        queue: deque = deque([(start_node_id, start_node, start_root, start_role, [start_node_id], [])])
        while queue:
            curr_id, curr_node, curr_root, curr_role, path_ids, hops = queue.popleft()
            if len(hops) >= max_hops:
                if target_node_id is None and hops:
                    verified_paths.append(
                        {
                            "nodes": path_ids,
                            "hops": hops,
                            "hop_count": len(hops),
                            "dhatu_root": curr_root,
                            "karaka_role": curr_role,
                        }
                    )
                continue

            bridges = self.bridge_graph.get_bridges(curr_id)
            extended = False
            for edge in bridges:
                next_id = edge.get("target_node_id", "")
                relation = edge.get("relation", "sambandha")

                if next_id in path_ids:
                    cycles_detected.append(
                        {
                            "from": curr_id,
                            "to": next_id,
                            "relation": relation,
                            "reason": f"Cycle detected: '{next_id}' is already in active path {path_ids}.",
                        }
                    )
                    continue

                dst_node = self._get_node(next_id)
                if dst_node is None:
                    rejected_hops.append(
                        {
                            "from": curr_id,
                            "to": next_id,
                            "relation": relation,
                            "reason": f"VETOED [missing target]: Node '{next_id}' not found in vault or store.",
                        }
                    )
                    continue

                ok_hop, reason_hop, dst_root, dst_role = self._check_hop_constraints(
                    query=query,
                    src_node=curr_node,
                    src_root=curr_root,
                    src_role=curr_role,
                    dst_node=dst_node,
                )
                if not ok_hop:
                    rejected_hops.append(
                        {
                            "from": curr_id,
                            "to": next_id,
                            "relation": relation,
                            "reason": reason_hop,
                        }
                    )
                    continue

                extended = True
                next_hop = {
                    "from": curr_id,
                    "to": next_id,
                    "relation": relation,
                    "dhatu_root": dst_root,
                    "karaka_role": dst_role,
                }
                new_path = path_ids + [next_id]
                new_hops = hops + [next_hop]

                if target_node_id is not None and next_id == target_node_id:
                    verified_paths.append(
                        {
                            "nodes": new_path,
                            "hops": new_hops,
                            "hop_count": len(new_hops),
                            "dhatu_root": dst_root,
                            "karaka_role": dst_role,
                        }
                    )
                else:
                    queue.append((next_id, dst_node, dst_root, dst_role, new_path, new_hops))

            if target_node_id is None and hops and not extended:
                verified_paths.append(
                    {
                        "nodes": path_ids,
                        "hops": hops,
                        "hop_count": len(hops),
                        "dhatu_root": curr_root,
                        "karaka_role": curr_role,
                    }
                )

        return {
            "start_node_id": start_node_id,
            "target_node_id": target_node_id,
            "query": query,
            "max_hops": max_hops,
            "paths": verified_paths,
            "rejected_hops": rejected_hops,
            "cycles_detected": cycles_detected,
            "accepted": len(verified_paths) > 0,
            "symbolic_veto_active": True,
        }
