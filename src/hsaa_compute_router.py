"""Omega-invariant compute router uniting pluggable dense neural backends with O(1)/O(k) symbolic bypass."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from src.hsaa_it_governance import InformationTheoreticGovernanceGuard
from src.hsaa_protocols import HSAAPluginRegistry, create_default_registry

# Best-known dense matrix multiplication exponent ω as of 2026 (Alman-Vassilevska Williams bound).
DEFAULT_OMEGA_EXPONENT: float = 2.371339
MIN_OMEGA_EXPONENT: float = 2.0
MAX_OMEGA_EXPONENT: float = 3.0

DENSE_WORKLOADS = frozenset({"neural_encode", "frontier_reason", "latent_rollout"})
SYMBOLIC_WORKLOADS = frozenset({"memory_lookup", "symbolic_veto", "multihop_reasoning", "it_governance"})
ALL_WORKLOADS = DENSE_WORKLOADS | SYMBOLIC_WORKLOADS


def classify_omega_tier(omega: float) -> str:
    """Classifies dense matrix multiplication scaling regime based on exponent ω."""
    if omega <= MIN_OMEGA_EXPONENT:
        return "optimal_quadratic_O(N^2)"
    if omega < 2.807:
        return "subcubic_fast_O(N^omega)"
    return "classical_O(N^omega)"


@dataclass(frozen=True)
class ComputeRouteResult:
    workload_type: str
    plane: str
    complexity_class: str
    omega_dependent: bool
    effective_exponent: float
    scaling_tier: str
    backend_id: str
    estimated_ops: int
    latency_us: float
    accepted: bool
    output: Any

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MatrixComputeBypassRouter:
    """Routes continuous neural/world workloads to pluggable HSAAPluginRegistry backends
    (scaling automatically with matrix multiplication exponent ω down to O(N^2)), while
    bypassing dense matmul entirely for deterministic memory lookups, PaninianConstraintVeto,
    SambandhaPathFinder, and InformationTheoreticGovernanceGuard in O(1)/O(k).
    """

    def __init__(
        self,
        registry: Optional[HSAAPluginRegistry] = None,
        vault: Optional[Any] = None,
        path_finder: Optional[Any] = None,
        it_gov: Optional[InformationTheoreticGovernanceGuard] = None,
        omega_exponent: float = DEFAULT_OMEGA_EXPONENT,
    ):
        self.registry: HSAAPluginRegistry = registry if registry is not None else create_default_registry()
        self.vault = vault
        self.path_finder = path_finder
        self.it_gov: InformationTheoreticGovernanceGuard = (
            it_gov if it_gov is not None else InformationTheoreticGovernanceGuard()
        )
        self._omega_exponent: float = DEFAULT_OMEGA_EXPONENT
        self.set_omega_exponent(omega_exponent)
        self.symbolic_bypass_calls: int = 0
        self.dense_continuous_calls: int = 0

    @property
    def omega_exponent(self) -> float:
        return self._omega_exponent

    def set_omega_exponent(self, omega: float) -> str:
        """Updates the active dense matmul exponent ω and returns the resulting scaling tier."""
        value = float(omega)
        if not (MIN_OMEGA_EXPONENT <= value <= MAX_OMEGA_EXPONENT):
            raise ValueError(
                f"omega_exponent must satisfy {MIN_OMEGA_EXPONENT} <= omega <= {MAX_OMEGA_EXPONENT}."
            )
        self._omega_exponent = round(value, 6)
        return classify_omega_tier(self._omega_exponent)

    def _resolve_dense_omega(self, override: Optional[float]) -> float:
        if override is None:
            return self._omega_exponent
        value = float(override)
        if not (MIN_OMEGA_EXPONENT <= value <= MAX_OMEGA_EXPONENT):
            raise ValueError(
                f"omega_exponent must satisfy {MIN_OMEGA_EXPONENT} <= omega <= {MAX_OMEGA_EXPONENT}."
            )
        return round(value, 6)

    def route(
        self,
        workload_type: str,
        params: Optional[Dict[str, Any]] = None,
        matrix_dim: int = 0,
        omega_exponent: Optional[float] = None,
    ) -> ComputeRouteResult:
        """Dispatches a workload to either the ω-dependent dense plane or O(1)/O(k) symbolic bypass."""
        wtype = (workload_type or "").strip().lower()
        if wtype not in ALL_WORKLOADS:
            raise ValueError(
                f"Unsupported workload_type '{workload_type}'. Allowed: {sorted(ALL_WORKLOADS)}."
            )
        if matrix_dim < 0:
            raise ValueError("matrix_dim must be non-negative.")

        payload = params or {}
        t0 = time.perf_counter()

        if wtype in DENSE_WORKLOADS:
            omega = self._resolve_dense_omega(omega_exponent)
            tier = classify_omega_tier(omega)
            self.dense_continuous_calls += 1
            return self._route_dense(wtype, payload, matrix_dim, omega, tier, t0)

        self.symbolic_bypass_calls += 1
        return self._route_symbolic(wtype, payload, t0)

    def _route_dense(
        self,
        wtype: str,
        params: Dict[str, Any],
        matrix_dim: int,
        omega: float,
        tier: str,
        t0: float,
    ) -> ComputeRouteResult:
        dim = matrix_dim if matrix_dim > 0 else self.registry.encoder.dim
        ops = int(round(dim ** omega))
        complexity = "O(N^2)" if omega <= MIN_OMEGA_EXPONENT else f"O(N^{omega:.3f})"
        speedup_vs_cubic = round((dim ** 3) / max(ops, 1), 2) if dim > 0 else 1.0

        if wtype == "neural_encode":
            backend = self.registry.encoder
            if "texts" in params:
                texts: List[str] = list(params["texts"])
                encoded = backend.encode_batch(texts)
                out: Any = {
                    "vectors": encoded,
                    "count": len(encoded),
                    "dim": backend.dim,
                    "speedup_vs_cubic": speedup_vs_cubic,
                }
            else:
                text = str(params.get("text", ""))
                vec = backend.encode(text)
                out = {
                    "vector": vec,
                    "dim": backend.dim,
                    "speedup_vs_cubic": speedup_vs_cubic,
                }
            backend_id = backend.model_id
        elif wtype == "frontier_reason":
            backend = self.registry.reasoner
            prompt = str(params.get("prompt", ""))
            context = list(params.get("context", []))
            max_tokens = int(params.get("max_tokens", 256))
            resp = backend.reason(prompt, context, max_tokens=max_tokens)
            out = {
                "answer": resp.answer,
                "evidence_used": list(resp.evidence_used),
                "confidence": resp.confidence,
                "speedup_vs_cubic": speedup_vs_cubic,
            }
            backend_id = resp.model_id
        else:  # latent_rollout
            backend = self.registry.world_model
            state = dict(params.get("state", {}))
            action = str(params.get("action", "step"))
            horizon = int(params.get("horizon", 1))
            step = backend.predict_next_state(state, action, horizon=horizon)
            out = {
                "next_state": step.next_state,
                "delta_summary": step.delta_summary,
                "speedup_vs_cubic": speedup_vs_cubic,
            }
            backend_id = step.world_model_id

        latency_us = round((time.perf_counter() - t0) * 1_000_000, 3)
        return ComputeRouteResult(
            workload_type=wtype,
            plane="dense_continuous",
            complexity_class=complexity,
            omega_dependent=True,
            effective_exponent=omega,
            scaling_tier=tier,
            backend_id=backend_id,
            estimated_ops=ops,
            latency_us=latency_us,
            accepted=True,
            output=out,
        )

    def _route_symbolic(
        self,
        wtype: str,
        params: Dict[str, Any],
        t0: float,
    ) -> ComputeRouteResult:
        if wtype == "memory_lookup":
            node_id = str(params.get("node_id", "")).strip()
            hook_index = params.get("hook_index")
            if self.vault is None:
                accepted, out = False, {"error": "No HSAAVault configured for memory_lookup."}
            elif not node_id:
                accepted, out = False, {"error": "Missing node_id for O(1) memory_lookup."}
            elif hook_index is not None:
                try:
                    node = self.vault.zoom(node_id, int(hook_index))
                    accepted, out = True, {"node": node, "mode": "sqlite_pk_zoom"}
                except (KeyError, IndexError) as err:
                    accepted, out = False, {"error": str(err)}
            else:
                node = self.vault.get_node_from_sqlite(node_id)
                if node is None:
                    accepted, out = False, {"error": f"Node '{node_id}' not found in SQLite store."}
                else:
                    accepted, out = True, {"node": node, "mode": "sqlite_pk_lookup"}
            complexity, ops, backend_id = "O(1)", 1, "sqlite-wal-pk-vault"

        elif wtype == "symbolic_veto":
            query = str(params.get("query", ""))
            node = dict(params.get("node", {}))
            res = self.registry.verifier.verify_retrieval(query, node)
            accepted = res.verified
            out = {"verified": res.verified, "reason": res.reason}
            complexity, ops, backend_id = "O(1)", 1, res.verifier_id

        elif wtype == "multihop_reasoning":
            max_hops = int(params.get("max_hops", 3))
            if self.path_finder is None:
                accepted, out = False, {"error": "No SambandhaPathFinder configured for multihop_reasoning."}
            else:
                res = self.path_finder.find_causal_paths(
                    start_node_id=str(params.get("start_node_id", "")),
                    query=str(params.get("query", "")),
                    target_node_id=params.get("target_node_id"),
                    max_hops=max_hops,
                )
                accepted, out = bool(res["accepted"]), res
            complexity, ops, backend_id = "O(k)", max(1, max_hops), "sambandha-path-finder"

        else:  # it_governance
            ok, msg = self.it_gov.authorize_action(
                action_text=str(params.get("action_text", "")),
                operator_id=params.get("operator_id"),
                approved=bool(params.get("approved", False)),
                nonce=params.get("nonce"),
                tag=params.get("tag"),
            )
            accepted = ok
            out = {"authorized": ok, "reason": msg, "scheme": "wegman-carter-mersenne-127"}
            complexity, ops, backend_id = "O(1)", 1, "wegman-carter-mersenne-127"

        latency_us = round((time.perf_counter() - t0) * 1_000_000, 3)
        return ComputeRouteResult(
            workload_type=wtype,
            plane="symbolic_bypass",
            complexity_class=complexity,
            omega_dependent=False,
            effective_exponent=0.0,
            scaling_tier="omega_invariant",
            backend_id=backend_id,
            estimated_ops=ops,
            latency_us=latency_us,
            accepted=accepted,
            output=out,
        )

    def get_routing_stats(self) -> Dict[str, Any]:
        total = self.symbolic_bypass_calls + self.dense_continuous_calls
        return {
            "symbolic_bypass_calls": self.symbolic_bypass_calls,
            "dense_continuous_calls": self.dense_continuous_calls,
            "bypass_ratio": round(self.symbolic_bypass_calls / total, 4) if total else 0.0,
            "dense_omega_exponent": self._omega_exponent,
            "dense_scaling_tier": classify_omega_tier(self._omega_exponent),
            "registry_snapshot": self.registry.snapshot(),
        }
