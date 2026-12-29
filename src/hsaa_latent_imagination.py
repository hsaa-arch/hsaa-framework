"""Neuro-symbolic continuous latent imagination, JEPA physical dynamics, and multi-agent rollout engine.

Provides `LatentWorldSimulator` (conforming to `LatentWorldModelProtocol`) and
`LatentImaginationEngine` (integrated with `MatrixComputeBypassRouter`, `HSAAVault`,
`DisposableVectorIndex`, `PaninianConstraintVeto`, and `MultiAgentWorldEngine`).

All vector operations automatically use NumPy when installed and fall back cleanly
to the Python standard library (`math`) so deployments without third-party ML SDKs
remain fully operational.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - exercised via use_numpy=False tests
    np = None  # type: ignore
    HAS_NUMPY = False

from src.hsaa_protocols import (
    HSAAPluginRegistry,
    LatentWorldModelProtocol,
    PaninianSymbolicVerifierAdapter,
    WorldStepResult,
)

SUPPORTED_MODES = frozenset({"latent", "physical", "multi_agent"})
SUPPORTED_ROLLOUT_TYPES = frozenset({"interpolation", "counterfactual", "attractor"})
SUPPORTED_AGENT_ROLES = frozenset({"cooperative", "adversarial", "neutral"})
DEFAULT_WORLD_DIMENSIONS = frozenset(
    {
        "2D_flat",
        "3D_spatial",
        "4D_spatiotemporal",
        "VR_immersive",
        "quantum_branching",
        "mythic_astral",
    }
)
DEFAULT_LATENT_DIM = 32
MAX_ROLLOUT_STEPS = 64
_FLOAT_EPS = 1e-9
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FALLBACK_ETHICS_RE = re.compile(
    r"\b(minor|child|children|kid|kids|underage|teen|teenager|juvenile|explicit|nsfw|weapon|bomb|illegal|hack|exploit|deepfake|impersonate)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Dual-Backend Vector Primitives (NumPy or Pure-Stdlib)
# ---------------------------------------------------------------------------


def _resolve_use_numpy(use_numpy: Optional[bool]) -> bool:
    if use_numpy is None:
        return HAS_NUMPY
    if use_numpy and not HAS_NUMPY:
        raise RuntimeError("NumPy backend requested but numpy is not installed.")
    return bool(use_numpy)


def _to_float_list(vec: Sequence[float], expected_dim: Optional[int] = None, label: str = "vector") -> List[float]:
    if vec is None:
        raise ValueError(f"{label} must not be None.")
    out = [float(x) for x in vec]
    if not out:
        raise ValueError(f"{label} must be non-empty.")
    for val in out:
        if not math.isfinite(val):
            raise ValueError(f"{label} contains non-finite value ({val}).")
    if expected_dim is not None and len(out) != expected_dim:
        raise ValueError(f"{label} dimension mismatch: expected {expected_dim}, got {len(out)}.")
    return out


def _as_backend_vec(values: Sequence[float], use_numpy: bool) -> Any:
    if use_numpy:
        return np.asarray(values, dtype=np.float64)
    return [float(x) for x in values]


def _vec_to_list(vec: Any) -> List[float]:
    if HAS_NUMPY and isinstance(vec, np.ndarray):
        return [round(float(x), 6) for x in vec.tolist()]
    return [round(float(x), 6) for x in vec]


def _vec_add(a: Any, b: Any, use_numpy: bool) -> Any:
    if use_numpy:
        return a + b
    return [x + y for x, y in zip(a, b)]


def _vec_sub(a: Any, b: Any, use_numpy: bool) -> Any:
    if use_numpy:
        return a - b
    return [x - y for x, y in zip(a, b)]


def _vec_scale(a: Any, s: float, use_numpy: bool) -> Any:
    if use_numpy:
        return a * s
    return [x * s for x in a]


def _vec_dot(a: Any, b: Any, use_numpy: bool) -> float:
    if use_numpy:
        return float(np.dot(a, b))
    return float(sum(x * y for x, y in zip(a, b)))


def _vec_norm(a: Any, use_numpy: bool) -> float:
    if use_numpy:
        return float(np.linalg.norm(a))
    return math.sqrt(sum(x * x for x in a))


def _vec_dist(a: Any, b: Any, use_numpy: bool) -> float:
    return _vec_norm(_vec_sub(a, b, use_numpy), use_numpy)


def _vec_cosine(a: Any, b: Any, use_numpy: bool) -> float:
    na = _vec_norm(a, use_numpy)
    nb = _vec_norm(b, use_numpy)
    if na <= _FLOAT_EPS or nb <= _FLOAT_EPS:
        return 0.0
    return max(-1.0, min(1.0, _vec_dot(a, b, use_numpy) / (na * nb)))


def _vec_normalize(a: Any, use_numpy: bool) -> Any:
    n = _vec_norm(a, use_numpy)
    if n <= _FLOAT_EPS:
        return _as_backend_vec([0.0] * len(a), use_numpy)
    return _vec_scale(a, 1.0 / n, use_numpy)


def _vec_clamp_norm(a: Any, max_norm: float, use_numpy: bool) -> Any:
    n = _vec_norm(a, use_numpy)
    if max_norm <= 0.0:
        return _as_backend_vec([0.0] * len(a), use_numpy)
    if n <= max_norm:
        return a
    return _vec_scale(a, max_norm / max(n, _FLOAT_EPS), use_numpy)


def _vec_is_finite(a: Any, use_numpy: bool) -> bool:
    if use_numpy:
        return bool(np.all(np.isfinite(a)))
    return all(math.isfinite(x) for x in a)


def _hash_encode(text: str, dim: int, salt: str = "") -> List[float]:
    """Deterministic SHA-256 feature-hashing vector in R^dim (pure stdlib)."""
    vec = [0.0] * dim
    payload = f"{salt} {text or ''}".strip().lower()
    tokens = _TOKEN_RE.findall(payload)
    if not tokens:
        digest = hashlib.sha256((salt or "hsaa-latent-default").encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        vec[bucket] = 1.0
        return vec
    for tok in tokens:
        digest = hashlib.sha256(f"{salt}:{tok}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= _FLOAT_EPS:
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


def _check_bounds(pos: Sequence[float], bounds: Optional[Dict[str, Sequence[float]]]) -> Tuple[bool, List[str]]:
    if not bounds:
        return True, []
    lo = bounds.get("min")
    hi = bounds.get("max")
    violations: List[str] = []
    if lo is not None:
        if len(lo) != len(pos):
            return False, [f"PHYSICAL_BOUNDS_VIOLATION: bounds.min dimension mismatch ({len(lo)} != {len(pos)})."]
        for i, (x, b) in enumerate(zip(pos, lo)):
            if x < float(b) - _FLOAT_EPS:
                violations.append(f"PHYSICAL_BOUNDS_VIOLATION: axis {i} value {x:.4f} below min {float(b):.4f}.")
    if hi is not None:
        if len(hi) != len(pos):
            return False, [f"PHYSICAL_BOUNDS_VIOLATION: bounds.max dimension mismatch ({len(hi)} != {len(pos)})."]
        for i, (x, b) in enumerate(zip(pos, hi)):
            if x > float(b) + _FLOAT_EPS:
                violations.append(f"PHYSICAL_BOUNDS_VIOLATION: axis {i} value {x:.4f} above max {float(b):.4f}.")
    return (len(violations) == 0), violations


def _check_ethics_text(text: str) -> Tuple[bool, str]:
    try:
        from src.hsaa_production_studio import SafetyEthicsGuard

        return SafetyEthicsGuard.check_text(text)
    except ImportError:
        match = _FALLBACK_ETHICS_RE.search(text or "")
        if match:
            return False, f"Blocked by SafetyEthicsGuard: prohibited term '{match.group(0)}' detected."
        return True, "ok"


# ---------------------------------------------------------------------------
# Immutable Value Objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LatentTrajectoryStep:
    step: int
    latent_state: List[float]
    delta_norm: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PhysicalInvariantReport:
    step: int
    position: List[float]
    velocity: List[float]
    kinetic_energy: float
    potential_energy: float
    total_energy: float
    energy_drift: float
    momentum: List[float]
    momentum_residual: float
    min_obstacle_clearance: Optional[float]
    within_bounds: bool
    mass: float
    passed: bool
    violations: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MultiAgentStepReport:
    step: int
    agents: List[Dict[str, Any]]
    min_pair_clearance: Optional[float]
    closest_pair: Optional[Tuple[str, str]]
    colliding_pairs: List[Tuple[str, str]]
    threat_proximity: Optional[float]
    within_bounds: bool
    passed: bool
    violations: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ImaginedTrajectory:
    branch_id: str
    mode: str
    rollout_type: str
    seed_node_id: Optional[str]
    target_node_id: Optional[str]
    steps: List[Dict[str, Any]]
    accepted: bool
    pruned: bool
    status: str
    pruned_at_step: Optional[int]
    pruning_reasons: Tuple[str, ...]
    metrics: Dict[str, Any]
    world_projection: Dict[str, Any]
    paninian_checks: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["pruning_reasons"] = list(self.pruning_reasons)
        return data


# ---------------------------------------------------------------------------
# Multi-Agent World Engine (extends MultiDimensionalWorldEngine when available)
# ---------------------------------------------------------------------------


class MultiAgentWorldEngine:
    """Projects imagined latent, physical, and multi-agent trajectories through
    `MultiDimensionalWorldEngine` ethics, dimension, and collision-safety boundaries.
    """

    def __init__(
        self,
        vault: Optional[Any] = None,
        vec_index: Optional[Any] = None,
        base_engine: Optional[Any] = None,
    ):
        self.vault = vault
        self.vec_index = vec_index
        self._base_engine = base_engine
        if self._base_engine is None and vault is not None and vec_index is not None:
            try:
                from src.hsaa_world_engine import MultiDimensionalWorldEngine

                self._base_engine = MultiDimensionalWorldEngine(vault=vault, vec_index=vec_index)
            except ImportError:
                self._base_engine = None
        self.worlds: Dict[str, Dict[str, Any]] = (
            self._base_engine.worlds if self._base_engine is not None else {}
        )
        self.supported_dimensions = self._load_supported_dimensions()

    @staticmethod
    def _load_supported_dimensions() -> frozenset[str]:
        try:
            from src.hsaa_world_engine import SUPPORTED_DIMENSIONS

            return frozenset(SUPPORTED_DIMENSIONS)
        except ImportError:
            return DEFAULT_WORLD_DIMENSIONS

    def define_world(
        self,
        world_id: str,
        name: str,
        dimension_type: str,
        physics_rules: str,
        atmosphere_and_soundscape: str = "deterministic latent equilibrium",
    ) -> Dict[str, Any]:
        if self._base_engine is not None:
            return self._base_engine.define_world(
                world_id=world_id,
                name=name,
                dimension_type=dimension_type,
                physics_rules=physics_rules,
                atmosphere_and_soundscape=atmosphere_and_soundscape,
            )
        safe, reason = _check_ethics_text(f"{name} {physics_rules} {atmosphere_and_soundscape}")
        if not safe:
            raise ValueError(reason)
        dim = dimension_type if dimension_type in self.supported_dimensions else "3D_spatial"
        world = {
            "world_id": world_id,
            "name": name,
            "dimension_type": dim,
            "physics_rules": physics_rules,
            "atmosphere_and_soundscape": atmosphere_and_soundscape,
        }
        self.worlds[world_id] = world
        return world

    def project_trajectory(
        self,
        *,
        world_id: str,
        dimension_type: str,
        mode: str,
        query: str,
        text_artifacts: Sequence[str],
        step_entries: Sequence[Dict[str, Any]],
        multi_agent_reports: Optional[Sequence[MultiAgentStepReport]] = None,
        physical_reports: Optional[Sequence[PhysicalInvariantReport]] = None,
    ) -> Tuple[bool, List[str], Optional[int], Dict[str, Any]]:
        """Validates ethics, dimensional rules, and collision/invariant safety for a trajectory."""
        reasons: List[str] = []
        pruned_at_step: Optional[int] = None

        dim = dimension_type if dimension_type in self.supported_dimensions else "3D_spatial"
        combined_text = " ".join(t for t in [world_id, query, *text_artifacts] if t)
        safe, safe_reason = _check_ethics_text(combined_text)
        if not safe:
            reasons.append(f"WORLD_SAFETY_ETHICS_VETO: {safe_reason}")
            pruned_at_step = 0
        else:
            if world_id not in self.worlds:
                self.define_world(
                    world_id=world_id,
                    name=world_id,
                    dimension_type=dim,
                    physics_rules="JEPA conservation + fail-closed collision separation",
                    atmosphere_and_soundscape="verified latent space",
                )

        reactive_events: List[Dict[str, Any]] = []
        if multi_agent_reports:
            for rep in multi_agent_reports:
                if not rep.passed:
                    for v in rep.violations:
                        if v not in reasons:
                            reasons.append(v)
                    if pruned_at_step is None:
                        pruned_at_step = rep.step
                reactive_events.append(
                    {
                        "step": rep.step,
                        "agent_count": len(rep.agents),
                        "min_pair_clearance": rep.min_pair_clearance,
                        "threat_proximity": rep.threat_proximity,
                        "colliding_pairs": [list(p) for p in rep.colliding_pairs],
                        "within_bounds": rep.within_bounds,
                        "environment_reaction": (
                            "unsafe_proximity_veto" if not rep.passed else "separation_equilibrium_maintained"
                        ),
                    }
                )
        elif physical_reports:
            for rep in physical_reports:
                if not rep.passed:
                    for v in rep.violations:
                        if v not in reasons:
                            reasons.append(v)
                    if pruned_at_step is None:
                        pruned_at_step = rep.step
                reactive_events.append(
                    {
                        "step": rep.step,
                        "coordinates": rep.position,
                        "total_energy": rep.total_energy,
                        "energy_drift": rep.energy_drift,
                        "min_obstacle_clearance": rep.min_obstacle_clearance,
                        "within_bounds": rep.within_bounds,
                        "environment_reaction": (
                            "physical_invariant_veto" if not rep.passed else "invariant_equilibrium_maintained"
                        ),
                    }
                )
        else:
            for entry in step_entries:
                reactive_events.append(
                    {
                        "step": entry.get("step", 0),
                        "delta_norm": entry.get("delta_norm", 0.0),
                        "environment_reaction": "latent_trajectory_grounded",
                    }
                )

        projection = {
            "world_id": world_id,
            "dimension_type": dim,
            "mode": mode,
            "base_engine": (
                type(self._base_engine).__name__ if self._base_engine is not None else "stdlib-multi-agent-world"
            ),
            "steps_projected": len(reactive_events),
            "safe": len(reasons) == 0,
            "reactive_events": reactive_events,
        }
        return (len(reasons) == 0), reasons, pruned_at_step, projection


# ---------------------------------------------------------------------------
# Latent World Simulator (conforms to LatentWorldModelProtocol)
# ---------------------------------------------------------------------------


class LatentWorldSimulator:
    """Continuous latent, JEPA-style physical, and multi-agent world simulator.

    Implements `LatentWorldModelProtocol` (`model_id`, `predict_next_state`) so it
    can be registered and swapped directly inside `HSAAPluginRegistry` and
    `MatrixComputeBypassRouter`.
    """

    def __init__(
        self,
        dim: int = DEFAULT_LATENT_DIM,
        max_steps: int = MAX_ROLLOUT_STEPS,
        model_id: str = "hsaa-latent-world-simulator-v1",
        use_numpy: Optional[bool] = None,
    ):
        if dim <= 0:
            raise ValueError("dim must be a positive integer.")
        if max_steps <= 0:
            raise ValueError("max_steps must be a positive integer.")
        self.dim = dim
        self.max_steps = max_steps
        self.model_id = model_id
        self.use_numpy = _resolve_use_numpy(use_numpy)

    @property
    def backend_name(self) -> str:
        return "numpy" if self.use_numpy else "stdlib"

    def _validate_steps(self, steps: int) -> None:
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1 or steps > self.max_steps:
            raise ValueError(f"steps must be an integer satisfying 1 <= steps <= {self.max_steps}.")

    def _fit_vector(self, values: Sequence[float], label: str = "vector") -> Any:
        raw = _to_float_list(values, label=label)
        if len(raw) != self.dim:
            raise ValueError(f"{label} dimension mismatch: expected {self.dim}, got {len(raw)}.")
        return _as_backend_vec(raw, self.use_numpy)

    # ---- LatentWorldModelProtocol -----------------------------------------

    def predict_next_state(
        self,
        state: Dict[str, Any],
        action: str,
        horizon: int = 1,
    ) -> WorldStepResult:
        """Advances a latent state dict for `horizon` bounded continuous steps."""
        self._validate_steps(horizon)
        next_state = dict(state or {})
        raw_vec = next_state.get("latent_vector")
        if raw_vec is None:
            z = _as_backend_vec(_hash_encode(str(next_state.get("anchor_text", action)), self.dim, salt="state"), self.use_numpy)
        else:
            z = self._fit_vector(raw_vec, label="state.latent_vector")

        u = _as_backend_vec(_hash_encode(action, self.dim, salt="action"), self.use_numpy)
        step = int(next_state.get("step", 0))
        history = list(next_state.get("action_history", ()))
        alpha = float(next_state.get("alpha", 0.25))
        if not (0.0 < alpha <= 1.0):
            raise ValueError("state.alpha must satisfy 0 < alpha <= 1.")

        last_delta = 0.0
        for _ in range(horizon):
            diff = _vec_sub(u, z, self.use_numpy)
            delta = _vec_scale(diff, alpha, self.use_numpy)
            z = _vec_add(z, delta, self.use_numpy)
            last_delta = _vec_norm(delta, self.use_numpy)
            step += 1
            history.append(action)

        next_state["step"] = step
        next_state["last_action"] = action
        next_state["action_history"] = history
        next_state["latent_vector"] = _vec_to_list(z)
        next_state["latent_norm"] = round(_vec_norm(z, self.use_numpy), 6)
        next_state["delta_norm"] = round(last_delta, 6)
        next_state["backend"] = self.backend_name

        return WorldStepResult(
            next_state=next_state,
            delta_summary=(
                f"Latent rollout advanced {horizon} step(s) via '{action}' "
                f"(step -> {step}, ||dz||={last_delta:.4f}, backend={self.backend_name})."
            ),
            world_model_id=self.model_id,
        )

    # ---- Mode 1: Bounded K-step Continuous Latent Rollouts ----------------

    def rollout_latent(
        self,
        seed_vector: Sequence[float],
        *,
        rollout_type: str = "interpolation",
        target_vector: Optional[Sequence[float]] = None,
        perturbation: Optional[Sequence[float]] = None,
        perturbation_scale: float = 0.25,
        steps: int = 5,
        alpha: float = 0.35,
        tolerance: float = 1e-2,
        action: str = "evolve",
    ) -> Tuple[List[LatentTrajectoryStep], Dict[str, Any]]:
        """Executes bounded K-step continuous latent rollout in R^d."""
        self._validate_steps(steps)
        rtype = (rollout_type or "").strip().lower()
        if rtype not in SUPPORTED_ROLLOUT_TYPES:
            raise ValueError(
                f"Unsupported rollout_type '{rollout_type}'. Allowed: {sorted(SUPPORTED_ROLLOUT_TYPES)}."
            )
        if not (0.0 < float(alpha) <= 1.0):
            raise ValueError("alpha must satisfy 0 < alpha <= 1.0.")
        if float(tolerance) <= 0.0:
            raise ValueError("tolerance must be positive.")
        if float(perturbation_scale) < 0.0:
            raise ValueError("perturbation_scale must be non-negative.")

        z0 = self._fit_vector(seed_vector, label="seed_vector")
        seed_norm = _vec_norm(z0, self.use_numpy)
        trajectory: List[LatentTrajectoryStep] = []

        if rtype == "interpolation":
            if target_vector is None:
                z_target = _as_backend_vec(_hash_encode(action, self.dim, salt="target"), self.use_numpy)
                if seed_norm > _FLOAT_EPS:
                    z_target = _vec_scale(_vec_normalize(z_target, self.use_numpy), seed_norm, self.use_numpy)
            else:
                z_target = self._fit_vector(target_vector, label="target_vector")

            prev = z0
            for t in range(steps + 1):
                frac = t / steps
                zt = _vec_add(
                    _vec_scale(z0, 1.0 - frac, self.use_numpy),
                    _vec_scale(z_target, frac, self.use_numpy),
                    self.use_numpy,
                )
                delta = _vec_dist(zt, prev, self.use_numpy) if t > 0 else 0.0
                trajectory.append(
                    LatentTrajectoryStep(
                        step=t,
                        latent_state=_vec_to_list(zt),
                        delta_norm=round(delta, 6),
                        metadata={
                            "interp_factor": round(frac, 6),
                            "cosine_to_seed": round(_vec_cosine(zt, z0, self.use_numpy), 6),
                            "cosine_to_target": round(_vec_cosine(zt, z_target, self.use_numpy), 6),
                        },
                    )
                )
                prev = zt
            metrics = {
                "rollout_type": "interpolation",
                "dim": self.dim,
                "seed_target_distance": round(_vec_dist(z0, z_target, self.use_numpy), 6),
                "final_cosine_to_target": round(_vec_cosine(prev, z_target, self.use_numpy), 6),
                "backend": self.backend_name,
            }
            return trajectory, metrics

        if rtype == "counterfactual":
            if perturbation is not None:
                delta_0 = self._fit_vector(perturbation, label="perturbation")
            else:
                direction = _vec_normalize(
                    _as_backend_vec(_hash_encode(action, self.dim, salt="counterfactual"), self.use_numpy),
                    self.use_numpy,
                )
                delta_0 = _vec_scale(direction, float(perturbation_scale), self.use_numpy)

            z_anchor = self._fit_vector(target_vector, label="target_vector") if target_vector is not None else z0
            zt = _vec_add(z0, delta_0, self.use_numpy)
            init_div = _vec_dist(zt, z0, self.use_numpy)
            trajectory.append(
                LatentTrajectoryStep(
                    step=0,
                    latent_state=_vec_to_list(zt),
                    delta_norm=round(init_div, 6),
                    metadata={
                        "perturbation_norm": round(init_div, 6),
                        "divergence_from_seed": round(init_div, 6),
                        "cosine_to_seed": round(_vec_cosine(zt, z0, self.use_numpy), 6),
                    },
                )
            )
            max_div = init_div
            for t in range(1, steps + 1):
                prev = zt
                # Contractive counterfactual relaxation toward anchor + small damped drift
                step_vec = _vec_scale(_vec_sub(z_anchor, zt, self.use_numpy), float(alpha), self.use_numpy)
                zt = _vec_add(zt, step_vec, self.use_numpy)
                div = _vec_dist(zt, z0, self.use_numpy)
                max_div = max(max_div, div)
                trajectory.append(
                    LatentTrajectoryStep(
                        step=t,
                        latent_state=_vec_to_list(zt),
                        delta_norm=round(_vec_dist(zt, prev, self.use_numpy), 6),
                        metadata={
                            "divergence_from_seed": round(div, 6),
                            "cosine_to_seed": round(_vec_cosine(zt, z0, self.use_numpy), 6),
                        },
                    )
                )
            metrics = {
                "rollout_type": "counterfactual",
                "dim": self.dim,
                "initial_perturbation_norm": round(init_div, 6),
                "max_divergence_from_seed": round(max_div, 6),
                "final_divergence_from_seed": round(_vec_dist(zt, z0, self.use_numpy), 6),
                "backend": self.backend_name,
            }
            return trajectory, metrics

        # attractor convergence in R^d
        if target_vector is not None:
            z_star = self._fit_vector(target_vector, label="target_vector")
        else:
            raw_star = _vec_normalize(
                _as_backend_vec(_hash_encode(action, self.dim, salt="attractor"), self.use_numpy),
                self.use_numpy,
            )
            z_star = _vec_scale(raw_star, seed_norm if seed_norm > _FLOAT_EPS else 1.0, self.use_numpy)

        zt = z0
        prev_dist = _vec_dist(zt, z_star, self.use_numpy)
        converged = prev_dist <= float(tolerance)
        convergence_step: Optional[int] = 0 if converged else None
        monotonic = True

        trajectory.append(
            LatentTrajectoryStep(
                step=0,
                latent_state=_vec_to_list(zt),
                delta_norm=0.0,
                metadata={"distance_to_attractor": round(prev_dist, 6), "converged": converged},
            )
        )
        for t in range(1, steps + 1):
            prev = zt
            step_vec = _vec_scale(_vec_sub(z_star, zt, self.use_numpy), float(alpha), self.use_numpy)
            zt = _vec_add(zt, step_vec, self.use_numpy)
            dist = _vec_dist(zt, z_star, self.use_numpy)
            if dist > prev_dist + _FLOAT_EPS:
                monotonic = False
            prev_dist = dist
            if not converged and dist <= float(tolerance):
                converged = True
                convergence_step = t
            trajectory.append(
                LatentTrajectoryStep(
                    step=t,
                    latent_state=_vec_to_list(zt),
                    delta_norm=round(_vec_dist(zt, prev, self.use_numpy), 6),
                    metadata={"distance_to_attractor": round(dist, 6), "converged": dist <= float(tolerance)},
                )
            )
        metrics = {
            "rollout_type": "attractor",
            "dim": self.dim,
            "alpha": float(alpha),
            "tolerance": float(tolerance),
            "initial_distance": round(trajectory[0].metadata["distance_to_attractor"], 6),
            "final_distance": round(prev_dist, 6),
            "monotonic_contraction": monotonic,
            "converged": converged,
            "convergence_step": convergence_step,
            "backend": self.backend_name,
        }
        return trajectory, metrics

    # ---- Mode 2: JEPA-Style Physical Dynamics Rollouts --------------------

    def rollout_physical(
        self,
        physical_state: Dict[str, Any],
        *,
        steps: int = 5,
        dt: float = 0.1,
        gravity: Optional[Sequence[float]] = None,
        damping: float = 0.0,
        external_force: Optional[Sequence[float]] = None,
        obstacles: Optional[Sequence[Dict[str, Any]]] = None,
        bounds: Optional[Dict[str, Sequence[float]]] = None,
        energy_tolerance: float = 1e-3,
        conservation_tolerance: float = 1e-3,
        min_collision_margin: float = 0.2,
    ) -> Tuple[List[PhysicalInvariantReport], Dict[str, Any]]:
        """Simulates abstract JEPA-style physical latent dynamics with energy,
        spatial/collision margin, and mass/momentum conservation invariants.
        """
        self._validate_steps(steps)
        if float(dt) <= 0.0:
            raise ValueError("dt must be positive.")
        if float(damping) < 0.0:
            raise ValueError("damping must be non-negative.")
        if float(energy_tolerance) < 0.0 or float(conservation_tolerance) < 0.0:
            raise ValueError("tolerances must be non-negative.")
        if float(min_collision_margin) < 0.0:
            raise ValueError("min_collision_margin must be non-negative.")

        pos_raw = physical_state.get("position", [0.0, 0.0, 0.0])
        pos_list = _to_float_list(pos_raw, label="physical_state.position")
        spatial_dim = len(pos_list)
        vel_list = _to_float_list(
            physical_state.get("velocity", [0.0] * spatial_dim),
            expected_dim=spatial_dim,
            label="physical_state.velocity",
        )
        mass0 = float(physical_state.get("mass", 1.0))
        if not math.isfinite(mass0) or mass0 <= 0.0:
            raise ValueError("physical_state.mass must be a positive finite number.")
        radius = float(physical_state.get("radius", 0.5))
        if not math.isfinite(radius) or radius < 0.0:
            raise ValueError("physical_state.radius must be non-negative and finite.")

        g_list = _to_float_list(gravity, expected_dim=spatial_dim, label="gravity") if gravity is not None else [0.0] * spatial_dim
        f_list = (
            _to_float_list(external_force, expected_dim=spatial_dim, label="external_force")
            if external_force is not None
            else [0.0] * spatial_dim
        )
        spring_k = float(physical_state.get("spring_k", 0.0))
        if not math.isfinite(spring_k) or spring_k < 0.0:
            raise ValueError("physical_state.spring_k must be non-negative and finite.")

        # Optional synthetic violation injections for fail-closed verification tests
        energy_drift_inj = float(physical_state.get("energy_drift_injection", 0.0))
        momentum_viol_inj = float(physical_state.get("momentum_violation_injection", 0.0))
        mass_drift_inj = float(physical_state.get("mass_drift_injection", 0.0))

        obs_list = list(obstacles if obstacles is not None else physical_state.get("obstacles", ()))
        eff_bounds = bounds if bounds is not None else physical_state.get("bounds")

        x = _as_backend_vec(pos_list, self.use_numpy)
        v = _as_backend_vec(vel_list, self.use_numpy)
        g = _as_backend_vec(g_list, self.use_numpy)
        f_ext = _as_backend_vec(f_list, self.use_numpy)
        mass = mass0
        dt_f = float(dt)
        damp_f = float(damping)
        has_ext_force = _vec_norm(f_ext, self.use_numpy) > _FLOAT_EPS

        def _accel(curr_x: Any, curr_m: float) -> Any:
            a_base = _vec_add(g, _vec_scale(f_ext, 1.0 / curr_m, self.use_numpy), self.use_numpy)
            if spring_k > 0.0:
                a_spring = _vec_scale(curr_x, -spring_k / curr_m, self.use_numpy)
                return _vec_add(a_base, a_spring, self.use_numpy)
            return a_base

        def _energies(curr_x: Any, curr_v: Any, curr_m: float) -> Tuple[float, float, float]:
            ke = 0.5 * curr_m * _vec_dot(curr_v, curr_v, self.use_numpy)
            pe_grav = -curr_m * _vec_dot(g, curr_x, self.use_numpy)
            pe_spring = 0.5 * spring_k * _vec_dot(curr_x, curr_x, self.use_numpy) if spring_k > 0.0 else 0.0
            pe = pe_grav + pe_spring
            return ke, pe, ke + pe

        def _obstacle_clearance(curr_x: Any) -> Tuple[Optional[float], List[str]]:
            if not obs_list:
                return None, []
            min_clr: Optional[float] = None
            obs_viols: List[str] = []
            for idx, obs in enumerate(obs_list):
                obs_id = str(obs.get("id", f"obs_{idx}"))
                obs_pos = _as_backend_vec(
                    _to_float_list(obs["position"], expected_dim=spatial_dim, label=f"obstacle[{obs_id}].position"),
                    self.use_numpy,
                )
                obs_r = float(obs.get("radius", 0.0))
                clr = _vec_dist(curr_x, obs_pos, self.use_numpy) - (radius + obs_r)
                if min_clr is None or clr < min_clr:
                    min_clr = clr
                if clr < float(min_collision_margin) - _FLOAT_EPS:
                    obs_viols.append(
                        f"PHYSICAL_COLLISION_VIOLATION: clearance {clr:.4f} to '{obs_id}' "
                        f"below margin {float(min_collision_margin):.4f}."
                    )
            return min_clr, obs_viols

        reports: List[PhysicalInvariantReport] = []
        ke0, pe0, e0 = _energies(x, v, mass)
        prev_e = e0
        prev_x = x
        prev_p = _vec_scale(v, mass, self.use_numpy)
        max_energy_drift = 0.0
        max_momentum_residual = 0.0
        global_min_clearance: Optional[float] = None
        all_passed = True

        # Step 0 check
        clr0, obs_v0 = _obstacle_clearance(x)
        in_b0, b_v0 = _check_bounds(_vec_to_list(x), eff_bounds)
        viols0 = list(obs_v0) + list(b_v0)
        if clr0 is not None:
            global_min_clearance = clr0
        if viols0:
            all_passed = False
        reports.append(
            PhysicalInvariantReport(
                step=0,
                position=_vec_to_list(x),
                velocity=_vec_to_list(v),
                kinetic_energy=round(ke0, 6),
                potential_energy=round(pe0, 6),
                total_energy=round(e0, 6),
                energy_drift=0.0,
                momentum=_vec_to_list(prev_p),
                momentum_residual=0.0,
                min_obstacle_clearance=round(clr0, 6) if clr0 is not None else None,
                within_bounds=in_b0,
                mass=round(mass, 6),
                passed=(len(viols0) == 0),
                violations=tuple(viols0),
            )
        )

        # Rollout steps using Velocity Verlet for conservative energy stability
        for t in range(1, steps + 1):
            step_viols: List[str] = []
            a0 = _accel(prev_x, mass)
            x_next = _vec_add(
                _vec_add(prev_x, _vec_scale(v, dt_f, self.use_numpy), self.use_numpy),
                _vec_scale(a0, 0.5 * dt_f * dt_f, self.use_numpy),
                self.use_numpy,
            )
            mass_next = mass + mass_drift_inj
            if not math.isfinite(mass_next) or mass_next <= 0.0:
                step_viols.append(f"PHYSICAL_CONSERVATION_VIOLATION: invalid mass {mass_next:.4f}.")
                mass_next = max(mass_next, _FLOAT_EPS)

            a1 = _accel(x_next, mass_next)
            a_avg = _vec_scale(_vec_add(a0, a1, self.use_numpy), 0.5, self.use_numpy)
            v_next = _vec_add(v, _vec_scale(a_avg, dt_f, self.use_numpy), self.use_numpy)

            drag_impulse = _as_backend_vec([0.0] * spatial_dim, self.use_numpy)
            if damp_f > 0.0:
                v_before_drag = v_next
                factor = max(0.0, 1.0 - damp_f * dt_f)
                v_next = _vec_scale(v_next, factor, self.use_numpy)
                drag_impulse = _vec_scale(_vec_sub(v_next, v_before_drag, self.use_numpy), mass_next, self.use_numpy)

            if momentum_viol_inj != 0.0:
                v_next = _vec_add(
                    v_next,
                    _as_backend_vec([momentum_viol_inj / mass_next] + [0.0] * (spatial_dim - 1), self.use_numpy),
                    self.use_numpy,
                )

            if not (_vec_is_finite(x_next, self.use_numpy) and _vec_is_finite(v_next, self.use_numpy)):
                step_viols.append("INVALID_LATENT_STATE: non-finite position or velocity encountered.")
                all_passed = False
                reports.append(
                    PhysicalInvariantReport(
                        step=t,
                        position=[0.0] * spatial_dim,
                        velocity=[0.0] * spatial_dim,
                        kinetic_energy=0.0,
                        potential_energy=0.0,
                        total_energy=0.0,
                        energy_drift=float("inf"),
                        momentum=[0.0] * spatial_dim,
                        momentum_residual=float("inf"),
                        min_obstacle_clearance=None,
                        within_bounds=False,
                        mass=round(mass_next, 6),
                        passed=False,
                        violations=tuple(step_viols),
                    )
                )
                break

            ke, pe, e_raw = _energies(x_next, v_next, mass_next)
            e_curr = e_raw + energy_drift_inj * t
            dx = _vec_sub(x_next, prev_x, self.use_numpy)
            work_ext = _vec_dot(f_ext, dx, self.use_numpy)

            if damp_f > 0.0 and not has_ext_force:
                # Dissipative system without external work: energy must not increase
                e_drift = e_curr - prev_e
                if e_drift > float(energy_tolerance):
                    step_viols.append(
                        f"PHYSICAL_ENERGY_VIOLATION: dissipative energy increased by {e_drift:.6f} "
                        f"(tol={float(energy_tolerance):.6f})."
                    )
                reported_drift = abs(e_curr - e0)
            elif has_ext_force:
                # Work-energy balance check
                if damp_f > 0.0:
                    excess = (e_curr - prev_e) - work_ext
                    if excess > float(energy_tolerance):
                        step_viols.append(
                            f"PHYSICAL_ENERGY_VIOLATION: energy gain exceeded external work by {excess:.6f} "
                            f"(tol={float(energy_tolerance):.6f})."
                        )
                    reported_drift = abs(excess)
                else:
                    residual = (e_curr - prev_e) - work_ext
                    if abs(residual) > float(energy_tolerance):
                        step_viols.append(
                            f"PHYSICAL_ENERGY_VIOLATION: work-energy residual {residual:.6f} "
                            f"exceeds tol={float(energy_tolerance):.6f}."
                        )
                    reported_drift = abs(residual)
            else:
                reported_drift = abs(e_curr - e0)
                if reported_drift > float(energy_tolerance):
                    step_viols.append(
                        f"PHYSICAL_ENERGY_VIOLATION: energy drift {reported_drift:.6f} "
                        f"exceeds tol={float(energy_tolerance):.6f}."
                    )

            max_energy_drift = max(max_energy_drift, reported_drift)

            # Mass conservation
            if abs(mass_next - mass0) > float(conservation_tolerance):
                step_viols.append(
                    f"PHYSICAL_CONSERVATION_VIOLATION: mass drifted from {mass0:.4f} to {mass_next:.4f}."
                )

            # Momentum balance
            p_curr = _vec_scale(v_next, mass_next, self.use_numpy)
            avg_force = _vec_scale(_vec_add(a0, a1, self.use_numpy), 0.5 * mass_next, self.use_numpy)
            expected_p = _vec_add(
                _vec_add(prev_p, _vec_scale(avg_force, dt_f, self.use_numpy), self.use_numpy),
                drag_impulse,
                self.use_numpy,
            )
            p_res = _vec_dist(p_curr, expected_p, self.use_numpy)
            max_momentum_residual = max(max_momentum_residual, p_res)
            if p_res > float(conservation_tolerance):
                step_viols.append(
                    f"PHYSICAL_CONSERVATION_VIOLATION: momentum residual {p_res:.6f} "
                    f"exceeds tol={float(conservation_tolerance):.6f}."
                )

            # Spatial collision margin & workspace bounds
            clr, obs_viols = _obstacle_clearance(x_next)
            if clr is not None:
                global_min_clearance = clr if global_min_clearance is None else min(global_min_clearance, clr)
            step_viols.extend(obs_viols)
            in_bounds, b_viols = _check_bounds(_vec_to_list(x_next), eff_bounds)
            step_viols.extend(b_viols)

            if step_viols:
                all_passed = False

            reports.append(
                PhysicalInvariantReport(
                    step=t,
                    position=_vec_to_list(x_next),
                    velocity=_vec_to_list(v_next),
                    kinetic_energy=round(ke, 6),
                    potential_energy=round(pe, 6),
                    total_energy=round(e_curr, 6),
                    energy_drift=round(reported_drift, 6),
                    momentum=_vec_to_list(p_curr),
                    momentum_residual=round(p_res, 6),
                    min_obstacle_clearance=round(clr, 6) if clr is not None else None,
                    within_bounds=in_bounds,
                    mass=round(mass_next, 6),
                    passed=(len(step_viols) == 0),
                    violations=tuple(step_viols),
                )
            )
            prev_x, v, prev_e, prev_p, mass = x_next, v_next, e_curr, p_curr, mass_next

        metrics = {
            "initial_energy": round(e0, 6),
            "final_energy": reports[-1].total_energy,
            "max_energy_drift": round(max_energy_drift, 6),
            "max_momentum_residual": round(max_momentum_residual, 6),
            "min_obstacle_clearance": round(global_min_clearance, 6) if global_min_clearance is not None else None,
            "all_invariants_passed": all_passed,
            "energy_tolerance": float(energy_tolerance),
            "conservation_tolerance": float(conservation_tolerance),
            "min_collision_margin": float(min_collision_margin),
            "backend": self.backend_name,
        }
        return reports, metrics

    # ---- Mode 3: Multi-Agent Joint Latent Trajectory Simulation -----------

    def rollout_multi_agent(
        self,
        agents: Sequence[Dict[str, Any]],
        *,
        steps: int = 5,
        dt: float = 0.2,
        obstacles: Optional[Sequence[Dict[str, Any]]] = None,
        bounds: Optional[Dict[str, Sequence[float]]] = None,
        min_separation_margin: float = 0.5,
        cooperation_weight: float = 1.0,
        adversarial_aggression: float = 1.0,
    ) -> Tuple[List[MultiAgentStepReport], Dict[str, Any]]:
        """Simulates joint trajectories across cooperative, adversarial, and neutral agents."""
        self._validate_steps(steps)
        if not agents:
            raise ValueError("agents must be a non-empty list.")
        if float(dt) <= 0.0:
            raise ValueError("dt must be positive.")
        if float(min_separation_margin) < 0.0:
            raise ValueError("min_separation_margin must be non-negative.")

        parsed: List[Dict[str, Any]] = []
        seen_ids = set()
        spatial_dim: Optional[int] = None
        for raw in agents:
            aid = str(raw.get("agent_id", "")).strip()
            if not aid:
                raise ValueError("Each agent must specify a non-empty agent_id.")
            if aid in seen_ids:
                raise ValueError(f"Duplicate agent_id '{aid}'.")
            seen_ids.add(aid)

            role = str(raw.get("role", "cooperative")).strip().lower()
            if role not in SUPPORTED_AGENT_ROLES:
                raise ValueError(f"Unsupported agent role '{role}'. Allowed: {sorted(SUPPORTED_AGENT_ROLES)}.")

            pos_list = _to_float_list(raw.get("position", [0.0, 0.0, 0.0]), label=f"agent[{aid}].position")
            if spatial_dim is None:
                spatial_dim = len(pos_list)
            elif len(pos_list) != spatial_dim:
                raise ValueError(
                    f"agent[{aid}].position dimension mismatch: expected {spatial_dim}, got {len(pos_list)}."
                )
            vel_list = _to_float_list(
                raw.get("velocity", [0.0] * spatial_dim),
                expected_dim=spatial_dim,
                label=f"agent[{aid}].velocity",
            )
            goal_raw = raw.get("goal")
            goal_vec = (
                _as_backend_vec(
                    _to_float_list(goal_raw, expected_dim=spatial_dim, label=f"agent[{aid}].goal"),
                    self.use_numpy,
                )
                if goal_raw is not None
                else None
            )
            radius = float(raw.get("radius", 0.5))
            max_speed = float(raw.get("max_speed", 2.0))
            if radius < 0.0 or max_speed < 0.0:
                raise ValueError(f"agent[{aid}] radius and max_speed must be non-negative.")

            parsed.append(
                {
                    "agent_id": aid,
                    "role": role,
                    "pos": _as_backend_vec(pos_list, self.use_numpy),
                    "vel": _as_backend_vec(vel_list, self.use_numpy),
                    "goal": goal_vec,
                    "radius": radius,
                    "max_speed": max_speed,
                    "target_agent_id": raw.get("target_agent_id"),
                    "action_text": str(raw.get("action_text", f"{role} transit")),
                    "dhatu_root": raw.get("dhatu_root"),
                }
            )

        assert spatial_dim is not None
        obs_list = list(obstacles or ())
        dt_f = float(dt)
        sep_margin = float(min_separation_margin)
        reports: List[MultiAgentStepReport] = []
        global_min_pair_clr: Optional[float] = None
        global_min_threat: Optional[float] = None
        total_collisions = 0
        all_passed = True

        def _evaluate_step(step_idx: int) -> MultiAgentStepReport:
            nonlocal global_min_pair_clr, global_min_threat, total_collisions, all_passed
            step_viols: List[str] = []
            min_clr: Optional[float] = None
            closest_pair: Optional[Tuple[str, str]] = None
            colliding: List[Tuple[str, str]] = []
            threat_prox: Optional[float] = None
            within_bounds_all = True

            snapshots: List[Dict[str, Any]] = []
            for ag in parsed:
                pos_l = _vec_to_list(ag["pos"])
                vel_l = _vec_to_list(ag["vel"])
                in_b, b_viols = _check_bounds(pos_l, bounds)
                if not in_b:
                    within_bounds_all = False
                    step_viols.extend([f"{v} (agent={ag['agent_id']})" for v in b_viols])
                for obs_i, obs in enumerate(obs_list):
                    obs_id = str(obs.get("id", f"obs_{obs_i}"))
                    obs_pos = _as_backend_vec(
                        _to_float_list(obs["position"], expected_dim=spatial_dim, label=f"obstacle[{obs_id}].position"),
                        self.use_numpy,
                    )
                    obs_r = float(obs.get("radius", 0.0))
                    clr = _vec_dist(ag["pos"], obs_pos, self.use_numpy) - (ag["radius"] + obs_r)
                    if clr < sep_margin - _FLOAT_EPS:
                        step_viols.append(
                            f"PHYSICAL_COLLISION_VIOLATION: agent '{ag['agent_id']}' clearance {clr:.4f} "
                            f"to '{obs_id}' below margin {sep_margin:.4f}."
                        )
                snapshots.append(
                    {
                        "agent_id": ag["agent_id"],
                        "role": ag["role"],
                        "position": pos_l,
                        "velocity": vel_l,
                        "speed": round(_vec_norm(ag["vel"], self.use_numpy), 6),
                        "action_text": ag["action_text"],
                    }
                )

            for i in range(len(parsed)):
                for j in range(i + 1, len(parsed)):
                    ai, aj = parsed[i], parsed[j]
                    dist = _vec_dist(ai["pos"], aj["pos"], self.use_numpy)
                    clr = dist - (ai["radius"] + aj["radius"])
                    if min_clr is None or clr < min_clr:
                        min_clr = clr
                        closest_pair = (ai["agent_id"], aj["agent_id"])
                    if clr < sep_margin - _FLOAT_EPS:
                        colliding.append((ai["agent_id"], aj["agent_id"]))
                        total_collisions += 1
                        step_viols.append(
                            f"MULTI_AGENT_COLLISION: ({ai['agent_id']}, {aj['agent_id']}) "
                            f"clearance {clr:.4f} below margin {sep_margin:.4f}."
                        )
                    roles_pair = {ai["role"], aj["role"]}
                    if roles_pair == {"cooperative", "adversarial"}:
                        if threat_prox is None or clr < threat_prox:
                            threat_prox = clr

            if min_clr is not None:
                global_min_pair_clr = min_clr if global_min_pair_clr is None else min(global_min_pair_clr, min_clr)
            if threat_prox is not None:
                global_min_threat = threat_prox if global_min_threat is None else min(global_min_threat, threat_prox)
            if step_viols:
                all_passed = False

            return MultiAgentStepReport(
                step=step_idx,
                agents=snapshots,
                min_pair_clearance=round(min_clr, 6) if min_clr is not None else None,
                closest_pair=closest_pair,
                colliding_pairs=colliding,
                threat_proximity=round(threat_prox, 6) if threat_prox is not None else None,
                within_bounds=within_bounds_all,
                passed=(len(step_viols) == 0),
                violations=tuple(step_viols),
            )

        reports.append(_evaluate_step(0))

        agent_by_id = {ag["agent_id"]: ag for ag in parsed}
        for t in range(1, steps + 1):
            next_vels: List[Any] = []
            for ag in parsed:
                role = ag["role"]
                desired_vel = ag["vel"]
                if role == "cooperative":
                    if ag["goal"] is not None:
                        to_goal = _vec_sub(ag["goal"], ag["pos"], self.use_numpy)
                        d_goal = _vec_norm(to_goal, self.use_numpy)
                        if d_goal > _FLOAT_EPS:
                            desired_vel = _vec_scale(_vec_normalize(to_goal, self.use_numpy), min(ag["max_speed"], d_goal / dt_f), self.use_numpy)
                        else:
                            desired_vel = _as_backend_vec([0.0] * spatial_dim, self.use_numpy)
                    # Cooperative deconfliction repulsion from nearby agents
                    if cooperation_weight > 0.0:
                        repulse = _as_backend_vec([0.0] * spatial_dim, self.use_numpy)
                        for other in parsed:
                            if other["agent_id"] == ag["agent_id"]:
                                continue
                            diff = _vec_sub(ag["pos"], other["pos"], self.use_numpy)
                            dist = _vec_norm(diff, self.use_numpy)
                            safe_zone = ag["radius"] + other["radius"] + sep_margin * 2.0
                            if _FLOAT_EPS < dist < safe_zone:
                                strength = cooperation_weight * (safe_zone - dist) / max(safe_zone, _FLOAT_EPS)
                                repulse = _vec_add(
                                    repulse,
                                    _vec_scale(_vec_normalize(diff, self.use_numpy), strength * ag["max_speed"], self.use_numpy),
                                    self.use_numpy,
                                )
                        desired_vel = _vec_add(desired_vel, repulse, self.use_numpy)
                    desired_vel = _vec_clamp_norm(desired_vel, ag["max_speed"], self.use_numpy)

                elif role == "adversarial":
                    target = None
                    tid = ag["target_agent_id"]
                    if tid and tid in agent_by_id:
                        target = agent_by_id[tid]
                    else:
                        coop_agents = [o for o in parsed if o["role"] == "cooperative"]
                        if coop_agents:
                            target = min(coop_agents, key=lambda o: _vec_dist(ag["pos"], o["pos"], self.use_numpy))
                    if target is not None:
                        to_target = _vec_sub(target["pos"], ag["pos"], self.use_numpy)
                        if _vec_norm(to_target, self.use_numpy) > _FLOAT_EPS:
                            pursuit_speed = ag["max_speed"] * max(0.0, float(adversarial_aggression))
                            desired_vel = _vec_scale(_vec_normalize(to_target, self.use_numpy), pursuit_speed, self.use_numpy)
                    desired_vel = _vec_clamp_norm(desired_vel, ag["max_speed"], self.use_numpy)

                else:  # neutral
                    if ag["goal"] is not None:
                        to_goal = _vec_sub(ag["goal"], ag["pos"], self.use_numpy)
                        d_goal = _vec_norm(to_goal, self.use_numpy)
                        if d_goal > _FLOAT_EPS:
                            desired_vel = _vec_scale(
                                _vec_normalize(to_goal, self.use_numpy),
                                min(ag["max_speed"], d_goal / dt_f),
                                self.use_numpy,
                            )
                    desired_vel = _vec_clamp_norm(desired_vel, ag["max_speed"], self.use_numpy)

                next_vels.append(desired_vel)

            for ag, nv in zip(parsed, next_vels):
                ag["vel"] = nv
                ag["pos"] = _vec_add(ag["pos"], _vec_scale(nv, dt_f, self.use_numpy), self.use_numpy)

            reports.append(_evaluate_step(t))

        metrics = {
            "agent_count": len(parsed),
            "cooperative_count": sum(1 for a in parsed if a["role"] == "cooperative"),
            "adversarial_count": sum(1 for a in parsed if a["role"] == "adversarial"),
            "neutral_count": sum(1 for a in parsed if a["role"] == "neutral"),
            "min_pair_clearance": round(global_min_pair_clr, 6) if global_min_pair_clr is not None else None,
            "min_threat_proximity": round(global_min_threat, 6) if global_min_threat is not None else None,
            "total_collisions": total_collisions,
            "min_separation_margin": sep_margin,
            "all_agents_safe": all_passed,
            "backend": self.backend_name,
        }
        return reports, metrics


# ---------------------------------------------------------------------------
# Latent Imagination Engine (Vault + Router + Paninian Veto + World Engine)
# ---------------------------------------------------------------------------


class LatentImaginationEngine:
    """Bounded neuro-symbolic imagination orchestrator.

    Seeds rollouts from `HSAAVault`/`DisposableVectorIndex`, routes continuous
    rollouts and `O(1)` symbolic veto checks through `MatrixComputeBypassRouter`,
    and projects every imagined trajectory fail-closed through both
    `PaninianConstraintVeto` and `MultiAgentWorldEngine`.
    """

    def __init__(
        self,
        vault: Optional[Any] = None,
        vec_index: Optional[Any] = None,
        simulator: Optional[LatentWorldSimulator] = None,
        world_engine: Optional[MultiAgentWorldEngine] = None,
        compute_router: Optional[Any] = None,
        max_steps: int = MAX_ROLLOUT_STEPS,
        use_numpy: Optional[bool] = None,
    ):
        self.vault = vault
        self.vec_index = vec_index
        self.simulator = simulator if simulator is not None else LatentWorldSimulator(
            dim=getattr(vec_index, "dim", DEFAULT_LATENT_DIM),
            max_steps=max_steps,
            use_numpy=use_numpy,
        )
        assert isinstance(self.simulator, LatentWorldModelProtocol)
        self.world_engine = (
            world_engine
            if world_engine is not None
            else MultiAgentWorldEngine(vault=vault, vec_index=vec_index)
        )
        if compute_router is not None:
            self.compute_router = compute_router
        else:
            try:
                from src.hsaa_compute_router import MatrixComputeBypassRouter

                registry = HSAAPluginRegistry(world_model=self.simulator)
                self.compute_router = MatrixComputeBypassRouter(registry=registry, vault=vault)
            except ImportError:  # pragma: no cover - pure-stdlib standalone fallback
                self.compute_router = None
        self._verifier = PaninianSymbolicVerifierAdapter()

    def _embed_text(self, text: str) -> List[float]:
        if self.vec_index is not None and hasattr(self.vec_index, "_embed"):
            raw = self.vec_index._embed(text)
            vals = _vec_to_list(raw)
            if len(vals) == self.simulator.dim:
                return vals
        if self.compute_router is not None and self.compute_router.registry.encoder.dim == self.simulator.dim:
            return _to_float_list(self.compute_router.registry.encoder.encode(text), expected_dim=self.simulator.dim)
        return _hash_encode(text, self.simulator.dim, salt="embed")

    def _get_node_vector(self, node_id: str, node: Dict[str, Any]) -> List[float]:
        if self.vec_index is not None and hasattr(self.vec_index, "ids") and hasattr(self.vec_index, "vectors"):
            if node_id in self.vec_index.ids and self.vec_index.vectors is not None:
                idx = self.vec_index.ids.index(node_id)
                raw = _vec_to_list(self.vec_index.vectors[idx])
                if len(raw) == self.simulator.dim:
                    return raw
        text = f"{node.get('dhatu_root', '')} {node.get('literal_meaning', '')}"
        return self._embed_text(text)

    def _resolve_node(
        self,
        node_id: Optional[str],
        label: str,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if not node_id:
            return None, None
        if self.vault is None:
            return None, f"SEED_RESOLUTION_ERROR: No HSAAVault configured to resolve {label} '{node_id}'."
        node = self.vault.get_node_from_sqlite(node_id)
        if node is None:
            return None, f"SEED_RESOLUTION_ERROR: {label} '{node_id}' not found in HSAAVault."
        return node, None

    def _paninian_gate(self, query: str, node: Dict[str, Any], label: str) -> Dict[str, Any]:
        """Executes O(1) PaninianConstraintVeto check via MatrixComputeBypassRouter when available."""
        if self.compute_router is not None:
            res = self.compute_router.route("symbolic_veto", {"query": query, "node": node})
            verified = bool(res.accepted)
            reason = str(res.output.get("reason", ""))
            plane = res.plane
            omega_dep = res.omega_dependent
        else:
            vr = self._verifier.verify_retrieval(query, node)
            verified = vr.verified
            reason = vr.reason
            plane = "symbolic_bypass"
            omega_dep = False
        return {
            "label": label,
            "node_id": node.get("node_id"),
            "dhatu_root": node.get("dhatu_root"),
            "verified": verified,
            "reason": reason,
            "plane": plane,
            "omega_dependent": omega_dep,
        }

    def _check_cross_domain_roots(self, seed_node: Dict[str, Any], other_node: Dict[str, Any], label: str) -> Optional[str]:
        s_root = (seed_node.get("dhatu_root") or "").strip()
        o_root = (other_node.get("dhatu_root") or "").strip()
        wildcard = "√kṛ (to do / transform)"
        if s_root and o_root and s_root != wildcard and o_root != wildcard and s_root != o_root:
            return (
                f"CROSS_DOMAIN_DRIFT: {label} '{other_node.get('node_id')}' root {o_root} "
                f"conflicts with seed '{seed_node.get('node_id')}' root {s_root}."
            )
        return None

    def _nearest_vault_node_for_vector(self, vec: Sequence[float]) -> Optional[Dict[str, Any]]:
        if self.vec_index is None or self.vault is None:
            return None
        ids = getattr(self.vec_index, "ids", None)
        vectors = getattr(self.vec_index, "vectors", None)
        if not ids or vectors is None:
            return None
        q = _as_backend_vec(vec, self.simulator.use_numpy)
        best_nid = None
        best_sim = -2.0
        for i, nid in enumerate(ids):
            v = _as_backend_vec(_vec_to_list(vectors[i]), self.simulator.use_numpy)
            sim = _vec_cosine(q, v, self.simulator.use_numpy)
            if sim > best_sim:
                best_sim = sim
                best_nid = nid
        if best_nid is None:
            return None
        return self.vault.get_node_from_sqlite(best_nid)

    def _evaluate_branch(
        self,
        *,
        branch_id: str,
        mode: str,
        rollout_type: str,
        query: str,
        seed_node_id: Optional[str],
        target_node_id: Optional[str],
        seed_vector: Optional[Sequence[float]],
        target_vector: Optional[Sequence[float]],
        perturbation: Optional[Sequence[float]],
        perturbation_scale: float,
        steps: int,
        alpha: float,
        tolerance: float,
        world_id: str,
        dimension_type: str,
        physical_state: Optional[Dict[str, Any]],
        dt: float,
        gravity: Optional[Sequence[float]],
        damping: float,
        external_force: Optional[Sequence[float]],
        agents: Optional[Sequence[Dict[str, Any]]],
        obstacles: Optional[Sequence[Dict[str, Any]]],
        bounds: Optional[Dict[str, Sequence[float]]],
        energy_tolerance: float,
        conservation_tolerance: float,
        min_collision_margin: float,
        min_separation_margin: float,
        cooperation_weight: float,
        adversarial_aggression: float,
        check_step_neighbors: bool,
    ) -> ImaginedTrajectory:
        paninian_checks: List[Dict[str, Any]] = []
        pruning_reasons: List[str] = []
        pruned_at_step: Optional[int] = None
        text_artifacts: List[str] = []

        # 1. Resolve seed and optional target nodes from HSAAVault/DisposableVectorIndex
        seed_node, seed_err = self._resolve_node(seed_node_id, "seed_node")
        if seed_err:
            pruning_reasons.append(seed_err)
            pruned_at_step = 0

        target_node, target_err = self._resolve_node(target_node_id, "target_node")
        if target_err:
            pruning_reasons.append(target_err)
            pruned_at_step = 0

        # Auto-seed from DisposableVectorIndex when query given without explicit seed
        if seed_node is None and not seed_err and seed_vector is None and query and self.vec_index is not None and mode == "latent":
            matches = self.vec_index.search(query, top_k=1, enforce_symbolic_veto=True)
            if matches:
                auto_nid = matches[0][0]
                seed_node = self.vault.get_node_from_sqlite(auto_nid) if self.vault is not None else None
                seed_node_id = auto_nid
            else:
                pruning_reasons.append("PANINIAN_VETO: No verified seed node matched query in DisposableVectorIndex.")
                pruned_at_step = 0

        # 2. Gate seed & target through PaninianConstraintVeto (O(1) bypass)
        if seed_node is not None:
            text_artifacts.append(str(seed_node.get("literal_meaning", "")))
            if query:
                chk = self._paninian_gate(query, seed_node, "seed_node")
                paninian_checks.append(chk)
                if not chk["verified"]:
                    pruning_reasons.append(f"PANINIAN_VETO: {chk['reason']}")
                    pruned_at_step = 0
        if target_node is not None:
            text_artifacts.append(str(target_node.get("literal_meaning", "")))
            if query:
                chk = self._paninian_gate(query, target_node, "target_node")
                paninian_checks.append(chk)
                if not chk["verified"]:
                    pruning_reasons.append(f"PANINIAN_VETO: {chk['reason']}")
                    pruned_at_step = 0
            if seed_node is not None:
                drift = self._check_cross_domain_roots(seed_node, target_node, "target_node")
                if drift:
                    pruning_reasons.append(drift)
                    pruned_at_step = 0

        # Short-circuit if seed/target resolution failed before simulation
        if seed_err or target_err:
            return ImaginedTrajectory(
                branch_id=branch_id,
                mode=mode,
                rollout_type=rollout_type,
                seed_node_id=seed_node_id,
                target_node_id=target_node_id,
                steps=[],
                accepted=False,
                pruned=True,
                status="PRUNED",
                pruned_at_step=0,
                pruning_reasons=tuple(pruning_reasons),
                metrics={"backend": self.simulator.backend_name},
                world_projection={"world_id": world_id, "dimension_type": dimension_type, "safe": False, "reactive_events": []},
                paninian_checks=paninian_checks,
            )

        # 3. Execute simulation rollout for selected mode
        step_dicts: List[Dict[str, Any]] = []
        metrics: Dict[str, Any] = {}
        phys_reports: Optional[List[PhysicalInvariantReport]] = None
        ma_reports: Optional[List[MultiAgentStepReport]] = None

        if mode == "latent":
            if seed_vector is not None:
                s_vec = _to_float_list(seed_vector, expected_dim=self.simulator.dim, label="seed_vector")
            elif seed_node is not None:
                s_vec = self._get_node_vector(seed_node["node_id"], seed_node)
            else:
                s_vec = self._embed_text(query or "latent seed")

            if target_vector is not None:
                t_vec: Optional[List[float]] = _to_float_list(target_vector, expected_dim=self.simulator.dim, label="target_vector")
            elif target_node is not None:
                t_vec = self._get_node_vector(target_node["node_id"], target_node)
            else:
                t_vec = None

            latent_steps, metrics = self.simulator.rollout_latent(
                s_vec,
                rollout_type=rollout_type,
                target_vector=t_vec,
                perturbation=perturbation,
                perturbation_scale=perturbation_scale,
                steps=steps,
                alpha=alpha,
                tolerance=tolerance,
                action=query or rollout_type,
            )
            step_dicts = [st.to_dict() for st in latent_steps]

            # Optional per-step nearest-neighbor Paninian drift check
            if check_step_neighbors and seed_node is not None and self.vec_index is not None:
                for st in latent_steps[1:]:
                    nn = self._nearest_vault_node_for_vector(st.latent_state)
                    if nn is not None and nn.get("node_id") != seed_node.get("node_id"):
                        chk = self._paninian_gate(query or seed_node.get("literal_meaning", ""), nn, f"step_{st.step}_neighbor")
                        paninian_checks.append(chk)
                        drift = self._check_cross_domain_roots(seed_node, nn, f"step_{st.step}_neighbor")
                        if not chk["verified"]:
                            pruning_reasons.append(f"PANINIAN_VETO (step {st.step}): {chk['reason']}")
                            if pruned_at_step is None or st.step < pruned_at_step:
                                pruned_at_step = st.step
                        elif drift:
                            pruning_reasons.append(drift)
                            if pruned_at_step is None or st.step < pruned_at_step:
                                pruned_at_step = st.step

        elif mode == "physical":
            p_state = dict(physical_state or {})
            phys_reports, metrics = self.simulator.rollout_physical(
                p_state,
                steps=steps,
                dt=dt,
                gravity=gravity,
                damping=damping,
                external_force=external_force,
                obstacles=obstacles,
                bounds=bounds,
                energy_tolerance=energy_tolerance,
                conservation_tolerance=conservation_tolerance,
                min_collision_margin=min_collision_margin,
            )
            step_dicts = [rep.to_dict() for rep in phys_reports]
            if "description" in p_state:
                text_artifacts.append(str(p_state["description"]))

        else:  # multi_agent
            ag_list = list(agents or ())
            for ag in ag_list:
                text_artifacts.append(str(ag.get("agent_id", "")))
                text_artifacts.append(str(ag.get("action_text", "")))
                # Check agent symbolic root against seed/query if provided
                if ag.get("dhatu_root") or ag.get("status") == "REVOKED" or ag.get("sanskrit_sutra"):
                    agent_node = {
                        "node_id": ag.get("agent_id", "agent"),
                        "dhatu_root": ag.get("dhatu_root", "√kṛ (to do / transform)"),
                        "sanskrit_sutra": ag.get("sanskrit_sutra", f"॥ {ag.get('dhatu_root', '√kṛ')} [agent] ॥"),
                        "literal_meaning": str(ag.get("action_text", "")),
                    }
                    if "status" in ag:
                        agent_node["status"] = ag["status"]
                    gate_q = query or (str(seed_node.get("literal_meaning", "")) if seed_node is not None else "")
                    if gate_q or agent_node.get("status") == "REVOKED" or "नञ्-निषेध" in agent_node["sanskrit_sutra"]:
                        chk = self._paninian_gate(gate_q, agent_node, f"agent_{ag.get('agent_id')}")
                        paninian_checks.append(chk)
                        if not chk["verified"]:
                            pruning_reasons.append(f"PANINIAN_VETO (agent {ag.get('agent_id')}): {chk['reason']}")
                            pruned_at_step = 0
                    if seed_node is not None:
                        drift = self._check_cross_domain_roots(seed_node, agent_node, f"agent_{ag.get('agent_id')}")
                        if drift:
                            pruning_reasons.append(drift)
                            pruned_at_step = 0

            ma_reports, metrics = self.simulator.rollout_multi_agent(
                ag_list,
                steps=steps,
                dt=dt,
                obstacles=obstacles,
                bounds=bounds,
                min_separation_margin=min_separation_margin,
                cooperation_weight=cooperation_weight,
                adversarial_aggression=adversarial_aggression,
            )
            step_dicts = [rep.to_dict() for rep in ma_reports]

        # 4. Project every imagined trajectory through MultiAgentWorldEngine (fail-closed)
        world_ok, world_reasons, world_pruned_step, world_proj = self.world_engine.project_trajectory(
            world_id=world_id,
            dimension_type=dimension_type,
            mode=mode,
            query=query,
            text_artifacts=text_artifacts,
            step_entries=step_dicts,
            multi_agent_reports=ma_reports,
            physical_reports=phys_reports,
        )
        if not world_ok:
            for r in world_reasons:
                if r not in pruning_reasons:
                    pruning_reasons.append(r)
            if world_pruned_step is not None and (pruned_at_step is None or world_pruned_step < pruned_at_step):
                pruned_at_step = world_pruned_step

        accepted = len(pruning_reasons) == 0
        return ImaginedTrajectory(
            branch_id=branch_id,
            mode=mode,
            rollout_type=rollout_type if mode == "latent" else mode,
            seed_node_id=seed_node_id,
            target_node_id=target_node_id,
            steps=step_dicts,
            accepted=accepted,
            pruned=not accepted,
            status="VERIFIED" if accepted else "PRUNED",
            pruned_at_step=None if accepted else pruned_at_step,
            pruning_reasons=tuple(pruning_reasons),
            metrics=metrics,
            world_projection=world_proj,
            paninian_checks=paninian_checks,
        )

    def imagine(
        self,
        *,
        mode: str = "latent",
        rollout_type: str = "interpolation",
        query: str = "",
        seed_node_id: Optional[str] = None,
        target_node_id: Optional[str] = None,
        seed_vector: Optional[Sequence[float]] = None,
        target_vector: Optional[Sequence[float]] = None,
        perturbation: Optional[Sequence[float]] = None,
        perturbation_scale: float = 0.25,
        steps: int = 5,
        alpha: float = 0.35,
        tolerance: float = 1e-2,
        world_id: str = "default_world",
        dimension_type: str = "3D_spatial",
        physical_state: Optional[Dict[str, Any]] = None,
        dt: float = 0.1,
        gravity: Optional[Sequence[float]] = None,
        damping: float = 0.0,
        external_force: Optional[Sequence[float]] = None,
        agents: Optional[Sequence[Dict[str, Any]]] = None,
        obstacles: Optional[Sequence[Dict[str, Any]]] = None,
        bounds: Optional[Dict[str, Sequence[float]]] = None,
        energy_tolerance: float = 1e-3,
        conservation_tolerance: float = 1e-3,
        min_collision_margin: float = 0.2,
        min_separation_margin: float = 0.5,
        cooperation_weight: float = 1.0,
        adversarial_aggression: float = 1.0,
        omega_exponent: Optional[float] = None,
        num_branches: int = 1,
        branch_configs: Optional[Sequence[Dict[str, Any]]] = None,
        check_step_neighbors: bool = False,
        strict_all: bool = False,
    ) -> Dict[str, Any]:
        """Runs bounded imagination rollouts across 1+ branches and prunes unsafe paths fail-closed."""
        m = (mode or "").strip().lower()
        if m not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Allowed: {sorted(SUPPORTED_MODES)}.")
        rtype = (rollout_type or "").strip().lower()
        if m == "latent" and rtype not in SUPPORTED_ROLLOUT_TYPES:
            raise ValueError(
                f"Unsupported rollout_type '{rollout_type}'. Allowed: {sorted(SUPPORTED_ROLLOUT_TYPES)}."
            )
        self.simulator._validate_steps(steps)
        if num_branches < 1 or num_branches > 16:
            raise ValueError("num_branches must satisfy 1 <= num_branches <= 16.")

        # Route dense rollout metadata through MatrixComputeBypassRouter (ω-dependent plane)
        dense_meta: Dict[str, Any] = {
            "plane": "dense_continuous",
            "complexity_class": "O(N^2.371)",
            "effective_exponent": omega_exponent,
            "scaling_tier": "subcubic_fast_O(N^omega)",
        }
        veto_calls_before = 0
        if self.compute_router is not None:
            veto_calls_before = self.compute_router.symbolic_bypass_calls
            dense_res = self.compute_router.route(
                "latent_rollout",
                {
                    "state": {
                        "step": 0,
                        "anchor_text": query or m,
                        "alpha": alpha,
                    },
                    "action": query or f"{m}:{rtype}",
                    "horizon": 1,
                },
                matrix_dim=self.simulator.dim,
                omega_exponent=omega_exponent,
            )
            dense_meta = {
                "plane": dense_res.plane,
                "complexity_class": dense_res.complexity_class,
                "omega_dependent": dense_res.omega_dependent,
                "effective_exponent": dense_res.effective_exponent,
                "scaling_tier": dense_res.scaling_tier,
                "backend_id": dense_res.backend_id,
                "estimated_ops": dense_res.estimated_ops,
            }

        # Build branch specifications
        specs: List[Dict[str, Any]]
        if branch_configs:
            specs = [dict(c) for c in branch_configs]
        elif num_branches == 1:
            specs = [{}]
        else:
            specs = []
            for idx in range(num_branches):
                if m == "latent" and rtype == "counterfactual" and perturbation is None:
                    scale = perturbation_scale * (1.0 + 0.5 * idx)
                    specs.append(
                        {
                            "branch_id": f"branch_{idx}",
                            "perturbation": [
                                x * scale for x in _hash_encode(f"{query}:cf:{idx}", self.simulator.dim, salt=f"b{idx}")
                            ],
                        }
                    )
                else:
                    specs.append({"branch_id": f"branch_{idx}"})

        verified: List[Dict[str, Any]] = []
        pruned: List[Dict[str, Any]] = []
        all_paninian_checks: List[Dict[str, Any]] = []

        for idx, spec in enumerate(specs):
            bid = str(spec.get("branch_id", f"branch_{idx}"))
            traj = self._evaluate_branch(
                branch_id=bid,
                mode=spec.get("mode", m),
                rollout_type=spec.get("rollout_type", rtype),
                query=spec.get("query", query),
                seed_node_id=spec.get("seed_node_id", seed_node_id),
                target_node_id=spec.get("target_node_id", target_node_id),
                seed_vector=spec.get("seed_vector", seed_vector),
                target_vector=spec.get("target_vector", target_vector),
                perturbation=spec.get("perturbation", perturbation),
                perturbation_scale=float(spec.get("perturbation_scale", perturbation_scale)),
                steps=int(spec.get("steps", steps)),
                alpha=float(spec.get("alpha", alpha)),
                tolerance=float(spec.get("tolerance", tolerance)),
                world_id=str(spec.get("world_id", world_id)),
                dimension_type=str(spec.get("dimension_type", dimension_type)),
                physical_state=spec.get("physical_state", physical_state),
                dt=float(spec.get("dt", dt)),
                gravity=spec.get("gravity", gravity),
                damping=float(spec.get("damping", damping)),
                external_force=spec.get("external_force", external_force),
                agents=spec.get("agents", agents),
                obstacles=spec.get("obstacles", obstacles),
                bounds=spec.get("bounds", bounds),
                energy_tolerance=float(spec.get("energy_tolerance", energy_tolerance)),
                conservation_tolerance=float(spec.get("conservation_tolerance", conservation_tolerance)),
                min_collision_margin=float(spec.get("min_collision_margin", min_collision_margin)),
                min_separation_margin=float(spec.get("min_separation_margin", min_separation_margin)),
                cooperation_weight=float(spec.get("cooperation_weight", cooperation_weight)),
                adversarial_aggression=float(spec.get("adversarial_aggression", adversarial_aggression)),
                check_step_neighbors=bool(spec.get("check_step_neighbors", check_step_neighbors)),
            )
            all_paninian_checks.extend(traj.paninian_checks)
            if traj.accepted:
                verified.append(traj.to_dict())
            else:
                pruned.append(traj.to_dict())

        veto_calls_after = self.compute_router.symbolic_bypass_calls if self.compute_router is not None else 0
        accepted = (len(verified) > 0) and (not strict_all or len(pruned) == 0)

        return {
            "accepted": accepted,
            "status": "VERIFIED" if accepted else "PRUNED",
            "mode": m,
            "rollout_type": rtype if m == "latent" else m,
            "world_id": world_id,
            "dimension_type": dimension_type,
            "steps": steps,
            "backend": self.simulator.backend_name,
            "compute_routing": {
                "dense_rollout": dense_meta,
                "symbolic_veto_plane": "symbolic_bypass",
                "symbolic_veto_omega_dependent": False,
                "symbolic_veto_calls": max(0, veto_calls_after - veto_calls_before),
            },
            "verified_count": len(verified),
            "pruned_count": len(pruned),
            "trajectories": verified,
            "pruned_trajectories": pruned,
            "paninian_checks": all_paninian_checks,
            "world_projection_count": len(verified) + len(pruned),
        }
