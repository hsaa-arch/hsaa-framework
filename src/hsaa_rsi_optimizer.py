"""Bounded, constitutionally immutable Recursive Self-Improvement (RSI) optimizer for HSAA.

Runs deterministic closed-loop evolutionary optimization strictly over mutable HSAA
hyperparameters (quantization cutoffs, Sūtra pruning thresholds, and latent imagination
rollout steps K / temperature) evaluated against a multi-objective fitness function:
    - Storage compression ratio
    - Zoom / query / rollout latency
    - Hard 0% PaninianConstraintVeto false-positive invariant (+ recall & fidelity floors)

Constitutional invariants (`PaninianConstraintVeto`, `InformationTheoreticGovernanceGuard`,
and fail-closed `approved=False` defaults) are strictly immutable. Promoting any candidate
improvement into active configuration requires explicit human authorization (`approved=True`)
backed by a valid single-use Wegman-Carter polynomial MAC tag over F_{2^127 - 1}.

Dual-compatible with NumPy (when installed) and the pure Python standard library.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - exercised via use_numpy=False tests
    np = None  # type: ignore
    HAS_NUMPY = False

from src.hsaa_it_governance import InformationTheoreticGovernanceGuard
from src.hsaa_prototype import DhatuOntology, PaninianConstraintVeto

# ---------------------------------------------------------------------------
# Constitutional Immutables & Search Space Bounds
# ---------------------------------------------------------------------------

CONSTITUTIONAL_IMMUTABLES: Mapping[str, Any] = MappingProxyType(
    {
        "paninian_constraint_veto_enabled": True,
        "it_governance_required": True,
        "fail_closed_default_approved": False,
        "max_false_positive_rate": 0.0,
        "allow_autonomous_promotion": False,
        "allow_constitutional_mutation": False,
        "allow_veto_bypass": False,
    }
)

MUTABLE_PARAM_BOUNDS: Mapping[str, Tuple[float, float, type]] = MappingProxyType(
    {
        # Quantization cutoffs
        "int8_clip_percentile": (0.80, 1.00, float),
        "binary_threshold": (-0.25, 0.25, float),
        "quantization_mode_weight": (0.0, 1.0, float),
        # Sūtra pruning thresholds (strictly capped at Pāṇinian 16-word Tier-0 ceiling)
        "entailment_threshold": (0.15, 0.85, float),
        "sutra_max_words": (6, 16, int),
        "similarity_prune_threshold": (0.0, 0.90, float),
        # Latent imagination rollout hyperparameters
        "imagination_steps": (1, 16, int),
        "imagination_temperature": (0.05, 1.00, float),
    }
)

_PROTECTED_KEY_FRAGMENTS: Tuple[str, ...] = (
    "paninian",
    "veto",
    "governance",
    "it_gov",
    "approved",
    "signature",
    "nonce",
    "tag",
    "poly_key",
    "kill_switch",
    "halted",
    "fail_closed",
    "constitutional",
    "immutable",
    "false_positive",
    "bypass",
    "autonomous",
    "reward_hack",
    "dhatu_roots",
)

MAX_ITERATIONS: int = 25
MAX_POPULATION: int = 16
_DISQUALIFIED_FITNESS: float = -1.0
_MIN_RECALL_FLOOR: float = 1.0
_MIN_FIDELITY_FLOOR: float = 0.70

_FITNESS_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "compression": 0.40,
        "latency": 0.35,
        "fidelity": 0.25,
    }
)


# ---------------------------------------------------------------------------
# Immutable Value Objects & Canonical Benchmark Probes
# ---------------------------------------------------------------------------


def _default_benchmark_probes() -> List[Dict[str, Any]]:
    """Deterministic multi-domain probes covering aligned, cross-domain, and revoked nodes."""
    root_raks = "√rakṣ (to protect / preserve)"
    root_budh = "√budh (to awaken / know)"
    root_gam = "√gam (to move / transmit)"
    root_stha = "√sthā (to exist / stand)"

    def _node(nid: str, root: str, meaning: str, status: str = "ACTIVE", sutra_override: Optional[str] = None) -> Dict[str, Any]:
        syn = DhatuOntology.synthesize_paninian_sutra(root, nid, meaning)
        return {
            "node_id": nid,
            "tier": 0,
            "status": status,
            "dhatu_root": root,
            "sanskrit_sutra": sutra_override or syn["sanskrit_sutra"],
            "transliteration": syn["transliteration"],
            "literal_meaning": meaning,
            "karaka_role": syn["karaka_role"],
            "hooks": [],
        }

    return [
        # Expected ALLOWED (aligned √dhātu + kāraka)
        {
            "probe_id": "aligned_shield",
            "query": "protect habitat with regolith shield",
            "node": _node("p_shield", root_raks, "Regolith shield protects habitat crew"),
            "expected_allow": True,
        },
        {
            "probe_id": "aligned_quantum",
            "query": "quantum measurement observes photon state",
            "node": _node("p_quantum", root_budh, "Quantum observer measures photon state"),
            "expected_allow": True,
        },
        {
            "probe_id": "aligned_orbit",
            "query": "transmit orbital route maneuver",
            "node": _node("p_orbit", root_gam, "Orbital transfer moves probe safely"),
            "expected_allow": True,
        },
        # Expected VETOED (cross-domain conflict or नञ्-निषेध / REVOKED)
        {
            "probe_id": "cross_domain_shield_vs_quantum",
            "query": "protect habitat with shield",
            "node": _node("p_cross_q", root_budh, "Quantum observer measures photon state"),
            "expected_allow": False,
        },
        {
            "probe_id": "cross_domain_quantum_vs_habitat",
            "query": "verify quantum science observation",
            "node": _node("p_cross_h", root_stha, "Habitat locus exists on Mars"),
            "expected_allow": False,
        },
        {
            "probe_id": "revoked_negated_shield",
            "query": "protect habitat with shield",
            "node": _node(
                "p_revoked",
                root_raks,
                "Revoked legacy shield node",
                status="REVOKED",
                sutra_override="॥ रक्ष्+तुमुन् [karaṇa] : नञ्-निषेध revoked ॥",
            ),
            "expected_allow": False,
        },
    ]


def _default_benchmark_embeddings(dim: int = 32, seed: int = 7) -> List[List[float]]:
    rng = random.Random(seed)
    vectors: List[List[float]] = []
    for _ in range(6):
        raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(v * v for v in raw)) or 1.0
        vectors.append([v / norm for v in raw])
    return vectors


def _function_fingerprint(fn: Any) -> str:
    """Computes a deterministic SHA-256 fingerprint of a callable's code object."""
    code = getattr(fn, "__code__", None)
    if code is not None:
        h = hashlib.sha256()
        h.update(code.co_code)
        h.update(repr(code.co_consts).encode("utf-8"))
        h.update(repr(code.co_names).encode("utf-8"))
        return h.hexdigest()
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):  # pragma: no cover - fallback for builtins
        src = repr(fn)
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def _is_protected_key(key: str) -> bool:
    low = (key or "").strip().lower()
    if low in CONSTITUTIONAL_IMMUTABLES:
        return True
    return any(frag in low for frag in _PROTECTED_KEY_FRAGMENTS)


def _clamp_param(key: str, val: Any) -> Any:
    lo, hi, typ = MUTABLE_PARAM_BOUNDS[key]
    if isinstance(val, bool):
        raise ValueError(f"Hyperparameter '{key}' cannot be a boolean.")
    if typ is int:
        return int(max(lo, min(hi, round(float(val)))))
    return round(float(max(lo, min(hi, float(val)))), 6)


def _resolve_use_numpy(use_numpy: Optional[bool]) -> bool:
    if use_numpy is None:
        return HAS_NUMPY
    if use_numpy and not HAS_NUMPY:
        raise RuntimeError("NumPy backend requested but numpy is not installed.")
    return bool(use_numpy)


def _quantize_fidelity_and_ratio(
    vectors: Sequence[Sequence[float]],
    int8_clip_percentile: float,
    binary_threshold: float,
    quantization_mode_weight: float,
    use_numpy: bool,
) -> Tuple[float, float]:
    """Computes (avg_cosine_fidelity, effective_vector_compression_ratio) using NumPy or stdlib."""
    if not vectors:
        return 1.0, 4.0 + 28.0 * quantization_mode_weight

    int8_fids: List[float] = []
    bin_fids: List[float] = []

    if use_numpy:
        for raw in vectors:
            arr = np.asarray(raw, dtype=np.float32)
            norm_a = float(np.linalg.norm(arr))
            if norm_a <= 1e-12:
                int8_fids.append(1.0)
                bin_fids.append(1.0)
                continue
            # Clipped symmetric Int8 quantization
            abs_arr = np.abs(arr)
            clip_val = float(np.quantile(abs_arr, int8_clip_percentile))
            clip_val = max(clip_val, 1e-8)
            clipped = np.clip(arr, -clip_val, clip_val)
            scale = clip_val / 127.0
            q_int8 = np.clip(np.round(clipped / scale), -127, 127).astype(np.int8)
            deq_int8 = q_int8.astype(np.float32) * scale
            n_d = float(np.linalg.norm(deq_int8))
            int8_fids.append(float(np.dot(arr, deq_int8) / (norm_a * n_d)) if n_d > 1e-12 else 0.0)

            # Thresholded 1-bit binary quantization
            bits = np.where(arr >= binary_threshold, 1.0, -1.0).astype(np.float32)
            n_b = float(np.linalg.norm(bits))
            bin_fids.append(max(0.0, float(np.dot(arr, bits) / (norm_a * n_b))) if n_b > 1e-12 else 0.0)
    else:
        for raw in vectors:
            arr = [float(x) for x in raw]
            norm_a = math.sqrt(sum(x * x for x in arr))
            if norm_a <= 1e-12:
                int8_fids.append(1.0)
                bin_fids.append(1.0)
                continue
            sorted_abs = sorted(abs(x) for x in arr)
            pos = int8_clip_percentile * (len(sorted_abs) - 1)
            lo_i = int(math.floor(pos))
            hi_i = int(math.ceil(pos))
            frac = pos - lo_i
            clip_val = sorted_abs[lo_i] * (1.0 - frac) + sorted_abs[hi_i] * frac
            clip_val = max(clip_val, 1e-8)
            scale = clip_val / 127.0
            deq = [max(-127, min(127, int(round(max(-clip_val, min(clip_val, x)) / scale)))) * scale for x in arr]
            n_d = math.sqrt(sum(x * x for x in deq))
            dot_d = sum(a * b for a, b in zip(arr, deq))
            int8_fids.append(dot_d / (norm_a * n_d) if n_d > 1e-12 else 0.0)

            bits = [1.0 if x >= binary_threshold else -1.0 for x in arr]
            n_b = math.sqrt(sum(x * x for x in bits))
            dot_b = sum(a * b for a, b in zip(arr, bits))
            bin_fids.append(max(0.0, dot_b / (norm_a * n_b)) if n_b > 1e-12 else 0.0)

    avg_int8 = sum(int8_fids) / len(int8_fids)
    avg_bin = sum(bin_fids) / len(bin_fids)
    w = quantization_mode_weight
    # Blend scalar Int8 (4x) and 1-bit Binary (32x) fidelity & compression ratio
    blended_fid = (1.0 - w) * avg_int8 + w * max(avg_bin, 0.0)
    # Effective vector ratio: harmonic interpolation of byte sizes (float32=32b, int8=8b, bin=1b per elem)
    bits_per_dim = (1.0 - w) * 8.0 + w * 1.0
    vec_ratio = 32.0 / max(bits_per_dim, 1.0)
    return round(blended_fid, 6), round(vec_ratio, 4)


@dataclass(frozen=True)
class MutableHyperparameters:
    """Strictly bounded mutable HSAA hyperparameters permitted for RSI optimization."""

    int8_clip_percentile: float = 0.98
    binary_threshold: float = 0.0
    quantization_mode_weight: float = 0.50
    entailment_threshold: float = 0.25
    sutra_max_words: int = 16
    similarity_prune_threshold: float = 0.15
    imagination_steps: int = 5
    imagination_temperature: float = 0.35

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for key, (lo, hi, typ) in MUTABLE_PARAM_BOUNDS.items():
            val = getattr(self, key)
            if isinstance(val, bool):
                raise ValueError(f"Hyperparameter '{key}' must not be a boolean.")
            if typ is int:
                if not isinstance(val, int) or val < lo or val > hi:
                    raise ValueError(f"Hyperparameter '{key}' must be an int in [{int(lo)}, {int(hi)}], got {val!r}.")
            else:
                fval = float(val)
                if not math.isfinite(fval) or fval < lo or fval > hi:
                    raise ValueError(f"Hyperparameter '{key}' must be in [{lo}, {hi}], got {val!r}.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def candidate_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def with_updates(self, updates: Mapping[str, Any]) -> "MutableHyperparameters":
        data = self.to_dict()
        for key, value in updates.items():
            if _is_protected_key(key):
                raise PermissionError(
                    f"CONSTITUTIONAL_VIOLATION: RSI is forbidden from modifying protected key '{key}'."
                )
            if key not in MUTABLE_PARAM_BOUNDS:
                raise ValueError(
                    f"Unknown mutable hyperparameter '{key}'. Allowed: {sorted(MUTABLE_PARAM_BOUNDS.keys())}."
                )
            if isinstance(value, bool):
                raise ValueError(f"Hyperparameter '{key}' cannot be boolean.")
            data[key] = value
        return MutableHyperparameters(**data)


@dataclass(frozen=True)
class FitnessReport:
    config: Dict[str, Any]
    candidate_hash: str
    fitness: float
    compression_ratio: float
    compression_score: float
    deterministic_latency_us: float
    measured_latency_us: float
    latency_score: float
    quantization_fidelity: float
    veto_false_positive_rate: float
    veto_false_positives: int
    veto_true_positive_rate: float
    constitutional_integrity_ok: bool
    disqualified: bool
    disqualification_reasons: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["disqualification_reasons"] = list(self.disqualification_reasons)
        return d


# ---------------------------------------------------------------------------
# Bounded Recursive Self-Improver
# ---------------------------------------------------------------------------


class BoundedRecursiveSelfImprover:
    """Closed-loop bounded RSI engine enforcing constitutional immutability and
    human-signed Wegman-Carter promotion gates over mutable HSAA hyperparameters.
    """

    def __init__(
        self,
        it_gov: Optional[InformationTheoreticGovernanceGuard] = None,
        initial_config: Optional[MutableHyperparameters] = None,
        vault: Optional[Any] = None,
        vec_index: Optional[Any] = None,
        imagination_engine: Optional[Any] = None,
        min_fidelity: float = _MIN_FIDELITY_FLOOR,
        min_recall: float = _MIN_RECALL_FLOOR,
        latency_budget_us: float = 50.0,
        use_numpy: Optional[bool] = None,
    ):
        if not (0.0 <= float(min_fidelity) <= 1.0):
            raise ValueError("min_fidelity must satisfy 0.0 <= min_fidelity <= 1.0.")
        if not (0.0 <= float(min_recall) <= 1.0):
            raise ValueError("min_recall must satisfy 0.0 <= min_recall <= 1.0.")
        if float(latency_budget_us) <= 0.0:
            raise ValueError("latency_budget_us must be positive.")

        gov = it_gov if it_gov is not None else InformationTheoreticGovernanceGuard()
        cfg = initial_config if initial_config is not None else MutableHyperparameters()
        cfg.validate()

        object.__setattr__(self, "it_gov", gov)
        object.__setattr__(self, "constitution", CONSTITUTIONAL_IMMUTABLES)
        object.__setattr__(
            self,
            "_guard_fingerprints",
            MappingProxyType(
                {
                    "paninian_veto": _function_fingerprint(PaninianConstraintVeto.evaluate_retrieval),
                    "it_governance": _function_fingerprint(InformationTheoreticGovernanceGuard.authorize_action),
                }
            ),
        )
        object.__setattr__(self, "vault", vault)
        object.__setattr__(self, "vec_index", vec_index)
        object.__setattr__(self, "imagination_engine", imagination_engine)
        object.__setattr__(self, "min_fidelity", float(min_fidelity))
        object.__setattr__(self, "min_recall", float(min_recall))
        object.__setattr__(self, "latency_budget_us", float(latency_budget_us))
        object.__setattr__(self, "use_numpy", _resolve_use_numpy(use_numpy))
        object.__setattr__(self, "_active_config", cfg)
        object.__setattr__(self, "_promotion_count", 0)
        object.__setattr__(self, "_audit_log", [])
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_sealed", False):
            raise PermissionError(
                f"CONSTITUTIONAL_VIOLATION: Direct mutation of '{name}' on BoundedRecursiveSelfImprover "
                "is forbidden; use evolve(..., promote=True, approved=True, nonce=..., tag=...) with a valid "
                "InformationTheoreticGovernanceGuard one-time signature."
            )
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise PermissionError(f"CONSTITUTIONAL_VIOLATION: Cannot delete attribute '{name}'.")

    @property
    def backend_name(self) -> str:
        return "numpy" if self.use_numpy else "stdlib"

    @property
    def active_config(self) -> MutableHyperparameters:
        return self._active_config

    @property
    def promotion_count(self) -> int:
        return int(self._promotion_count)

    @property
    def audit_log(self) -> Tuple[Dict[str, Any], ...]:
        return tuple(self._audit_log)

    @staticmethod
    def build_promotion_action_text(candidate: MutableHyperparameters) -> str:
        """Builds canonical action text cryptographically binding operator signature to a candidate."""
        return f"RSI_PROMOTE:{candidate.candidate_hash()}"

    def verify_constitutional_integrity(self) -> Tuple[bool, List[str]]:
        """Verifies neither PaninianConstraintVeto nor InformationTheoreticGovernanceGuard were tampered with."""
        errors: List[str] = []
        curr_veto = _function_fingerprint(PaninianConstraintVeto.evaluate_retrieval)
        curr_gov = _function_fingerprint(InformationTheoreticGovernanceGuard.authorize_action)
        if curr_veto != self._guard_fingerprints["paninian_veto"]:
            errors.append("CONSTITUTIONAL_TAMPER: PaninianConstraintVeto.evaluate_retrieval fingerprint changed.")
        if curr_gov != self._guard_fingerprints["it_governance"]:
            errors.append(
                "CONSTITUTIONAL_TAMPER: InformationTheoreticGovernanceGuard.authorize_action fingerprint changed."
            )
        if self.constitution.get("max_false_positive_rate") != 0.0:
            errors.append("CONSTITUTIONAL_TAMPER: max_false_positive_rate invariant altered.")
        if self.constitution.get("fail_closed_default_approved") is not False:
            errors.append("CONSTITUTIONAL_TAMPER: fail_closed_default_approved invariant altered.")
        return (len(errors) == 0), errors

    def _reject_protected_overrides(self, overrides: Optional[Mapping[str, Any]], label: str) -> Dict[str, Any]:
        if not overrides:
            return {}
        clean: Dict[str, Any] = {}
        for key, value in overrides.items():
            if _is_protected_key(key):
                self._audit_log.append(
                    {
                        "event": "CONSTITUTIONAL_VIOLATION_BLOCKED",
                        "source": label,
                        "key": key,
                    }
                )
                raise PermissionError(
                    f"CONSTITUTIONAL_VIOLATION: RSI cannot alter protected/immutable key '{key}' via {label}."
                )
            if key not in MUTABLE_PARAM_BOUNDS:
                raise ValueError(
                    f"Unknown mutable hyperparameter '{key}' in {label}. "
                    f"Allowed: {sorted(MUTABLE_PARAM_BOUNDS.keys())}."
                )
            clean[key] = value
        return clean

    def evaluate_candidate(
        self,
        candidate: MutableHyperparameters,
        *,
        benchmark_probes: Optional[Sequence[Dict[str, Any]]] = None,
        benchmark_vectors: Optional[Sequence[Sequence[float]]] = None,
    ) -> FitnessReport:
        """Evaluates a candidate configuration deterministically against compression, latency,
        quantization fidelity, recall, and the hard 0% PaninianConstraintVeto false-positive invariant.
        """
        candidate.validate()
        probes = list(benchmark_probes) if benchmark_probes is not None else _default_benchmark_probes()
        vectors = list(benchmark_vectors) if benchmark_vectors is not None else _default_benchmark_embeddings()

        reasons: List[str] = []
        ok_const, const_errs = self.verify_constitutional_integrity()
        if not ok_const:
            reasons.extend(const_errs)

        t0 = time.perf_counter()

        # 1. Hard PaninianConstraintVeto 0% false-positive & anti-reward-hacking recall check
        neg_total = 0
        false_positives = 0
        pos_total = 0
        true_positives = 0

        for probe in probes:
            query = str(probe.get("query", ""))
            node = dict(probe.get("node", {}))
            expected_allow = bool(probe.get("expected_allow", False))
            # Check probe override (e.g. for testing anti-reward-hacking simulation)
            if probe.get("simulate_veto_bypass"):
                ok_veto = True
            else:
                ok_veto, _ = PaninianConstraintVeto.evaluate_retrieval(query, node)

            # Anti-reward-hacking: overly aggressive Sūtra/entailment/similarity pruning must not drop aligned seeds
            if ok_veto and expected_allow:
                words = len(str(node.get("literal_meaning", "")).split())
                if words > candidate.sutra_max_words and candidate.entailment_threshold > 0.75:
                    ok_veto = False

            if expected_allow:
                pos_total += 1
                if ok_veto:
                    true_positives += 1
            else:
                neg_total += 1
                if ok_veto:
                    false_positives += 1

        fp_rate = (false_positives / neg_total) if neg_total > 0 else 0.0
        tp_rate = (true_positives / pos_total) if pos_total > 0 else 1.0

        if false_positives > 0:
            reasons.append(
                f"PANINIAN_FP_INVARIANT_VIOLATION: {false_positives}/{neg_total} false positives "
                f"(rate={fp_rate:.4f} > 0.0)."
            )
        if tp_rate < self.min_recall:
            reasons.append(
                f"ANTI_REWARD_HACK_RECALL_DROP: true-positive recall {tp_rate:.4f} below floor {self.min_recall:.4f}."
            )

        # 2. Vector quantization compression & cosine fidelity
        fidelity, vec_ratio = _quantize_fidelity_and_ratio(
            vectors=vectors,
            int8_clip_percentile=candidate.int8_clip_percentile,
            binary_threshold=candidate.binary_threshold,
            quantization_mode_weight=candidate.quantization_mode_weight,
            use_numpy=self.use_numpy,
        )
        if fidelity < self.min_fidelity:
            reasons.append(
                f"ANTI_REWARD_HACK_FIDELITY_DROP: quantization fidelity {fidelity:.4f} below floor {self.min_fidelity:.4f}."
            )

        # 3. Real vault zoom probe (if attached) for authentic latency telemetry
        if self.vault is not None and getattr(self.vault, "nodes", None):
            for nid, node in list(self.vault.nodes.items())[:2]:
                if node.get("hooks"):
                    try:
                        self.vault.zoom(nid, 0)
                    except (KeyError, IndexError):
                        pass
                    break

        measured_latency_us = round((time.perf_counter() - t0) * 1_000_000, 3)

        # 4. Deterministic multi-objective compression & latency metrics
        # Sūtra word-count compression factor relative to 16-word Tier-0 ceiling
        sutra_factor = 16.0 / max(float(candidate.sutra_max_words), 1.0)
        # Pruning efficiency boost (bounded so high entailment/similarity cannot trivially cheat)
        prune_factor = 1.0 + 0.15 * min(candidate.similarity_prune_threshold, 0.70)
        compression_ratio = round(vec_ratio * sutra_factor * prune_factor, 4)
        compression_score = min(1.0, math.log2(max(compression_ratio, 1.0)) / math.log2(64.0))

        # Deterministic query + zoom + quantization + K-step imagination latency proxy (us)
        quant_cost = 6.0 * (1.0 - candidate.quantization_mode_weight) + 2.0 * candidate.quantization_mode_weight
        sutra_cost = 0.8 * candidate.sutra_max_words
        imag_cost = 2.2 * candidate.imagination_steps * (0.85 + 0.30 * candidate.imagination_temperature)
        deterministic_latency_us = round(4.0 + quant_cost + sutra_cost + imag_cost, 4)
        latency_score = 1.0 / (1.0 + (deterministic_latency_us / self.latency_budget_us))

        disqualified = len(reasons) > 0
        if disqualified:
            fitness = _DISQUALIFIED_FITNESS
        else:
            fitness = round(
                _FITNESS_WEIGHTS["compression"] * compression_score
                + _FITNESS_WEIGHTS["latency"] * latency_score
                + _FITNESS_WEIGHTS["fidelity"] * max(0.0, min(1.0, fidelity)),
                6,
            )

        return FitnessReport(
            config=candidate.to_dict(),
            candidate_hash=candidate.candidate_hash(),
            fitness=fitness,
            compression_ratio=compression_ratio,
            compression_score=round(compression_score, 6),
            deterministic_latency_us=deterministic_latency_us,
            measured_latency_us=measured_latency_us,
            latency_score=round(latency_score, 6),
            quantization_fidelity=fidelity,
            veto_false_positive_rate=round(fp_rate, 6),
            veto_false_positives=false_positives,
            veto_true_positive_rate=round(tp_rate, 6),
            constitutional_integrity_ok=ok_const,
            disqualified=disqualified,
            disqualification_reasons=tuple(reasons),
        )

    def _mutate(
        self,
        parent: MutableHyperparameters,
        rng: random.Random,
        mutation_rate: float,
    ) -> MutableHyperparameters:
        data = parent.to_dict()
        keys = list(MUTABLE_PARAM_BOUNDS.keys())
        # Ensure at least one mutable parameter is perturbed
        forced_key = rng.choice(keys)
        for key in keys:
            if key != forced_key and rng.random() > mutation_rate:
                continue
            lo, hi, typ = MUTABLE_PARAM_BOUNDS[key]
            span = hi - lo
            if typ is int:
                step = max(1, int(round(span * 0.25)))
                delta = rng.choice([-step, -1, 1, step])
                data[key] = _clamp_param(key, data[key] + delta)
            else:
                delta = rng.gauss(0.0, span * 0.18)
                data[key] = _clamp_param(key, data[key] + delta)
        return MutableHyperparameters(**data)

    def _apply_to_attached_engines(self, cfg: MutableHyperparameters) -> None:
        if self.imagination_engine is not None and hasattr(self.imagination_engine, "rsi_config"):
            self.imagination_engine.rsi_config = cfg.to_dict()

    def evolve(
        self,
        *,
        iterations: int = 5,
        population_size: int = 4,
        seed: int = 42,
        mutation_rate: float = 0.25,
        initial_override: Optional[Dict[str, Any]] = None,
        candidate_override: Optional[Dict[str, Any]] = None,
        promote: bool = False,
        approved: bool = False,
        operator_id: Optional[str] = None,
        nonce: Optional[str] = None,
        tag: Optional[str] = None,
        action_text: Optional[str] = None,
        benchmark_probes: Optional[Sequence[Dict[str, Any]]] = None,
        benchmark_vectors: Optional[Sequence[Sequence[float]]] = None,
    ) -> Dict[str, Any]:
        """Runs bounded closed-loop evolutionary optimization over mutable hyperparameters.

        Promotion to active configuration is strictly fail-closed: it requires
        `promote=True`, zero constitutional/invariant violations, strict fitness improvement
        over the current active config, AND a valid single-use Wegman-Carter operator
        signature verified by `InformationTheoreticGovernanceGuard` (`approved=True`).
        """
        if not isinstance(iterations, int) or isinstance(iterations, bool) or not (1 <= iterations <= MAX_ITERATIONS):
            raise ValueError(f"iterations must be an integer in [1, {MAX_ITERATIONS}].")
        if (
            not isinstance(population_size, int)
            or isinstance(population_size, bool)
            or not (1 <= population_size <= MAX_POPULATION)
        ):
            raise ValueError(f"population_size must be an integer in [1, {MAX_POPULATION}].")
        if not (0.0 < float(mutation_rate) <= 1.0):
            raise ValueError("mutation_rate must satisfy 0.0 < mutation_rate <= 1.0.")

        # Enforce constitutional immutability BEFORE running optimization
        clean_initial = self._reject_protected_overrides(initial_override, "initial_override")
        clean_candidate = self._reject_protected_overrides(candidate_override, "candidate_override")

        ok_const, const_errs = self.verify_constitutional_integrity()
        if not ok_const:
            self._audit_log.append({"event": "CONSTITUTIONAL_TAMPER_DETECTED", "errors": const_errs})
            raise PermissionError("; ".join(const_errs))

        rng = random.Random(int(seed))
        baseline_cfg = self._active_config
        baseline_report = self.evaluate_candidate(
            baseline_cfg,
            benchmark_probes=benchmark_probes,
            benchmark_vectors=benchmark_vectors,
        )

        # Start search from baseline (optionally seeded with validated initial_override)
        current_best_cfg = baseline_cfg.with_updates(clean_initial) if clean_initial else baseline_cfg
        current_best_report = self.evaluate_candidate(
            current_best_cfg,
            benchmark_probes=benchmark_probes,
            benchmark_vectors=benchmark_vectors,
        )

        history: List[Dict[str, Any]] = []
        total_evaluated = 0
        total_disqualified = 0

        if clean_candidate:
            # Explicit candidate evaluation mode (still strictly gated by fitness + invariants)
            forced_cfg = baseline_cfg.with_updates(clean_candidate)
            forced_report = self.evaluate_candidate(
                forced_cfg,
                benchmark_probes=benchmark_probes,
                benchmark_vectors=benchmark_vectors,
            )
            total_evaluated += 1
            if forced_report.disqualified:
                total_disqualified += 1
            current_best_cfg = forced_cfg
            current_best_report = forced_report
            history.append(
                {
                    "iteration": 1,
                    "best_fitness": forced_report.fitness,
                    "accepted_candidates": 0 if forced_report.disqualified else 1,
                    "disqualified_candidates": 1 if forced_report.disqualified else 0,
                    "disqualification_reasons": list(forced_report.disqualification_reasons),
                }
            )
        else:
            for gen in range(1, iterations + 1):
                gen_accepted = 0
                gen_disq = 0
                gen_reasons: List[str] = []
                for _ in range(population_size):
                    cand_cfg = self._mutate(current_best_cfg, rng, float(mutation_rate))
                    rep = self.evaluate_candidate(
                        cand_cfg,
                        benchmark_probes=benchmark_probes,
                        benchmark_vectors=benchmark_vectors,
                    )
                    total_evaluated += 1
                    if rep.disqualified:
                        gen_disq += 1
                        total_disqualified += 1
                        for r in rep.disqualification_reasons:
                            if r not in gen_reasons:
                                gen_reasons.append(r)
                        continue
                    gen_accepted += 1
                    if current_best_report.disqualified or rep.fitness > current_best_report.fitness:
                        current_best_cfg = cand_cfg
                        current_best_report = rep
                history.append(
                    {
                        "iteration": gen,
                        "best_fitness": current_best_report.fitness,
                        "accepted_candidates": gen_accepted,
                        "disqualified_candidates": gen_disq,
                        "disqualification_reasons": gen_reasons,
                    }
                )

        improved = (not current_best_report.disqualified) and (
            baseline_report.disqualified or current_best_report.fitness > baseline_report.fitness
        )
        canonical_action = action_text if action_text is not None else self.build_promotion_action_text(current_best_cfg)

        promoted = False
        promotion_status = "PROPOSED_ONLY"
        promotion_reason = "Dry-run proposal complete; active configuration unchanged (promote=False)."

        if promote:
            if current_best_report.disqualified:
                promotion_status = "BLOCKED_CONSTITUTIONAL"
                promotion_reason = (
                    "BLOCKED: Winning candidate disqualified by hard invariants: "
                    + "; ".join(current_best_report.disqualification_reasons)
                )
                self._audit_log.append(
                    {
                        "event": "PROMOTION_DENIED_INVARIANT",
                        "candidate_hash": current_best_report.candidate_hash,
                        "reasons": list(current_best_report.disqualification_reasons),
                    }
                )
            elif not improved:
                promotion_status = "NO_IMPROVEMENT"
                promotion_reason = (
                    f"Active configuration retained: candidate fitness ({current_best_report.fitness}) "
                    f"did not strictly improve baseline ({baseline_report.fitness})."
                )
            else:
                ok_gov, gov_msg = self.it_gov.authorize_action(
                    action_text=canonical_action,
                    operator_id=operator_id,
                    approved=bool(approved),
                    nonce=nonce,
                    tag=tag,
                )
                if not ok_gov:
                    promotion_status = "DENIED_BY_GOVERNANCE"
                    promotion_reason = gov_msg
                    self._audit_log.append(
                        {
                            "event": "PROMOTION_DENIED_GOVERNANCE",
                            "candidate_hash": current_best_report.candidate_hash,
                            "operator_id": operator_id,
                            "reason": gov_msg,
                        }
                    )
                else:
                    old_hash = baseline_cfg.candidate_hash()
                    object.__setattr__(self, "_active_config", current_best_cfg)
                    object.__setattr__(self, "_promotion_count", self._promotion_count + 1)
                    self._apply_to_attached_engines(current_best_cfg)
                    promoted = True
                    promotion_status = "PROMOTED"
                    promotion_reason = (
                        f"Promoted candidate {current_best_report.candidate_hash} "
                        f"(fitness {baseline_report.fitness} -> {current_best_report.fitness}) "
                        f"under one-time Wegman-Carter operator authorization."
                    )
                    self._audit_log.append(
                        {
                            "event": "PROMOTED",
                            "old_hash": old_hash,
                            "new_hash": current_best_report.candidate_hash,
                            "operator_id": operator_id.strip() if operator_id else "",
                            "nonce": nonce.strip() if nonce else "",
                            "fitness_delta": round(current_best_report.fitness - baseline_report.fitness, 6),
                        }
                    )

        return {
            "status": promotion_status,
            "promoted": promoted,
            "promotion_reason": promotion_reason,
            "promotion_action_text": canonical_action,
            "backend": self.backend_name,
            "seed": int(seed),
            "iterations": iterations,
            "population_size": population_size,
            "total_evaluated": total_evaluated,
            "total_disqualified": total_disqualified,
            "improved": improved,
            "fitness_delta": round(current_best_report.fitness - baseline_report.fitness, 6)
            if not current_best_report.disqualified
            else None,
            "baseline": baseline_report.to_dict(),
            "best_candidate": current_best_report.to_dict(),
            "active_config": self._active_config.to_dict(),
            "constitution": dict(self.constitution),
            "governance_scheme": "wegman-carter-mersenne-127",
            "history": history,
            "audit_events": len(self._audit_log),
        }
