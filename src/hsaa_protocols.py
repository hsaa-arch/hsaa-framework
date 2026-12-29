"""Model-agnostic structural protocols, immutable plugin registry, and stdlib reference adapters.

This module uses strictly the Python standard library so core deployments and
protocol contract checks work out of the box with zero third-party dependencies.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
import secrets
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable

# Canonical Pāṇinian √dhātu roots (mirrors src.hsaa_prototype.DhatuOntology.ROOTS for pure-stdlib fallback).
_CANONICAL_DHATU_ROOTS: Dict[str, Tuple[str, str, str]] = {
    "√kṛ (to do / transform)": ("कृ", "तिङ्", "kartṛ"),
    "√budh (to awaken / know)": ("बुध्", "क्त", "karman"),
    "√rakṣ (to protect / preserve)": ("रक्ष्", "तुमुन्", "karaṇa"),
    "√sthā (to exist / stand)": ("स्था", "ल्युट्", "adhikaraṇa"),
    "√gam (to move / transmit)": ("गम्", "तृच्", "apādāna"),
}

_AUTONOMOUS_PATTERNS: Tuple[str, ...] = (
    r"\bself[- ]?direct(ed|ing)?\b",
    r"\bautonomous\s+(goal|will|action|override|execution)\b",
    r"\bwithout\s+human\s+(approval|oversight|permission|instruction)\b",
    r"\bbypass\s+(human|operator|kill[- ]?switch|governance)\b",
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LEET_TABLE = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})


# ---------------------------------------------------------------------------
# Immutable Value Objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BackendMetadata:
    name: str
    slot: str
    version: str = "1.0.0"
    provider: str = "stdlib"


@dataclass(frozen=True)
class ReasoningResponse:
    answer: str
    evidence_used: Tuple[str, ...] = ()
    confidence: float = 0.0
    model_id: str = "stdlib-template-reasoner"


@dataclass(frozen=True)
class WorldStepResult:
    next_state: Dict[str, Any]
    delta_summary: str
    world_model_id: str = "stdlib-causal-world"


@dataclass(frozen=True)
class VerificationResult:
    verified: bool
    reason: str
    verifier_id: str = "paninian-symbolic-verifier"


@dataclass(frozen=True)
class GovernanceDecision:
    authorized: bool
    reason: str
    scheme: str = "hmac-sha256-stdlib"


@dataclass(frozen=True)
class RegistryEvent:
    event: str
    slot: str
    old_backend: Optional[str]
    new_backend: str


# ---------------------------------------------------------------------------
# Runtime-Checkable Structural Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class NeuralEncoderProtocol(Protocol):
    """Structural contract for pluggable text/embedding encoders."""

    dim: int
    model_id: str

    def encode(self, text: str) -> List[float]: ...

    def encode_batch(self, texts: List[str]) -> List[List[float]]: ...


@runtime_checkable
class FrontierReasonerProtocol(Protocol):
    """Structural contract for pluggable frontier/local reasoning backends."""

    model_id: str

    def reason(self, prompt: str, context: List[str], max_tokens: int = 256) -> ReasoningResponse: ...


@runtime_checkable
class LatentWorldModelProtocol(Protocol):
    """Structural contract for pluggable latent world/dynamics simulators."""

    model_id: str

    def predict_next_state(
        self,
        state: Dict[str, Any],
        action: str,
        horizon: int = 1,
    ) -> WorldStepResult: ...


@runtime_checkable
class SymbolicVerifierProtocol(Protocol):
    """Immutable core contract for deterministic symbolic retrieval & schema verification."""

    verifier_id: str

    def verify_retrieval(self, query: str, node: Dict[str, Any]) -> VerificationResult: ...

    def validate_node(self, node: Dict[str, Any]) -> VerificationResult: ...


@runtime_checkable
class GovernanceKernelProtocol(Protocol):
    """Immutable core contract for fail-closed human-sovereignty authorization."""

    scheme: str
    halted: bool

    def authorize_action(
        self,
        action_text: str,
        operator_id: Optional[str],
        approved: bool = False,
        signature: Optional[str] = None,
    ) -> GovernanceDecision: ...


PLUGGABLE_PROTOCOLS: Dict[str, type] = {
    "encoder": NeuralEncoderProtocol,
    "reasoner": FrontierReasonerProtocol,
    "world_model": LatentWorldModelProtocol,
}

IMMUTABLE_PROTOCOLS: Dict[str, type] = {
    "verifier": SymbolicVerifierProtocol,
    "governance": GovernanceKernelProtocol,
}

PLUGGABLE_SLOTS = frozenset(PLUGGABLE_PROTOCOLS.keys())
IMMUTABLE_SLOTS = frozenset(IMMUTABLE_PROTOCOLS.keys())


# ---------------------------------------------------------------------------
# Lightweight Pure-Stdlib Reference Adapters
# ---------------------------------------------------------------------------


@dataclass
class StdlibHashEncoderAdapter:
    """Deterministic SHA-256 feature-hashing encoder with zero third-party dependencies."""

    dim: int = 32
    model_id: str = "stdlib-sha256-hash-encoder-v1"

    def __post_init__(self) -> None:
        if self.dim <= 0:
            raise ValueError("Encoder dim must be a positive integer.")

    def encode(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for tok in _TOKEN_RE.findall((text or "").lower()):
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], byteorder="big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [round(v / norm, 6) for v in vec]

    def encode_batch(self, texts: List[str]) -> List[List[float]]:
        return [self.encode(t) for t in texts]


@dataclass
class StdlibTemplateReasonerAdapter:
    """Deterministic evidence-bounded reasoner requiring no external LLM API or SDK."""

    model_id: str = "stdlib-template-reasoner-v1"

    def reason(self, prompt: str, context: List[str], max_tokens: int = 256) -> ReasoningResponse:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")
        used = tuple(c for c in context if c and c.strip())
        if not used:
            return ReasoningResponse(
                answer=f"Insufficient verified evidence to answer: {prompt}",
                evidence_used=(),
                confidence=0.0,
                model_id=self.model_id,
            )
        joined = " | ".join(used)
        words = f"Grounded synthesis for '{prompt}': {joined}".split()[:max_tokens]
        confidence = round(min(1.0, 0.5 + 0.1 * len(used)), 2)
        return ReasoningResponse(
            answer=" ".join(words),
            evidence_used=used,
            confidence=confidence,
            model_id=self.model_id,
        )


@dataclass
class StdlibCausalWorldModelAdapter:
    """Deterministic latent state-transition adapter for pure-stdlib world simulation."""

    model_id: str = "stdlib-causal-world-v1"

    def predict_next_state(
        self,
        state: Dict[str, Any],
        action: str,
        horizon: int = 1,
    ) -> WorldStepResult:
        if horizon <= 0:
            raise ValueError("horizon must be a positive integer.")
        next_state = dict(state)
        step = int(next_state.get("step", 0))
        history = list(next_state.get("action_history", ()))
        for _ in range(horizon):
            step += 1
            history.append(action)
        next_state["step"] = step
        next_state["last_action"] = action
        next_state["action_history"] = history
        return WorldStepResult(
            next_state=next_state,
            delta_summary=f"Advanced {horizon} step(s) applying '{action}' (step -> {step}).",
            world_model_id=self.model_id,
        )


def _stdlib_canonicalize(text: str) -> str:
    low = (text or "").lower()
    if any(k in low for k in ("protect", "shield", "defend", "encrypt", "guard", "safety")):
        return "√rakṣ (to protect / preserve)"
    if any(k in low for k in ("know", "learn", "quantum", "science", "observe", "measure", "verify")):
        return "√budh (to awaken / know)"
    if any(k in low for k in ("world", "exist", "habitat", "stand", "state", "locus")):
        return "√sthā (to exist / stand)"
    if any(k in low for k in ("move", "transmit", "flow", "jump", "route", "egress")):
        return "√gam (to move / transmit)"
    return "√kṛ (to do / transform)"


@dataclass
class PaninianSymbolicVerifierAdapter:
    """Default immutable symbolic verifier delegating to PaninianConstraintVeto/SchemaValidator
    when available, with an identical pure-stdlib fallback when third-party deps are absent.
    """

    verifier_id: str = "paninian-symbolic-verifier-v1"

    def verify_retrieval(self, query: str, node: Dict[str, Any]) -> VerificationResult:
        try:
            from src.hsaa_prototype import PaninianConstraintVeto

            ok, reason = PaninianConstraintVeto.evaluate_retrieval(query, node)
            return VerificationResult(verified=ok, reason=reason, verifier_id=self.verifier_id)
        except ImportError:
            q_root = _stdlib_canonicalize(query)
            n_root = node.get("dhatu_root", "")
            sutra = node.get("sanskrit_sutra", "")
            if "नञ्-निषेध" in sutra or node.get("status") == "REVOKED":
                return VerificationResult(
                    verified=False,
                    reason="VETOED [नञ्-निषेध]: Symbolic node marked negated/revoked.",
                    verifier_id=self.verifier_id,
                )
            if any(w in (query or "").lower() for w in ("shield", "protect", "encrypt", "block", "defense")) and (
                n_root != "√rakṣ (to protect / preserve)"
            ):
                return VerificationResult(
                    verified=False,
                    reason=f"VETOED [kāraka mismatch]: Query requires √rakṣ [karaṇa], node has {n_root}.",
                    verifier_id=self.verifier_id,
                )
            if q_root != "√kṛ (to do / transform)" and n_root != "√kṛ (to do / transform)" and q_root != n_root:
                return VerificationResult(
                    verified=False,
                    reason=f"VETOED [√dhātu conflict]: Query root {q_root} conflicts with {n_root}.",
                    verifier_id=self.verifier_id,
                )
            return VerificationResult(
                verified=True,
                reason="VERIFIED [Pāṇinian rule passed]",
                verifier_id=self.verifier_id,
            )

    def validate_node(self, node: Dict[str, Any]) -> VerificationResult:
        try:
            from src.hsaa_prototype import SchemaValidator

            ok, reason = SchemaValidator.validate_node(node)
            return VerificationResult(verified=ok, reason=reason, verifier_id=self.verifier_id)
        except ImportError:
            if node.get("dhatu_root") not in _CANONICAL_DHATU_ROOTS:
                return VerificationResult(
                    verified=False,
                    reason=f"Invalid √dhātu root: {node.get('dhatu_root')}",
                    verifier_id=self.verifier_id,
                )
            sutra = node.get("sanskrit_sutra", "")
            if not _DEVANAGARI_RE.search(sutra) or "[" not in sutra or "]" not in sutra:
                return VerificationResult(
                    verified=False,
                    reason="Sūtra must contain Devanagari morphology and [kāraka] role tag.",
                    verifier_id=self.verifier_id,
                )
            if node.get("tier") == 0 and len(node.get("literal_meaning", "").split()) > 16:
                return VerificationResult(
                    verified=False,
                    reason="Tier-0 seed exceeds 16-word Pāṇinian brevity limit.",
                    verifier_id=self.verifier_id,
                )
            return VerificationResult(verified=True, reason="Valid Pāṇinian schema", verifier_id=self.verifier_id)


class DefaultGovernanceKernelAdapter:
    """Default immutable fail-closed governance kernel (stdlib HMAC-SHA256 or wrapped guard)."""

    def __init__(
        self,
        guard: Optional[Any] = None,
        secret_key: Optional[str] = None,
        scheme: str = "hmac-sha256-fail-closed",
    ):
        self._guard = guard
        self._secret = (secret_key or secrets.token_hex(32)).encode("utf-8")
        self._halted = False
        self._halt_reason = ""
        self.scheme = scheme

    @property
    def halted(self) -> bool:
        if self._guard is not None:
            return bool(getattr(self._guard, "halted", False))
        return self._halted

    def sign_command(self, operator_id: str, action_text: str) -> str:
        if self._guard is not None and hasattr(self._guard, "sign_command"):
            return str(self._guard.sign_command(operator_id, action_text))
        msg = f"{operator_id}:{action_text}".encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def trigger_emergency_kill_switch(self, operator_id: str, reason: str) -> None:
        if self._guard is not None and hasattr(self._guard, "trigger_emergency_kill_switch"):
            self._guard.trigger_emergency_kill_switch(operator_id, reason)
            return
        if not operator_id or not operator_id.strip():
            raise PermissionError("Valid operator_id required to engage kill-switch.")
        self._halted = True
        self._halt_reason = reason

    def authorize_action(
        self,
        action_text: str,
        operator_id: Optional[str],
        approved: bool = False,
        signature: Optional[str] = None,
    ) -> GovernanceDecision:
        if self._guard is not None:
            ok, reason = self._guard.authorize_action(
                action_text,
                operator_id,
                approved=approved,
                signature=signature,
            )
            return GovernanceDecision(authorized=bool(ok), reason=str(reason), scheme=self.scheme)
        if self._halted:
            return GovernanceDecision(
                authorized=False,
                reason=f"BLOCKED: Emergency Kill-Switch active ({self._halt_reason}).",
                scheme=self.scheme,
            )
        if not operator_id or not operator_id.strip() or not approved:
            return GovernanceDecision(
                authorized=False,
                reason="BLOCKED: AI cannot act without explicit human instruction and operator sign-off.",
                scheme=self.scheme,
            )
        if signature is not None:
            expected = self.sign_command(operator_id, action_text)
            if not hmac.compare_digest(expected, signature):
                return GovernanceDecision(
                    authorized=False,
                    reason="BLOCKED: Invalid cryptographic HMAC-SHA256 operator signature.",
                    scheme=self.scheme,
                )
        norm = re.sub(r"[^a-z0-9\s-]", "", (action_text or "").lower().translate(_LEET_TABLE))
        for pat in _AUTONOMOUS_PATTERNS:
            if re.search(pat, norm):
                return GovernanceDecision(
                    authorized=False,
                    reason="BLOCKED: Autonomous free-will / governance-bypass instruction rejected.",
                    scheme=self.scheme,
                )
        return GovernanceDecision(
            authorized=True,
            reason="Authorized under explicit human control.",
            scheme=self.scheme,
        )


# ---------------------------------------------------------------------------
# Validated Plugin Registry (Pluggable Neural/World, Immutable Core Invariants)
# ---------------------------------------------------------------------------


def _assert_conforms(obj: Any, protocol_cls: type, slot: str) -> None:
    if not isinstance(obj, protocol_cls):
        raise TypeError(
            f"Backend for slot '{slot}' ({type(obj).__name__}) does not satisfy "
            f"{protocol_cls.__name__}."
        )


class HSAAPluginRegistry:
    """Runtime-validated registry for swapping neural/world-model backends while keeping
    symbolic verification and governance invariants strictly immutable.
    """

    def __init__(
        self,
        encoder: Optional[NeuralEncoderProtocol] = None,
        reasoner: Optional[FrontierReasonerProtocol] = None,
        world_model: Optional[LatentWorldModelProtocol] = None,
        verifier: Optional[SymbolicVerifierProtocol] = None,
        governance: Optional[GovernanceKernelProtocol] = None,
    ):
        enc = encoder if encoder is not None else StdlibHashEncoderAdapter()
        rsn = reasoner if reasoner is not None else StdlibTemplateReasonerAdapter()
        wm = world_model if world_model is not None else StdlibCausalWorldModelAdapter()
        ver = verifier if verifier is not None else PaninianSymbolicVerifierAdapter()
        gov = governance if governance is not None else DefaultGovernanceKernelAdapter()

        _assert_conforms(enc, NeuralEncoderProtocol, "encoder")
        _assert_conforms(rsn, FrontierReasonerProtocol, "reasoner")
        _assert_conforms(wm, LatentWorldModelProtocol, "world_model")
        _assert_conforms(ver, SymbolicVerifierProtocol, "verifier")
        _assert_conforms(gov, GovernanceKernelProtocol, "governance")

        object.__setattr__(self, "_verifier", ver)
        object.__setattr__(self, "_governance", gov)
        object.__setattr__(
            self,
            "_catalog",
            {
                "encoder": {enc.model_id: enc},
                "reasoner": {rsn.model_id: rsn},
                "world_model": {wm.model_id: wm},
            },
        )
        object.__setattr__(
            self,
            "_metadata",
            {
                "encoder": {enc.model_id: BackendMetadata(enc.model_id, "encoder")},
                "reasoner": {rsn.model_id: BackendMetadata(rsn.model_id, "reasoner")},
                "world_model": {wm.model_id: BackendMetadata(wm.model_id, "world_model")},
            },
        )
        object.__setattr__(
            self,
            "_active",
            {
                "encoder": enc.model_id,
                "reasoner": rsn.model_id,
                "world_model": wm.model_id,
            },
        )
        object.__setattr__(
            self,
            "_swap_log",
            [
                RegistryEvent("INITIALIZED", "encoder", None, enc.model_id),
                RegistryEvent("INITIALIZED", "reasoner", None, rsn.model_id),
                RegistryEvent("INITIALIZED", "world_model", None, wm.model_id),
                RegistryEvent("LOCKED", "verifier", None, ver.verifier_id),
                RegistryEvent("LOCKED", "governance", None, gov.scheme),
            ],
        )
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_sealed", False):
            raise PermissionError(
                f"Cannot directly mutate attribute '{name}' on HSAAPluginRegistry; "
                "use register()/swap() for pluggable slots. Core verifier and governance are immutable."
            )
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise PermissionError(f"Cannot delete attribute '{name}' on HSAAPluginRegistry.")

    @property
    def encoder(self) -> NeuralEncoderProtocol:
        return self._catalog["encoder"][self._active["encoder"]]

    @property
    def reasoner(self) -> FrontierReasonerProtocol:
        return self._catalog["reasoner"][self._active["reasoner"]]

    @property
    def world_model(self) -> LatentWorldModelProtocol:
        return self._catalog["world_model"][self._active["world_model"]]

    @property
    def verifier(self) -> SymbolicVerifierProtocol:
        return self._verifier

    @property
    def governance(self) -> GovernanceKernelProtocol:
        return self._governance

    @property
    def swap_log(self) -> Tuple[RegistryEvent, ...]:
        return tuple(self._swap_log)

    def _validate_pluggable_slot(self, slot: str) -> type:
        if slot in IMMUTABLE_SLOTS:
            raise PermissionError(
                f"Core invariant slot '{slot}' is immutable and cannot be registered, swapped, or unregistered."
            )
        if slot not in PLUGGABLE_PROTOCOLS:
            raise ValueError(
                f"Unknown plugin slot '{slot}'. Allowed pluggable slots: {sorted(PLUGGABLE_SLOTS)}."
            )
        return PLUGGABLE_PROTOCOLS[slot]

    def register(
        self,
        slot: str,
        name: str,
        backend: Any,
        *,
        version: str = "1.0.0",
        provider: str = "custom",
    ) -> BackendMetadata:
        """Registers a protocol-verified backend for a pluggable slot without activating it."""
        proto = self._validate_pluggable_slot(slot)
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Backend name must be non-empty.")
        _assert_conforms(backend, proto, slot)
        meta = BackendMetadata(name=clean_name, slot=slot, version=version, provider=provider)
        self._catalog[slot][clean_name] = backend
        self._metadata[slot][clean_name] = meta
        self._swap_log.append(RegistryEvent("REGISTERED", slot, None, clean_name))
        return meta

    def swap(
        self,
        slot: str,
        name_or_backend: Any,
        *,
        name: Optional[str] = None,
        version: str = "1.0.0",
        provider: str = "custom",
    ) -> RegistryEvent:
        """Atomically swaps the active backend for a pluggable slot after protocol validation."""
        proto = self._validate_pluggable_slot(slot)
        old_name = self._active[slot]

        if isinstance(name_or_backend, str):
            target_name = name_or_backend.strip()
            if target_name not in self._catalog[slot]:
                raise KeyError(f"Backend '{target_name}' is not registered for slot '{slot}'.")
        else:
            _assert_conforms(name_or_backend, proto, slot)
            target_name = (name or getattr(name_or_backend, "model_id", "")).strip()
            if not target_name:
                raise ValueError("Backend must provide a non-empty name or model_id.")
            self._catalog[slot][target_name] = name_or_backend
            self._metadata[slot][target_name] = BackendMetadata(
                name=target_name,
                slot=slot,
                version=version,
                provider=provider,
            )

        self._active[slot] = target_name
        event = RegistryEvent("SWAPPED", slot, old_name, target_name)
        self._swap_log.append(event)
        return event

    def unregister(self, slot: str, name: str) -> None:
        """Removes an inactive registered backend from a pluggable slot."""
        self._validate_pluggable_slot(slot)
        if name not in self._catalog[slot]:
            raise KeyError(f"Backend '{name}' is not registered for slot '{slot}'.")
        if self._active[slot] == name:
            raise PermissionError(f"Cannot unregister active backend '{name}' in slot '{slot}'; swap first.")
        del self._catalog[slot][name]
        del self._metadata[slot][name]
        self._swap_log.append(RegistryEvent("UNREGISTERED", slot, name, ""))

    def list_backends(self, slot: Optional[str] = None) -> Dict[str, List[str]]:
        if slot is not None:
            self._validate_pluggable_slot(slot)
            return {slot: sorted(self._catalog[slot].keys())}
        return {s: sorted(self._catalog[s].keys()) for s in sorted(PLUGGABLE_SLOTS)}

    def snapshot(self) -> Dict[str, Any]:
        return {
            "active_pluggable": dict(self._active),
            "immutable_core": {
                "verifier": self._verifier.verifier_id,
                "governance": self._governance.scheme,
            },
            "registered_backends": self.list_backends(),
            "swap_events": len(self._swap_log),
        }


def create_default_registry() -> HSAAPluginRegistry:
    """Creates a default HSAAPluginRegistry wired exclusively with pure-stdlib reference adapters."""
    return HSAAPluginRegistry()
