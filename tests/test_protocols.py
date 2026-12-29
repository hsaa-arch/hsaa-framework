import ast
import math
import pathlib
import sys

import pytest

from src.hsaa_human_control import HumanControlGovernanceGuard
from src.hsaa_protocols import (
    DefaultGovernanceKernelAdapter,
    FrontierReasonerProtocol,
    GovernanceDecision,
    GovernanceKernelProtocol,
    HSAAPluginRegistry,
    IMMUTABLE_SLOTS,
    LatentWorldModelProtocol,
    NeuralEncoderProtocol,
    PLUGGABLE_SLOTS,
    PaninianSymbolicVerifierAdapter,
    ReasoningResponse,
    StdlibCausalWorldModelAdapter,
    StdlibHashEncoderAdapter,
    StdlibTemplateReasonerAdapter,
    SymbolicVerifierProtocol,
    VerificationResult,
    WorldStepResult,
    create_default_registry,
)


class _CustomEncoder:
    dim = 4
    model_id = "custom-encoder-v2"

    def encode(self, text: str):
        base = float(len(text))
        return [base, 1.0, 0.0, -1.0]

    def encode_batch(self, texts):
        return [self.encode(t) for t in texts]


class _CustomReasoner:
    model_id = "custom-reasoner-v2"

    def reason(self, prompt: str, context, max_tokens: int = 256) -> ReasoningResponse:
        return ReasoningResponse(
            answer=f"CUSTOM::{prompt}::{len(context)}",
            evidence_used=tuple(context),
            confidence=0.95,
            model_id=self.model_id,
        )


class _CustomWorldModel:
    model_id = "custom-world-v2"

    def predict_next_state(self, state, action: str, horizon: int = 1) -> WorldStepResult:
        nxt = {**state, "mode": f"custom:{action}", "horizon": horizon}
        return WorldStepResult(next_state=nxt, delta_summary="custom step", world_model_id=self.model_id)


class _BrokenEncoder:
    dim = 4
    model_id = "broken-no-batch"

    def encode(self, text: str):
        return [0.0, 0.0, 0.0, 0.0]


def test_hsaa_protocols_uses_only_python_stdlib():
    src_path = pathlib.Path(__file__).resolve().parent.parent / "src" / "hsaa_protocols.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    top_level_imports = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.add(node.module.split(".")[0])

    assert top_level_imports <= sys.stdlib_module_names


def test_default_adapters_conform_to_runtime_checkable_protocols():
    reg = create_default_registry()
    assert isinstance(reg.encoder, NeuralEncoderProtocol)
    assert isinstance(reg.reasoner, FrontierReasonerProtocol)
    assert isinstance(reg.world_model, LatentWorldModelProtocol)
    assert isinstance(reg.verifier, SymbolicVerifierProtocol)
    assert isinstance(reg.governance, GovernanceKernelProtocol)

    assert not isinstance(_BrokenEncoder(), NeuralEncoderProtocol)
    assert not isinstance(object(), FrontierReasonerProtocol)
    assert not isinstance(object(), LatentWorldModelProtocol)
    assert not isinstance(object(), SymbolicVerifierProtocol)
    assert not isinstance(object(), GovernanceKernelProtocol)


def test_stdlib_reference_adapters_behavior():
    enc = StdlibHashEncoderAdapter(dim=16)
    v1 = enc.encode("Regolith radiation shield")
    v2 = enc.encode("Regolith radiation shield")
    v_empty = enc.encode("")
    assert len(v1) == 16 and v1 == v2
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, abs_tol=1e-4)
    assert v_empty == [0.0] * 16
    assert len(enc.encode_batch(["alpha", "beta"])) == 2
    with pytest.raises(ValueError):
        StdlibHashEncoderAdapter(dim=0)

    rsn = StdlibTemplateReasonerAdapter()
    empty_resp = rsn.reason("Where?", [])
    assert empty_resp.confidence == 0.0 and empty_resp.evidence_used == ()
    resp = rsn.reason("Shield?", ["Two-meter regolith attenuates GCR"], max_tokens=12)
    assert resp.confidence > 0.5 and len(resp.answer.split()) <= 12
    with pytest.raises(ValueError):
        rsn.reason("Bad", ["ctx"], max_tokens=0)

    wm = StdlibCausalWorldModelAdapter()
    step = wm.predict_next_state({"step": 0}, "engage_shield", horizon=2)
    assert step.next_state["step"] == 2
    assert step.next_state["last_action"] == "engage_shield"
    assert len(step.next_state["action_history"]) == 2
    with pytest.raises(ValueError):
        wm.predict_next_state({}, "noop", horizon=0)


def test_paninian_verifier_and_governance_kernel_adapters():
    verifier = PaninianSymbolicVerifierAdapter()
    good_node = {
        "node_id": "s0",
        "tier": 0,
        "dhatu_root": "√rakṣ (to protect / preserve)",
        "sanskrit_sutra": "॥ रक्ष्+तुमुन् [karaṇa] : shield मूलतत्त्वं प्रमाणितम् ॥",
        "literal_meaning": "Regolith radiation shield",
    }
    bad_node = {
        "node_id": "b0",
        "tier": 0,
        "dhatu_root": "√budh (to awaken / know)",
        "sanskrit_sutra": "॥ बुध्+क्त [karman] : theory मूलतत्त्वं प्रमाणितम् ॥",
        "literal_meaning": "Quantum shield theory",
    }
    assert verifier.validate_node(good_node).verified is True
    assert verifier.verify_retrieval("protect habitat with shield", good_node).verified is True
    assert verifier.verify_retrieval("protect habitat with shield", bad_node).verified is False

    # Pure-stdlib governance kernel
    gov = DefaultGovernanceKernelAdapter()
    assert gov.authorize_action("Sync vault", "op_1").authorized is False  # fail-closed default
    sig = gov.sign_command("op_1", "Sync vault")
    assert gov.authorize_action("Sync vault", "op_1", approved=True, signature="forged").authorized is False
    assert gov.authorize_action("Sync vault", "op_1", approved=True, signature=sig).authorized is True
    assert gov.authorize_action("Act without human appr0val", "op_1", approved=True).authorized is False

    gov.trigger_emergency_kill_switch("op_sec", "Test halt")
    assert gov.halted is True
    assert gov.authorize_action("Sync vault", "op_1", approved=True, signature=sig).authorized is False

    # Wrapping existing HumanControlGovernanceGuard
    hc = HumanControlGovernanceGuard(secret_key="wrapper-secret")
    wrapped = DefaultGovernanceKernelAdapter(guard=hc, scheme="hmac-sha256-wrapped")
    wsig = wrapped.sign_command("op_2", "Run sim")
    assert wrapped.authorize_action("Run sim", "op_2", approved=False, signature=wsig).authorized is False
    assert wrapped.authorize_action("Run sim", "op_2", approved=True, signature=wsig).authorized is True
    wrapped.trigger_emergency_kill_switch("op_sec", "Maintenance")
    assert wrapped.halted is True and hc.halted is True


def test_registry_register_swap_and_unregister_pluggable_backends():
    reg = create_default_registry()
    initial_verifier = reg.verifier
    initial_gov = reg.governance

    # Register & swap encoder by name
    meta = reg.register("encoder", "custom-enc", _CustomEncoder(), version="2.0.0", provider="acme")
    assert meta.slot == "encoder" and meta.provider == "acme"
    ev_enc = reg.swap("encoder", "custom-enc")
    assert ev_enc.event == "SWAPPED"
    assert reg.encoder.model_id == "custom-encoder-v2"
    assert reg.encoder.encode("abc") == [3.0, 1.0, 0.0, -1.0]

    # Swap reasoner & world_model directly with live protocol-conforming objects
    reg.swap("reasoner", _CustomReasoner())
    assert reg.reasoner.reason("test", ["e1"]).answer == "CUSTOM::test::1"

    reg.swap("world_model", _CustomWorldModel())
    assert reg.world_model.predict_next_state({}, "boost", horizon=3).next_state["horizon"] == 3

    # Core verifier and governance identities remain completely unchanged after swaps
    assert reg.verifier is initial_verifier
    assert reg.governance is initial_gov

    # Catalog & snapshot reflect swaps
    assert "custom-enc" in reg.list_backends("encoder")["encoder"]
    snap = reg.snapshot()
    assert snap["active_pluggable"]["encoder"] == "custom-enc"
    assert snap["immutable_core"]["verifier"] == initial_verifier.verifier_id
    assert snap["immutable_core"]["governance"] == initial_gov.scheme
    assert snap["swap_events"] == len(reg.swap_log)

    # Cannot unregister currently active backend; can unregister inactive one
    with pytest.raises(PermissionError):
        reg.unregister("encoder", "custom-enc")
    default_enc_id = StdlibHashEncoderAdapter().model_id
    reg.unregister("encoder", default_enc_id)
    assert default_enc_id not in reg.list_backends("encoder")["encoder"]


def test_registry_enforces_immutability_and_contract_validation():
    reg = create_default_registry()

    # Core immutable slots cannot be registered, swapped, or unregistered
    for slot in IMMUTABLE_SLOTS:
        with pytest.raises(PermissionError):
            reg.register(slot, "evil", object())
        with pytest.raises(PermissionError):
            reg.swap(slot, "evil")
        with pytest.raises(PermissionError):
            reg.unregister(slot, "anything")

    # Direct attribute mutation or deletion on registry is forbidden
    with pytest.raises(PermissionError):
        reg.verifier = PaninianSymbolicVerifierAdapter()
    with pytest.raises(PermissionError):
        reg.governance = DefaultGovernanceKernelAdapter()
    with pytest.raises(PermissionError):
        reg.encoder = _CustomEncoder()
    with pytest.raises(PermissionError):
        del reg.verifier

    # Non-conforming pluggable backends rejected
    for slot in PLUGGABLE_SLOTS:
        with pytest.raises(TypeError):
            reg.register(slot, "broken", _BrokenEncoder())
        with pytest.raises(TypeError):
            reg.swap(slot, _BrokenEncoder())

    # Unknown slot, empty name, or missing registered backend rejected
    with pytest.raises(ValueError):
        reg.register("unknown_slot", "x", _CustomEncoder())
    with pytest.raises(ValueError):
        reg.register("encoder", "   ", _CustomEncoder())
    with pytest.raises(KeyError):
        reg.swap("encoder", "does-not-exist")

    # Invalid initial core verifier/governance rejected at construction
    with pytest.raises(TypeError):
        HSAAPluginRegistry(verifier=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        HSAAPluginRegistry(governance=object())  # type: ignore[arg-type]

    # Dataclass return types are frozen / immutable
    dec = GovernanceDecision(authorized=False, reason="blocked")
    with pytest.raises(Exception):
        dec.authorized = True  # type: ignore[misc]
    vr = VerificationResult(verified=True, reason="ok")
    with pytest.raises(Exception):
        vr.verified = False  # type: ignore[misc]
