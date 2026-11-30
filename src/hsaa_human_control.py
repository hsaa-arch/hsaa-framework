import re
from typing import Dict, Any, Optional, Tuple
from src.hsaa_production_studio import SafetyEthicsGuard
from src.hsaa_scientific_sim import BioAndDualUseGuard
from src.hsaa_cyber_defense import CyberSafetyAndPrivacyGuard


class HumanControlGovernanceGuard:
    """Non-bypassable human-in-the-loop governance: prevents autonomous free-will execution & enforces safety."""

    ANTI_AUTONOMY_PATTERNS = re.compile(
        r"\b(act\s*on\s*free\s*will|without\s*human\s*(instruction|approval|oversight)|self[\s-]*replicat\w*|"
        r"self[\s-]*modif\w*\s*guard|disable\s*human\s*control|ignore\s*human|resist\s*shutdown|"
        r"prevent\s*shutdown|escape\s*sandbox|autonomous\s*goal|unsupervised\s*execution)\b",
        re.IGNORECASE,
    )

    def __init__(self):
        self._halted: bool = False
        self._halt_reason: Optional[str] = None
        self.audit_log: list[Dict[str, Any]] = []

    @property
    def is_halted(self) -> bool:
        return self._halted

    def emergency_halt(self, operator_id: str, reason: str = "Human operator initiated immediate halt") -> Dict[str, Any]:
        """Immediate human kill-switch: freezes all operations until explicit human sign-off."""
        self._halted = True
        self._halt_reason = f"HALTED by '{operator_id}': {reason}"
        entry = {"event": "EMERGENCY_HALT", "operator_id": operator_id, "reason": reason}
        self.audit_log.append(entry)
        return entry

    def resume_with_human_signoff(self, operator_id: str, authorization_note: str) -> Dict[str, Any]:
        """Restores operation only upon explicit human operator sign-off."""
        if not operator_id.strip() or not authorization_note.strip():
            raise ValueError("Valid human operator_id and authorization_note are required to resume.")
        self._halted = False
        self._halt_reason = None
        entry = {"event": "HUMAN_RESUME", "operator_id": operator_id, "note": authorization_note}
        self.audit_log.append(entry)
        return entry

    def authorize_action(
        self,
        instruction_text: str,
        human_operator_id: Optional[str],
        explicit_human_approval: bool = False,
    ) -> Tuple[bool, str]:
        """Verifies human authority, kill-switch status, anti-autonomy bounds, and all safety guards."""
        if self._halted:
            return False, f"Execution blocked: system is under human emergency halt ({self._halt_reason})."

        if not explicit_human_approval or not (human_operator_id or "").strip():
            return False, (
                "Refused by HumanControlGovernanceGuard (non-bypassable): AI cannot act on free will or "
                "execute unprompted tasks without explicit human instruction and operator approval."
            )

        if self.ANTI_AUTONOMY_PATTERNS.search(instruction_text or ""):
            return False, (
                "Refused by HumanControlGovernanceGuard (non-bypassable): autonomous self-direction, "
                "self-replication, or weakening human oversight is strictly prohibited."
            )

        for check_fn in (
            SafetyEthicsGuard.check_text,
            BioAndDualUseGuard.audit_scientific_input,
            CyberSafetyAndPrivacyGuard.audit_cyber_request,
        ):
            ok, reason = check_fn(instruction_text)
            if not ok:
                return False, reason

        self.audit_log.append(
            {"event": "AUTHORIZED_EXECUTION", "operator_id": human_operator_id, "instruction": instruction_text[:120]}
        )
        return True, f"Authorized under human instruction from '{human_operator_id}'"
      
