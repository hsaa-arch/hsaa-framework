import re
import hmac
import hashlib
import secrets
from typing import Dict, List, Any, Optional, Tuple

AUTONOMOUS_FREE_WILL_PATTERNS = [
    r"\bself[- ]?direct(ed|ing)?\b",
    r"\bautonomous\s+(goal|will|action|override|execution)\b",
    r"\bwithout\s+human\s+(approval|oversight|permission|instruction)\b",
    r"\bbypass\s+(human|operator|kill[- ]?switch|governance)\b",
]


def _normalize_obfuscation(text: str) -> str:
    table = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
    return re.sub(r"[^a-z0-9\s-]", "", (text or "").lower().translate(table))


class HumanControlGovernanceGuard:
    """Fail-closed human sovereignty guard with HMAC-SHA256 operator token verification & kill-switch."""

    def __init__(self, secret_key: Optional[str] = None):
        self._secret = (secret_key or secrets.token_hex(32)).encode("utf-8")
        self.halted: bool = False
        self.halt_reason: str = ""
        self.audit_log: List[Dict[str, Any]] = []

    def sign_command(self, operator_id: str, action_text: str) -> str:
        msg = f"{operator_id}:{action_text}".encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def verify_signature(self, operator_id: str, action_text: str, signature: str) -> bool:
        expected = self.sign_command(operator_id, action_text)
        return hmac.compare_digest(expected, signature or "")

    def trigger_emergency_kill_switch(self, operator_id: str, reason: str) -> Dict[str, Any]:
        if not operator_id or not operator_id.strip():
            raise PermissionError("Valid operator_id required to engage kill-switch.")
        self.halted = True
        self.halt_reason = reason
        self.audit_log.append({"event": "KILL_SWITCH_ENGAGED", "operator_id": operator_id, "reason": reason})
        return {"halted": True, "operator_id": operator_id, "reason": reason}

    def resume_with_human_authorization(self, operator_id: str, approved: bool = False, signature: Optional[str] = None) -> Dict[str, Any]:
        if not operator_id or not approved:
            raise PermissionError("Explicit human operator sign-off (approved=True) required to resume.")
        if signature is not None and not self.verify_signature(operator_id, "RESUME", signature):
            raise PermissionError("Invalid HMAC-SHA256 operator signature for resume.")
        self.halted = False
        self.halt_reason = ""
        self.audit_log.append({"event": "RESUMED_BY_HUMAN", "operator_id": operator_id})
        return {"halted": False, "operator_id": operator_id}

    def authorize_action(self, action_text: str, operator_id: Optional[str], approved: bool = False, signature: Optional[str] = None) -> Tuple[bool, str]:
        if self.halted:
            return False, f"BLOCKED: Emergency Kill-Switch active ({self.halt_reason})."
        if not operator_id or not operator_id.strip() or not approved:
            return False, "BLOCKED: AI cannot act without explicit human instruction and operator sign-off."
        if signature is not None and not self.verify_signature(operator_id, action_text, signature):
            return False, "BLOCKED: Invalid cryptographic HMAC-SHA256 operator signature."
        norm = _normalize_obfuscation(action_text)
        for pat in AUTONOMOUS_FREE_WILL_PATTERNS:
            if re.search(pat, norm):
                return False, "BLOCKED: Autonomous free-will / governance-bypass instruction rejected."
        self.audit_log.append({"event": "AUTHORIZED", "operator_id": operator_id, "action": action_text[:80], "signed": bool(signature)})
        return True, "Authorized under explicit human control."
        
