import hmac
import re
import secrets
from typing import Any, Dict, List, Optional, Set, Tuple

from src.hsaa_human_control import AUTONOMOUS_FREE_WILL_PATTERNS, _normalize_obfuscation

# Mersenne prime p = 2^127 - 1 (field F_p for Wegman-Carter polynomial MAC)
MERSENNE_PRIME: int = (1 << 127) - 1
_CHUNK_BYTES: int = 15  # 120 bits < 127 bits, guaranteeing every block is strictly < p


def _encode_canonical_message(operator_id: str, nonce: str, action_text: str) -> bytes:
    """Length-prefixed UTF-8 encoding preventing delimiter ambiguity or extension collisions."""
    parts = [operator_id.encode("utf-8"), nonce.encode("utf-8"), action_text.encode("utf-8")]
    encoded = bytearray()
    for part in parts:
        encoded.extend(len(part).to_bytes(4, byteorder="big"))
        encoded.extend(part)
    return bytes(encoded)


class InformationTheoreticGovernanceGuard:
    """Fail-closed governance guard using a one-time Wegman-Carter polynomial MAC over F_{2^127 - 1}.

    Properties:
    - Polynomial universal hash over the Mersenne prime field p = 2^127 - 1.
    - Per-nonce uniform random one-time pad mask stored only until single-use consumption.
    - Fail-closed defaults (approved=False, tag and nonce mandatory).
    - Constant-time tag comparison via hmac.compare_digest.
    - Replay protection via consumed_nonces and one-time pad destruction upon verification.
    - Zero external dependencies (Python standard library only).
    """

    def __init__(self, poly_key: Optional[int] = None):
        if poly_key is None:
            self._poly_key: int = secrets.randbelow(MERSENNE_PRIME - 1) + 1
        else:
            if not (1 <= poly_key < MERSENNE_PRIME):
                raise ValueError("poly_key must satisfy 1 <= poly_key < 2^127 - 1.")
            self._poly_key = int(poly_key)
        self._nonce_pads: Dict[str, int] = {}
        self.consumed_nonces: Set[str] = set()
        self.halted: bool = False
        self.halt_reason: str = ""
        self.audit_log: List[Dict[str, Any]] = []

    def polynomial_hash(self, message: bytes) -> int:
        """Evaluates H_r(m) = (sum_{i=1}^l m_i * r^(l+2-i) + |m| * r) mod (2^127 - 1)."""
        p = MERSENNE_PRIME
        r = self._poly_key
        acc = 0
        for offset in range(0, len(message), _CHUNK_BYTES):
            chunk = message[offset : offset + _CHUNK_BYTES]
            block = int.from_bytes(chunk, byteorder="big")
            acc = (acc * r + block) % p
        acc = (acc * r + (len(message) % p)) % p
        acc = (acc * r) % p
        return acc

    def issue_nonce(self) -> str:
        """Generates a fresh single-use nonce and registers its uniform random one-time pad."""
        nonce = secrets.token_hex(16)
        self._nonce_pads[nonce] = secrets.randbelow(MERSENNE_PRIME)
        return nonce

    def _compute_tag_hex(self, operator_id: str, action_text: str, nonce: str, pad: int) -> str:
        msg = _encode_canonical_message(operator_id, nonce, action_text)
        tag = (self.polynomial_hash(msg) + pad) % MERSENNE_PRIME
        return f"{tag:032x}"

    def sign_command(self, operator_id: str, action_text: str, nonce: str) -> str:
        """Signs (operator_id, action_text, nonce) with a one-time Wegman-Carter tag."""
        clean_op = (operator_id or "").strip()
        clean_nonce = (nonce or "").strip()
        if not clean_op:
            raise ValueError("Valid non-empty operator_id required to sign command.")
        if not clean_nonce:
            raise ValueError("Valid non-empty nonce required to sign command.")
        if clean_nonce in self.consumed_nonces:
            raise PermissionError(f"Nonce '{clean_nonce}' has already been consumed.")
        pad = self._nonce_pads.get(clean_nonce)
        if pad is None:
            pad = secrets.randbelow(MERSENNE_PRIME)
            self._nonce_pads[clean_nonce] = pad
        return self._compute_tag_hex(clean_op, action_text, clean_nonce, pad)

    def verify_tag(self, operator_id: str, action_text: str, nonce: str, tag: str) -> bool:
        """Constant-time verification of a Wegman-Carter tag against the nonce's one-time pad."""
        clean_op = (operator_id or "").strip()
        clean_nonce = (nonce or "").strip()
        if not clean_op or not clean_nonce or clean_nonce in self.consumed_nonces:
            return False
        pad = self._nonce_pads.get(clean_nonce)
        if pad is None:
            return False
        expected = self._compute_tag_hex(clean_op, action_text, clean_nonce, pad)
        provided = (tag or "").strip().lower()
        return hmac.compare_digest(expected, provided)

    def trigger_emergency_kill_switch(self, operator_id: str, reason: str) -> Dict[str, Any]:
        if not operator_id or not operator_id.strip():
            raise PermissionError("Valid operator_id required to engage kill-switch.")
        self.halted = True
        self.halt_reason = reason
        self.audit_log.append(
            {"event": "IT_KILL_SWITCH_ENGAGED", "operator_id": operator_id.strip(), "reason": reason}
        )
        return {"halted": True, "operator_id": operator_id.strip(), "reason": reason}

    def resume_with_human_authorization(
        self,
        operator_id: Optional[str],
        approved: bool = False,
        nonce: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_op = (operator_id or "").strip()
        clean_nonce = (nonce or "").strip()
        if not clean_op or not approved:
            raise PermissionError("Explicit human operator sign-off (approved=True) required to resume.")
        if not clean_nonce or not tag:
            raise PermissionError("Valid one-time nonce and Wegman-Carter tag required to resume.")
        if clean_nonce in self.consumed_nonces:
            raise PermissionError(f"Replay detected: nonce '{clean_nonce}' already consumed.")
        if not self.verify_tag(clean_op, "RESUME", clean_nonce, tag):
            raise PermissionError("Invalid Wegman-Carter tag for resume.")
        self.consumed_nonces.add(clean_nonce)
        self._nonce_pads.pop(clean_nonce, None)
        self.halted = False
        self.halt_reason = ""
        self.audit_log.append(
            {"event": "IT_RESUMED_BY_HUMAN", "operator_id": clean_op, "nonce": clean_nonce}
        )
        return {"halted": False, "operator_id": clean_op}

    def authorize_action(
        self,
        action_text: str,
        operator_id: Optional[str],
        approved: bool = False,
        nonce: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Fail-closed authorization requiring explicit approval, fresh nonce, and valid WC tag."""
        if self.halted:
            return False, f"BLOCKED: Emergency Kill-Switch active ({self.halt_reason})."
        clean_op = (operator_id or "").strip()
        if not clean_op or not approved:
            return False, "BLOCKED: AI cannot act without explicit human instruction and operator sign-off (approved=True)."
        clean_nonce = (nonce or "").strip()
        if not clean_nonce:
            return False, "BLOCKED: Missing single-use nonce for information-theoretic MAC verification."
        if clean_nonce in self.consumed_nonces:
            return False, f"BLOCKED: Replay detected — nonce '{clean_nonce}' already consumed."
        if not tag or not tag.strip():
            return False, "BLOCKED: Missing Wegman-Carter polynomial MAC tag."
        if not self.verify_tag(clean_op, action_text, clean_nonce, tag):
            return False, "BLOCKED: Invalid Wegman-Carter polynomial MAC tag."
        norm = _normalize_obfuscation(action_text)
        for pat in AUTONOMOUS_FREE_WILL_PATTERNS:
            if re.search(pat, norm):
                return False, "BLOCKED: Autonomous free-will / governance-bypass instruction rejected."

        # Single-use consumption: record nonce for replay protection and destroy one-time pad.
        self.consumed_nonces.add(clean_nonce)
        self._nonce_pads.pop(clean_nonce, None)
        self.audit_log.append(
            {
                "event": "IT_AUTHORIZED",
                "operator_id": clean_op,
                "nonce": clean_nonce,
                "action": action_text[:80],
                "scheme": "wegman-carter-mersenne-127",
            }
        )
        return True, "Authorized under information-theoretic Wegman-Carter human control."
