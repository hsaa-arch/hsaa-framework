"""Deterministic hashing helpers.

Python's built-in ``hash()`` is salted per process (``PYTHONHASHSEED``), so anything derived
from it (embedding buckets, persisted vectors, record IDs) changes between runs. These helpers
use keyed-free BLAKE2b / SHA-256 digests that are identical on every process, host and run.
"""

import hashlib
import json
from typing import Any, Dict, Iterable

# Fields added by the ingest pipeline itself; excluded so re-ingesting an already-tagged
# record yields the same canonical hash as the original input.
DERIVED_FIELDS = frozenset({"paninian_veto", "quantized_vector", "content_hash"})


def stable_token_hash(token: str) -> int:
    """64-bit unsigned BLAKE2b digest of a UTF-8 token (process-independent)."""
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")


def canonical_json(record: Dict[str, Any], exclude: Iterable[str] = DERIVED_FIELDS) -> str:
    """Canonical JSON: sorted keys, compact separators, raw UTF-8 (Devanagari preserved)."""
    skip = set(exclude)
    clean = {k: v for k, v in record.items() if k not in skip}
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_record_hash(record: Dict[str, Any], exclude: Iterable[str] = DERIVED_FIELDS) -> str:
    """Hex SHA-256 of the canonical JSON form of a Sūtra record."""
    return hashlib.sha256(canonical_json(record, exclude).encode("utf-8")).hexdigest()
