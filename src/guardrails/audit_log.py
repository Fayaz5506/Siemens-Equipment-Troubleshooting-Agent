"""Tamper-evident append-only JSONL audit logger with SHA-256 hash chaining."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import get_settings

_LOG_LOCK = threading.Lock()
GENESIS_HASH = "GENESIS"


def _compute_entry_hash(record_without_hash: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hash over an audit record."""
    canonical = json.dumps(
        record_without_hash,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _get_last_hash(target: Path) -> str:
    """Read the entry_hash of the final line in the audit log, or GENESIS if empty."""
    if not target.exists():
        return GENESIS_HASH
    last_line = ""
    with target.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                last_line = stripped
    if not last_line:
        return GENESIS_HASH
    try:
        parsed = json.loads(last_line)
        return str(parsed.get("entry_hash") or GENESIS_HASH)
    except json.JSONDecodeError:
        return "CORRUPTED_PREV_LINE"


def append_audit_record(entry: dict[str, Any], log_path: Path | None = None) -> Path:
    """Append a structured, hash-chained audit event as a single JSON line."""
    target = log_path or get_settings().audit_log_path
    target.parent.mkdir(parents=True, exist_ok=True)

    with _LOG_LOCK:
        prev_hash = _get_last_hash(target)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **entry,
            "prev_hash": prev_hash,
        }
        # Normalize through JSON roundtrip before hashing so read/verify matches identically
        normalized = json.loads(json.dumps(record, default=str))
        normalized["entry_hash"] = _compute_entry_hash(normalized)
        line = json.dumps(normalized, default=str)
        with target.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return target


def read_audit_records(limit: int = 500, log_path: Path | None = None) -> list[dict[str, Any]]:
    """Read recent audit records (newest first)."""
    target = log_path or get_settings().audit_log_path
    if not target.exists():
        return []
    records: list[dict[str, Any]] = []
    with _LOG_LOCK:
        with target.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    records.reverse()
    return records[:limit]


def verify_audit_chain(log_path: Path | None = None) -> dict[str, Any]:
    """Verify cryptographic hash-chain integrity across all lines of audit_log.jsonl."""
    target = log_path or get_settings().audit_log_path
    if not target.exists():
        return {"valid": True, "total_entries": 0, "errors": []}

    errors: list[str] = []
    expected_prev = GENESIS_HASH
    total = 0

    with _LOG_LOCK:
        with target.open("r", encoding="utf-8") as f:
            for idx, raw_line in enumerate(f, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                total += 1
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    errors.append(f"Line {idx}: invalid JSON ({exc})")
                    expected_prev = "CORRUPTED"
                    continue

                recorded_prev = record.get("prev_hash")
                recorded_hash = record.get("entry_hash")
                if recorded_prev != expected_prev:
                    errors.append(
                        f"Line {idx}: prev_hash mismatch (expected '{expected_prev[:12]}...', got '{str(recorded_prev)[:12]}...')"
                    )

                body = {k: v for k, v in record.items() if k != "entry_hash"}
                recomputed = _compute_entry_hash(body)
                if recorded_hash != recomputed:
                    errors.append(
                        f"Line {idx}: entry_hash mismatch (record modified or tampered)"
                    )

                expected_prev = str(recorded_hash or "")

    return {
        "valid": len(errors) == 0,
        "total_entries": total,
        "errors": errors,
    }
