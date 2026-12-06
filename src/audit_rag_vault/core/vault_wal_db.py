"""SQLite WAL connection management, deterministic hashing, UTC time parsing, and atomic JSON export."""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Iterator


class AuditVaultError(Exception):
    """Base error raised by audit_rag_vault components."""

    def __init__(self, code: str, message: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "detail": self.detail}


def parse_iso_utc(ts_value: str | dt.datetime) -> dt.datetime:
    """Normalize ISO-8601 timestamp strings (with Z or explicit offset) into UTC-aware datetime."""
    if isinstance(ts_value, dt.datetime):
        if ts_value.tzinfo is None:
            return ts_value.replace(tzinfo=dt.timezone.utc)
        return ts_value.astimezone(dt.timezone.utc)
    cleaned = ts_value.strip()
    if not cleaned:
        raise AuditVaultError("INVALID_TIMESTAMP", "Timestamp string cannot be empty")
    if cleaned.endswith("Z") or cleaned.endswith("z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise AuditVaultError("INVALID_TIMESTAMP", f"Malformed ISO-8601 timestamp: {ts_value}") from exc
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def compute_stable_digest(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest for nested JSON-serializable structures."""
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def atomic_write_json(target_path: str | Path, payload: Any) -> Path:
    """Atomically write formatted JSON to disk via temp file + fsync + os.replace."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".vault_tmp_", suffix=".json", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
    return dest


@dataclasses.dataclass(frozen=True)
class VaultPolicy:
    """Immutable policy configuration shared across modules with deterministic fingerprint."""

    policy_version: str
    chunking: dict[str, Any]
    beam_rewrite: dict[str, Any]
    clearance: dict[str, Any]
    retrieval: dict[str, Any]
    verification: dict[str, Any]

    def digest(self) -> str:
        return compute_stable_digest(dataclasses.asdict(self))


def default_policy_dict() -> dict[str, Any]:
    return {
        "policy_version": "2026.12.1",
        "chunking": {
            "max_chars": 260,
            "overlap_chars": 40,
            "min_chunk_chars": 24,
            "preserve_subject_codes": True,
        },
        "beam_rewrite": {
            "beam_width": 4,
            "max_terms": 10,
            "length_penalty_alpha": 0.7,
            "no_repeat_ngram_size": 2,
            "min_rewrite_terms": 3,
        },
        "clearance": {
            "levels": {
                "PUBLIC": 0,
                "INTERNAL": 1,
                "CONFIDENTIAL": 2,
                "CORE_WORKPAPER": 3,
            },
            "strict_half_open_window": True,
            "deny_on_missing_grant": true_val(),
        },
        "retrieval": {
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
            "rrf_k": 60,
            "lexical_weight": 0.55,
            "semantic_weight": 0.45,
            "embedding_dim": 64,
            "ips_gamma": 0.65,
            "top_k": 5,
            "cache_max_entries": 256,
        },
        "verification": {
            "default_temperature": 1.85,
            "min_grounded_prob": 0.52,
            "ood_energy_threshold": -0.38,
            "min_token_overlap": 0.22,
            "strict_numeric_match": True,
            "multi_segment_review": "auto",
            "max_parallel_revisions": 4,
            "max_sentences_per_revision": 3,
            "on_amount_conflict": "escalate",
            "amount_conflict_relative_tolerance": 0.0,
        },
    }


def true_val() -> bool:
    return True


def load_vault_policy(policy_path: str | Path | None = None) -> VaultPolicy:
    """Load policy JSON from file or fall back to canonical defaults."""
    raw = default_policy_dict()
    if policy_path is not None:
        path = Path(policy_path)
        if path.is_file():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            for section in ("chunking", "beam_rewrite", "clearance", "retrieval", "verification"):
                if isinstance(loaded.get(section), dict):
                    raw[section].update(loaded[section])
            if isinstance(loaded.get("policy_version"), str):
                raw["policy_version"] = loaded["policy_version"]
    return VaultPolicy(
        policy_version=str(raw["policy_version"]),
        chunking=dict(raw["chunking"]),
        beam_rewrite=dict(raw["beam_rewrite"]),
        clearance=dict(raw["clearance"]),
        retrieval=dict(raw["retrieval"]),
        verification=dict(raw["verification"]),
    )


class VaultWalDB:
    """Thread-safe SQLite WAL database wrapper supporting both disk files and in-memory DBs."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._memory_conn: sqlite3.Connection | None = None
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        else:
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row
        self._configure_pragmas()

    def _configure_pragmas(self) -> None:
        with self.connect() as conn:
            if self.db_path != ":memory:":
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")

    @contextlib.contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        if self._memory_conn is not None:
            try:
                yield self._memory_conn
                self._memory_conn.commit()
            except Exception:
                self._memory_conn.rollback()
                raise
            return
        conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def journal_mode(self) -> str:
        with self.connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"

    def close(self) -> None:
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None
