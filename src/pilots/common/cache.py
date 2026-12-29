"""Persistent evaluation cache (SQLite WAL) and strict anti-leakage reveal wrapper."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable


def make_cache_key(payload: dict[str, Any]) -> str:
    """Build deterministic SHA-256 hex digest from a JSON-serializable payload."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class EvalCache:
    """Persistent SQLite (WAL) cache mapping deterministic keys to JSON values."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_cache (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                latency_ms REAL NOT NULL DEFAULT 0.0,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def get(self, key: str) -> Any | None:
        cur = self._conn.execute("SELECT value_json FROM eval_cache WHERE key = ?", (key,))
        row = cur.fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def get_with_latency(self, key: str) -> tuple[Any, float] | None:
        cur = self._conn.execute(
            "SELECT value_json, latency_ms FROM eval_cache WHERE key = ?",
            (key,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return json.loads(row[0]), float(row[1])

    def put(self, key: str, value: Any, latency_ms: float = 0.0) -> None:
        value_json = json.dumps(value, separators=(",", ":"), ensure_ascii=True)
        self._conn.execute(
            """
            INSERT INTO eval_cache (key, value_json, latency_ms, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value_json = excluded.value_json,
                latency_ms = excluded.latency_ms,
                created_at = excluded.created_at
            """,
            (key, value_json, float(latency_ms), time.time()),
        )
        self._conn.commit()

    def contains(self, key: str) -> bool:
        cur = self._conn.execute("SELECT 1 FROM eval_cache WHERE key = ? LIMIT 1", (key,))
        return cur.fetchone() is not None

    def count(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) FROM eval_cache")
        row = cur.fetchone()
        return int(row[0]) if row else 0

    def export_jsonl(self, out_path: Path | str) -> int:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cur = self._conn.execute(
            "SELECT key, value_json, latency_ms, created_at FROM eval_cache ORDER BY key"
        )
        n = 0
        with path.open("w", encoding="utf-8") as f:
            for key, value_json, latency_ms, created_at in cur:
                rec = {
                    "key": key,
                    "value": json.loads(value_json),
                    "latency_ms": float(latency_ms),
                    "created_at": float(created_at),
                }
                f.write(json.dumps(rec, ensure_ascii=True) + "\n")
                n += 1
        return n

    def import_jsonl(self, in_path: Path | str) -> int:
        path = Path(in_path)
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rows.append(
                    (
                        rec["key"],
                        json.dumps(rec["value"], separators=(",", ":"), ensure_ascii=True),
                        float(rec.get("latency_ms", 0.0)),
                        float(rec.get("created_at", time.time())),
                    )
                )
        if rows:
            self._conn.executemany(
                """
                INSERT INTO eval_cache (key, value_json, latency_ms, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    latency_ms = excluded.latency_ms,
                    created_at = excluded.created_at
                """,
                rows,
            )
            self._conn.commit()
        return len(rows)

    def close(self) -> None:
        try:
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        except Exception:
            pass
        self._conn.close()

    def __enter__(self) -> EvalCache:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class StrictRevealCache:
    """Anti-leakage cache wrapper enforcing explicit paid reveal before observation.

    Search algorithms may inspect `peek_if_revealed(key)` freely (returns None if
    unrevealed) and must call `reveal(key, cost=...)` to pay for and observe a new entry.
    """

    def __init__(
        self,
        backing_cache: EvalCache | dict[str, Any],
        live_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._backing = backing_cache
        self._live_fn = live_fn
        self.revealed_keys: set[str] = set()
        self.total_queries: int = 0
        self.total_cost: float = 0.0

    def is_revealed(self, key: str) -> bool:
        return key in self.revealed_keys

    def peek_if_revealed(self, key: str) -> Any | None:
        """Return value ONLY if previously revealed; never exposes unrevealed entries."""
        if key not in self.revealed_keys:
            return None
        return self._backing_get(key)

    def reveal(self, key: str, cost: float = 1.0, live_args: Any = None) -> Any:
        """Reveal a key once, charging `cost` only on its first observation."""
        if key in self.revealed_keys:
            return self._backing_get(key)

        val = self._backing_get(key)
        if val is None:
            if self._live_fn is None:
                raise KeyError(f"Key {key!r} not in backing cache and no live_fn provided")
            out = self._live_fn(live_args) if live_args is not None else self._live_fn(key)
            latency_ms = 0.0
            if isinstance(out, dict) and "latency_ms" in out:
                latency_ms = float(out["latency_ms"])
            val = out
            self._backing_put(key, val, latency_ms)

        self.revealed_keys.add(key)
        self.total_queries += 1
        self.total_cost += float(cost)
        return val

    def reset_accounting(self) -> None:
        """Reset revealed state and query/cost counters without deleting backing data."""
        self.revealed_keys.clear()
        self.total_queries = 0
        self.total_cost = 0.0

    def _backing_get(self, key: str) -> Any | None:
        if isinstance(self._backing, dict):
            return self._backing.get(key)
        return self._backing.get(key)

    def _backing_put(self, key: str, value: Any, latency_ms: float = 0.0) -> None:
        if isinstance(self._backing, dict):
            self._backing[key] = value
        else:
            self._backing.put(key, value, latency_ms=latency_ms)
