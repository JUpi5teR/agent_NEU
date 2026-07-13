from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from time import monotonic
from typing import Any


_CACHE_MISS = object()
_SNAPSHOT_VERSION = 1
_DEFAULT_ENTRY_LIMIT = 256_000
_DEFAULT_TOTAL_LIMIT = 2_000_000


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _snapshot_digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass
class _CacheEntry:
    value: dict[str, Any]
    expires_at: float
    persistable: bool = True
    tool_name: str | None = None
    tool_version: str | None = None


class LruTtlCache:
    """Thread-safe bounded LRU cache with per-entry expiration."""

    def __init__(self, max_entries: int = 128, ttl_seconds: float = 300.0) -> None:
        if not isinstance(max_entries, int) or isinstance(max_entries, bool) or max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.max_entries = max_entries
        self.ttl_seconds = float(ttl_seconds)
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._lock = threading.RLock()

    def get(self, key: str) -> dict[str, Any] | object:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return _CACHE_MISS
            if entry.expires_at <= monotonic():
                del self._entries[key]
                return _CACHE_MISS
            self._entries.move_to_end(key)
            return copy.deepcopy(entry.value)

    def put(
        self,
        key: str,
        value: dict[str, Any],
        *,
        persistable: bool = True,
        tool_name: str | None = None,
        tool_version: str | None = None,
    ) -> None:
        if not isinstance(key, str) or not key:
            raise ValueError("cache key must be a non-empty string")
        if not isinstance(value, dict):
            raise ValueError("cache value must be an object")
        with self._lock:
            self._entries[key] = _CacheEntry(
                value=copy.deepcopy(value),
                expires_at=monotonic() + self.ttl_seconds,
                persistable=bool(persistable),
                tool_name=tool_name,
                tool_version=tool_version,
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def snapshot(
        self,
        *,
        persist_cache: bool = True,
        max_entry_bytes: int = _DEFAULT_ENTRY_LIMIT,
        max_total_bytes: int = _DEFAULT_TOTAL_LIMIT,
    ) -> dict[str, Any]:
        if not isinstance(max_entry_bytes, int) or max_entry_bytes <= 0:
            raise ValueError("max_entry_bytes must be a positive integer")
        if not isinstance(max_total_bytes, int) or max_total_bytes <= 0:
            raise ValueError("max_total_bytes must be a positive integer")
        now = monotonic()
        entries: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        total_bytes = 0
        with self._lock:
            items = list(self._entries.items())
        for key, entry in items:
            remaining_ttl = entry.expires_at - now
            if remaining_ttl <= 0:
                skipped.append({"key": key, "reason": "expired"})
                continue
            if not persist_cache:
                skipped.append({"key": key, "reason": "cache_persistence_disabled"})
                continue
            if not entry.persistable:
                skipped.append({"key": key, "reason": "tool_persistence_disabled"})
                continue
            serialized = {
                "key": key,
                "value": copy.deepcopy(entry.value),
                "remaining_ttl_seconds": remaining_ttl,
                "tool_name": entry.tool_name,
                "tool_version": entry.tool_version,
            }
            try:
                entry_bytes = len(_canonical_json(serialized).encode("utf-8"))
            except (TypeError, ValueError):
                skipped.append({"key": key, "reason": "not_json_serializable"})
                continue
            if entry_bytes > max_entry_bytes:
                skipped.append({"key": key, "reason": "entry_size_limit"})
                continue
            if total_bytes + entry_bytes > max_total_bytes:
                skipped.append({"key": key, "reason": "snapshot_size_limit"})
                continue
            serialized["serialized_bytes"] = entry_bytes
            entries.append(serialized)
            total_bytes += entry_bytes
        return {
            "max_entries": self.max_entries,
            "ttl_seconds": self.ttl_seconds,
            "entries": entries,
            "persisted_count": len(entries),
            "persisted_bytes": total_bytes,
            "skipped_count": len(skipped),
            "skipped": skipped,
        }

    @classmethod
    def restore(
        cls,
        state: dict[str, Any],
        *,
        offline_seconds: float = 0.0,
    ) -> LruTtlCache:
        if not isinstance(state, dict):
            raise ValueError("cache snapshot must be an object")
        cache = cls(state.get("max_entries"), state.get("ttl_seconds"))
        entries = state.get("entries")
        if not isinstance(entries, list):
            raise ValueError("cache snapshot entries must be an array")
        now = monotonic()
        for item in entries:
            if not isinstance(item, dict):
                raise ValueError("cache snapshot entry must be an object")
            key = item.get("key")
            value = item.get("value")
            remaining = item.get("remaining_ttl_seconds")
            if not isinstance(key, str) or not key or not isinstance(value, dict):
                raise ValueError("cache snapshot entry has invalid key or value")
            if isinstance(remaining, bool) or not isinstance(remaining, (int, float)):
                raise ValueError("cache snapshot entry has invalid remaining TTL")
            effective_remaining = float(remaining) - max(0.0, offline_seconds)
            if effective_remaining <= 0:
                continue
            cache._entries[key] = _CacheEntry(
                value=copy.deepcopy(value),
                expires_at=now + effective_remaining,
                persistable=True,
                tool_name=item.get("tool_name"),
                tool_version=item.get("tool_version"),
            )
            cache._entries.move_to_end(key)
            while len(cache._entries) > cache.max_entries:
                cache._entries.popitem(last=False)
        return cache

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 3)
    weight = position - lower
    return round(ordered[lower] * (1.0 - weight) + ordered[upper] * weight, 3)


class ToolMetrics:
    """Accumulate execution counters and restorable latency records."""

    def __init__(self, records: list[dict[str, Any]] | None = None) -> None:
        self._records = copy.deepcopy(records or [])
        self._lock = threading.RLock()

    def record(
        self,
        *,
        name: str,
        status: str,
        latency_ms: float,
        cache_hit: bool,
        attempts: int,
    ) -> None:
        with self._lock:
            self._records.append(
                {
                    "name": name,
                    "status": status,
                    "latency_ms": float(latency_ms),
                    "cache_hit": bool(cache_hit),
                    "attempts": int(attempts),
                }
            )

    @staticmethod
    def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(records)
        successes = sum(record["status"] == "success" for record in records)
        failures = total - successes
        cache_hits = sum(record["cache_hit"] for record in records)
        retry_count = sum(max(0, record["attempts"] - 1) for record in records)
        latencies = [record["latency_ms"] for record in records]
        return {
            "total_calls": total,
            "successes": successes,
            "failures": failures,
            "failure_rate": round(failures / total, 6) if total else 0.0,
            "cache_hits": cache_hits,
            "cache_hit_rate": round(cache_hits / total, 6) if total else 0.0,
            "retry_count": retry_count,
            "latency_ms": {
                "mean": round(sum(latencies) / total, 3) if total else 0.0,
                "p50": _percentile(latencies, 0.50),
                "p95": _percentile(latencies, 0.95),
            },
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            records = copy.deepcopy(self._records)
        names = sorted({record["name"] for record in records})
        return {
            **self._aggregate(records),
            "by_tool": {
                name: self._aggregate([record for record in records if record["name"] == name])
                for name in names
            },
        }

    def export_state(self) -> dict[str, Any]:
        with self._lock:
            return {"records": copy.deepcopy(self._records)}

    @classmethod
    def restore(cls, state: dict[str, Any]) -> ToolMetrics:
        if not isinstance(state, dict) or not isinstance(state.get("records"), list):
            raise ValueError("metrics snapshot must contain a records array")
        records = state["records"]
        required = {"name", "status", "latency_ms", "cache_hit", "attempts"}
        if any(not isinstance(record, dict) or not required.issubset(record) for record in records):
            raise ValueError("metrics snapshot contains an invalid record")
        return cls(records)


class ToolExecutionContext:
    """Reusable conversation-scoped B3 state with versioned persistence."""

    def __init__(
        self,
        conversation_id: str = "default",
        *,
        cache_max_entries: int = 128,
        cache_ttl_seconds: float = 300.0,
    ) -> None:
        if not isinstance(conversation_id, str) or not conversation_id:
            raise ValueError("conversation_id must be a non-empty string")
        self.conversation_id = conversation_id
        self.cache = LruTtlCache(cache_max_entries, cache_ttl_seconds)
        self.metrics = ToolMetrics()
        self._identity: dict[str, Any] | None = None
        self._batches: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()

    @property
    def identity(self) -> dict[str, Any] | None:
        with self._lock:
            return copy.deepcopy(self._identity)

    def bind_identity(
        self,
        *,
        toolset: str,
        schema_mode: str,
        config_fingerprint: str,
        tool_versions: dict[str, str],
    ) -> None:
        identity = {
            "conversation_id": self.conversation_id,
            "toolset": toolset,
            "schema_mode": schema_mode,
            "config_fingerprint": config_fingerprint,
            "tool_versions": dict(sorted(tool_versions.items())),
        }
        with self._lock:
            if self._identity is None:
                self._identity = identity
            elif self._identity != identity:
                raise ValueError("execution context identity does not match this B3 invocation")

    def begin_batch(self, batch_id: str) -> list[dict[str, Any]] | None:
        if not isinstance(batch_id, str) or not batch_id:
            raise ValueError("batch_id must be a non-empty string")
        with self._lock:
            existing = self._batches.get(batch_id)
            if existing is None:
                self._batches[batch_id] = {"status": "running"}
                return None
            if existing.get("status") == "running":
                raise ValueError(f"batch is already running: {batch_id}")
            messages = existing.get("tool_messages")
            if messages is None:
                raise ValueError(f"completed batch cannot be replayed from restored metadata: {batch_id}")
            return copy.deepcopy(messages)

    def complete_batch(
        self,
        batch_id: str,
        report: dict[str, Any],
        tool_messages: list[dict[str, Any]],
    ) -> None:
        with self._lock:
            existing = self._batches.get(batch_id)
            if not existing or existing.get("status") != "running":
                raise ValueError(f"batch is not running: {batch_id}")
            self._batches[batch_id] = {
                "status": "completed",
                "report": copy.deepcopy(report),
                "tool_messages": copy.deepcopy(tool_messages),
            }

    def get_batch_report(self, batch_id: str) -> dict[str, Any]:
        with self._lock:
            batch = self._batches.get(batch_id)
            if not batch or batch.get("status") != "completed":
                raise KeyError(f"completed batch report does not exist: {batch_id}")
            return copy.deepcopy(batch["report"])

    def snapshot(
        self,
        *,
        persist_cache: bool = True,
        max_cache_entry_bytes: int = _DEFAULT_ENTRY_LIMIT,
        max_cache_total_bytes: int = _DEFAULT_TOTAL_LIMIT,
    ) -> dict[str, Any]:
        with self._lock:
            if any(batch.get("status") == "running" for batch in self._batches.values()):
                raise RuntimeError("cannot snapshot while a tool batch is running")
            batches = {
                batch_id: {
                    "status": "completed",
                    "report": copy.deepcopy(batch["report"]),
                }
                for batch_id, batch in self._batches.items()
            }
            identity = copy.deepcopy(self._identity)
        payload = {
            "format_version": _SNAPSHOT_VERSION,
            "saved_at_epoch_seconds": time.time(),
            "conversation_id": self.conversation_id,
            "identity": identity,
            "cache": self.cache.snapshot(
                persist_cache=persist_cache,
                max_entry_bytes=max_cache_entry_bytes,
                max_total_bytes=max_cache_total_bytes,
            ),
            "metrics": self.metrics.export_state(),
            "completed_batches": batches,
        }
        return {**payload, "integrity": {"sha256": _snapshot_digest(payload)}}

    @classmethod
    def restore(
        cls,
        snapshot: dict[str, Any],
        *,
        expected_identity: dict[str, Any] | None = None,
        now_epoch_seconds: float | None = None,
    ) -> ToolExecutionContext:
        if not isinstance(snapshot, dict):
            raise ValueError("tool execution context snapshot must be an object")
        integrity = snapshot.get("integrity")
        payload = {key: copy.deepcopy(value) for key, value in snapshot.items() if key != "integrity"}
        if not isinstance(integrity, dict) or integrity.get("sha256") != _snapshot_digest(payload):
            raise ValueError("tool execution context snapshot integrity check failed")
        if payload.get("format_version") != _SNAPSHOT_VERSION:
            raise ValueError(f"unsupported tool execution context snapshot version: {payload.get('format_version')}")
        conversation_id = payload.get("conversation_id")
        identity = payload.get("identity")
        if identity is not None and not isinstance(identity, dict):
            raise ValueError("tool execution context snapshot identity must be an object or null")
        if identity is not None and identity.get("conversation_id") != conversation_id:
            raise ValueError("tool execution context snapshot conversation identity is inconsistent")
        if expected_identity is not None and identity != expected_identity:
            raise ValueError("tool execution context snapshot identity mismatch")
        saved_at = payload.get("saved_at_epoch_seconds")
        if isinstance(saved_at, bool) or not isinstance(saved_at, (int, float)):
            raise ValueError("tool execution context snapshot has invalid save time")
        now_epoch = time.time() if now_epoch_seconds is None else now_epoch_seconds
        if isinstance(now_epoch, bool) or not isinstance(now_epoch, (int, float)):
            raise ValueError("now_epoch_seconds must be numeric")
        offline_seconds = max(0.0, float(now_epoch) - float(saved_at))
        cache = LruTtlCache.restore(payload.get("cache"), offline_seconds=offline_seconds)
        context = cls(
            conversation_id,
            cache_max_entries=cache.max_entries,
            cache_ttl_seconds=cache.ttl_seconds,
        )
        context.cache = cache
        context.metrics = ToolMetrics.restore(payload.get("metrics"))
        completed = payload.get("completed_batches")
        if not isinstance(completed, dict):
            raise ValueError("tool execution context snapshot completed_batches must be an object")
        for batch_id, batch in completed.items():
            if (
                not isinstance(batch_id, str)
                or not isinstance(batch, dict)
                or batch.get("status") != "completed"
                or not isinstance(batch.get("report"), dict)
            ):
                raise ValueError("tool execution context snapshot contains an invalid batch")
        context._identity = copy.deepcopy(identity)
        context._batches = copy.deepcopy(completed)
        return context


def is_cache_miss(value: object) -> bool:
    return value is _CACHE_MISS
