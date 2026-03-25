"""
Adaptive KV Cache

The heart of adaptive-kv-lab. Each entry carries:
  - Compressed KV tensors (at recommended precision)
  - Correctness score (1.0 = fresh, 0.0 = stale)
  - Semantic type + policy (from semantic tagger)
  - Memory footprint (tracked by estimator)

Eviction is driven by correctness score × eviction_priority,
not just recency. This is the key departure from LRU/TTL.

Inspired by:
  - llm-d PE-IV: Context-Aware KV-Cache Policies
  - llm-d PE-III: Semantic KV-Cache (typed entries)
"""

import time
import hashlib
from dataclasses import dataclass, field
from typing import Optional
from collections import OrderedDict

from app.memory_estimator import Precision
from app.compression import QuantizedKV, CompressionResult
from app.semantic_tagger import ContextPolicy, ContextType


@dataclass
class CacheEntry:
    key: str
    compressed_kv: list[QuantizedKV]
    context_policy: ContextPolicy
    precision: Precision
    seq_len: int
    memory_bytes: int

    # Correctness tracking
    correctness_score: float = 1.0       # starts fresh
    quantization_error: float = 0.0      # from compression
    input_drift: float = 0.0             # cosine dist from original input KV
    hit_count: int = 0

    # Timing
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)

    @property
    def age_seconds(self) -> float:
        return time.time() - self.created_at

    @property
    def is_expired(self) -> bool:
        ttl = self.context_policy.ttl_seconds
        if ttl is None:
            return False
        return self.age_seconds > ttl

    @property
    def eviction_score(self) -> float:
        """
        Lower = evict first.
        Combines correctness, semantic priority, and recency.
        """
        if self.context_policy.context_type == ContextType.STATIC:
            return float("inf")  # never evict static
        recency = 1.0 / (1.0 + (time.time() - self.last_accessed))
        return (
            self.correctness_score * 0.5
            + (self.context_policy.eviction_priority / 100.0) * 0.3
            + recency * 0.2
        )

    def touch(self):
        self.last_accessed = time.time()
        self.hit_count += 1

    def to_dict(self) -> dict:
        return {
            "key": self.key[:16] + "...",
            "context_type": self.context_policy.context_type.value,
            "precision": self.precision.value,
            "seq_len": self.seq_len,
            "memory_bytes": self.memory_bytes,
            "correctness_score": round(self.correctness_score, 4),
            "quantization_error": round(self.quantization_error, 6),
            "input_drift": round(self.input_drift, 6),
            "hit_count": self.hit_count,
            "age_seconds": round(self.age_seconds, 2),
            "is_expired": self.is_expired,
            "eviction_score": round(self.eviction_score, 4),
        }


class AdaptiveKVCache:
    """
    Correctness-scored, semantically-typed, precision-adaptive KV cache.

    Unlike LRU: eviction is based on correctness score × semantic priority.
    Unlike TTL: expiry is per context type, not global.
    Unlike static precision: each entry is stored at the precision the
      memory estimator recommended at allocation time.
    """

    def __init__(self, max_entries: int = 100):
        self.max_entries = max_entries
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()

        # Stats
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    @staticmethod
    def make_key(text: str) -> str:
        """Prefix-aware cache key: hash of first 128 chars (the shared context)."""
        prefix = text[:128]
        return hashlib.sha256(prefix.encode()).hexdigest()

    def get(self, key: str) -> Optional[CacheEntry]:
        """Look up a cache entry. Returns None on miss or expiry."""
        entry = self._store.get(key)

        if entry is None:
            self._misses += 1
            return None

        if entry.is_expired:
            self._expirations += 1
            self._misses += 1
            del self._store[key]
            return None

        # Correctness gate: if score too low, treat as miss
        if entry.correctness_score < 0.3:
            self._misses += 1
            del self._store[key]
            return None

        entry.touch()
        self._store.move_to_end(key)
        self._hits += 1
        return entry

    def put(
        self,
        key: str,
        compression_result: CompressionResult,
        context_policy: ContextPolicy,
        seq_len: int,
        memory_bytes: int,
    ) -> CacheEntry:
        """Store a new cache entry, evicting if necessary."""
        self._maybe_evict()

        entry = CacheEntry(
            key=key,
            compressed_kv=compression_result.quantized_layers,
            context_policy=context_policy,
            precision=compression_result.precision,
            seq_len=seq_len,
            memory_bytes=memory_bytes,
            correctness_score=max(0.0, 1.0 - compression_result.quantization_error * 10),
            quantization_error=compression_result.quantization_error,
        )

        self._store[key] = entry
        self._store.move_to_end(key)
        return entry

    def update_correctness(self, key: str, input_drift: float):
        """
        Called by the controller after measuring drift on a cache hit.
        Updates the correctness score for future decisions.
        """
        entry = self._store.get(key)
        if entry is None:
            return

        # Correctness decays with drift + quantization error
        raw = 1.0 - (input_drift * 0.7 + entry.quantization_error * 0.3)
        entry.correctness_score = max(0.0, min(1.0, raw))
        entry.input_drift = input_drift

    def _maybe_evict(self):
        """Evict lowest-scored entry if at capacity."""
        # First remove expired
        expired = [k for k, e in self._store.items() if e.is_expired]
        for k in expired:
            del self._store[k]
            self._expirations += 1

        if len(self._store) < self.max_entries:
            return

        # Evict entry with lowest eviction_score (excluding STATIC)
        candidates = [
            (k, e.eviction_score)
            for k, e in self._store.items()
            if e.context_policy.context_type != ContextType.STATIC
        ]
        if not candidates:
            # Nothing safe to evict — evict oldest non-static by creation time
            candidates = [(k, e.created_at) for k, e in self._store.items()]

        victim_key = min(candidates, key=lambda x: x[1])[0]
        del self._store[victim_key]
        self._evictions += 1

    def stats(self) -> dict:
        total = self._hits + self._misses
        type_counts = {}
        for e in self._store.values():
            t = e.context_policy.context_type.value
            type_counts[t] = type_counts.get(t, 0) + 1

        return {
            "entries": len(self._store),
            "max_entries": self.max_entries,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 4) if total > 0 else 0.0,
            "evictions": self._evictions,
            "expirations": self._expirations,
            "entries_by_type": type_counts,
            "avg_correctness": round(
                sum(e.correctness_score for e in self._store.values()) / len(self._store), 4
            ) if self._store else 0.0,
        }

    def list_entries(self) -> list[dict]:
        return [e.to_dict() for e in self._store.values()]
