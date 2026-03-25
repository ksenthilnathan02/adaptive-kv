"""
Correctness-Aware Cache Controller (Agentic Control Loop)

The controller is the intelligence layer. It runs on every request and:
  1. OBSERVES: checks memory pressure, drift signals, error rates
  2. DECIDES: should we serve from cache, partially recompute, or fully recompute?
  3. ACTS: updates thresholds, triggers eviction, adjusts precision policy

This is the key innovation: thresholds are not static.
The controller adapts them based on observed correctness over time.

Key departure from llm-d (which is cluster-scale):
We implement this at single-node level, demonstrating the same
feedback-loop principle at a scale you can actually run and benchmark.
"""

import time
from dataclasses import dataclass, field
from collections import deque
from typing import Optional

from app.cache import AdaptiveKVCache, CacheEntry
from app.memory_estimator import KVCacheMemoryEstimator, Precision


class Decision:
    SERVE_FROM_CACHE = "serve_from_cache"
    PARTIAL_RECOMPUTE = "partial_recompute"   # refresh top layers only (future)
    FULL_RECOMPUTE    = "full_recompute"


@dataclass
class ControllerState:
    # Adaptive thresholds (start conservative, relax as system proves itself)
    correctness_threshold: float = 0.5    # below this → force recompute
    drift_threshold: float = 0.15         # above this → update correctness score
    memory_pressure_threshold: float = 0.80  # above this → tighten everything

    # Rolling error rate (last N decisions)
    recent_decisions: deque = field(default_factory=lambda: deque(maxlen=50))
    recent_errors: deque = field(default_factory=lambda: deque(maxlen=50))

    # Adaptation counters
    total_adaptations: int = 0
    last_adaptation_at: float = field(default_factory=time.time)

    @property
    def recent_error_rate(self) -> float:
        if not self.recent_errors:
            return 0.0
        return sum(self.recent_errors) / len(self.recent_errors)

    @property
    def cache_serve_rate(self) -> float:
        if not self.recent_decisions:
            return 0.0
        return sum(1 for d in self.recent_decisions if d == Decision.SERVE_FROM_CACHE) / len(self.recent_decisions)


@dataclass
class ControllerOutput:
    decision: str
    reason: str
    cache_entry: Optional[CacheEntry]
    correctness_score: Optional[float]
    drift: Optional[float]
    memory_utilization: float
    thresholds: dict
    latency_ms: float


class CacheController:
    """
    The Observe → Decide → Act loop.

    Observe:
      - Memory estimator utilization
      - Cache entry correctness score
      - Input drift (distance from cached KV to fresh KV)

    Decide:
      - SERVE_FROM_CACHE: entry is correct enough, memory is fine
      - FULL_RECOMPUTE: entry is stale or memory pressure too high

    Act (adapt thresholds):
      - If error rate rising → tighten correctness_threshold
      - If error rate stable and low → relax threshold (serve more from cache)
      - If memory pressure high → tighten globally, downgrade precision
    """

    def __init__(
        self,
        cache: AdaptiveKVCache,
        memory_estimator: KVCacheMemoryEstimator,
    ):
        self.cache = cache
        self.memory_estimator = memory_estimator
        self.state = ControllerState()
        self._decision_log: list[dict] = []

    def decide(
        self,
        cache_key: str,
        fresh_kv_tensors: Optional[list] = None,
        cached_kv_tensors: Optional[list] = None,
    ) -> ControllerOutput:
        """
        Main decision point. Called on every request after cache lookup.

        Args:
            cache_key: the lookup key
            fresh_kv_tensors: just-computed KV (available on cache miss, or sampled on hit)
            cached_kv_tensors: decompressed KV from cache entry (if hit)
        """
        t0 = time.perf_counter()
        mem_stats = self.memory_estimator.stats()
        mem_util = mem_stats["used_bytes"] / max(mem_stats["max_budget_bytes"], 1)

        entry = self.cache.get(cache_key)

        # ── CACHE MISS ────────────────────────────────────────────────────
        if entry is None:
            decision = Decision.FULL_RECOMPUTE
            reason = "cache_miss"
            self.state.recent_decisions.append(decision)
            out = ControllerOutput(
                decision=decision, reason=reason,
                cache_entry=None, correctness_score=None, drift=None,
                memory_utilization=mem_util,
                thresholds=self._threshold_snapshot(),
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
            self._log(out)
            return out

        # ── CACHE HIT — evaluate correctness ─────────────────────────────
        drift = None
        if fresh_kv_tensors is not None and cached_kv_tensors is not None:
            from app.model import compute_kv_divergence
            drift = compute_kv_divergence(fresh_kv_tensors, cached_kv_tensors)
            self.cache.update_correctness(cache_key, drift)
            # Re-fetch updated entry
            entry = self.cache._store.get(cache_key)

        correctness = entry.correctness_score if entry else 0.0

        # ── MEMORY PRESSURE override ──────────────────────────────────────
        if mem_util > self.state.memory_pressure_threshold:
            # Under pressure: only serve high-correctness static entries
            if correctness < 0.8 or entry.context_policy.eviction_priority < 75:
                decision = Decision.FULL_RECOMPUTE
                reason = f"memory_pressure_{mem_util:.2f}"
                self.state.recent_errors.append(0)
                self.state.recent_decisions.append(decision)
                out = ControllerOutput(
                    decision=decision, reason=reason,
                    cache_entry=None, correctness_score=correctness, drift=drift,
                    memory_utilization=mem_util,
                    thresholds=self._threshold_snapshot(),
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )
                self._log(out)
                return out

        # ── CORRECTNESS GATE ──────────────────────────────────────────────
        if correctness < self.state.correctness_threshold:
            decision = Decision.FULL_RECOMPUTE
            reason = f"low_correctness_{correctness:.3f}"
            self.state.recent_errors.append(1)
        else:
            decision = Decision.SERVE_FROM_CACHE
            reason = f"correctness_ok_{correctness:.3f}"
            self.state.recent_errors.append(0)

        self.state.recent_decisions.append(decision)

        # ── ADAPT THRESHOLDS ──────────────────────────────────────────────
        self._maybe_adapt()

        out = ControllerOutput(
            decision=decision, reason=reason,
            cache_entry=entry if decision == Decision.SERVE_FROM_CACHE else None,
            correctness_score=correctness,
            drift=drift,
            memory_utilization=mem_util,
            thresholds=self._threshold_snapshot(),
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
        self._log(out)
        return out

    def _maybe_adapt(self):
        """
        Self-tuning: adjust thresholds based on recent error rate.
        Runs after every decision once we have enough data.
        """
        if len(self.state.recent_errors) < 10:
            return
        if time.time() - self.state.last_adaptation_at < 5.0:
            return  # don't adapt more than once per 5s

        error_rate = self.state.recent_error_rate

        if error_rate > 0.3:
            # Errors rising → tighten: require higher correctness to serve from cache
            self.state.correctness_threshold = min(0.85, self.state.correctness_threshold + 0.05)
            self.state.total_adaptations += 1

        elif error_rate < 0.05 and self.state.cache_serve_rate < 0.6:
            # System is stable and we're recomputing too much → relax
            self.state.correctness_threshold = max(0.3, self.state.correctness_threshold - 0.03)
            self.state.total_adaptations += 1

        self.state.last_adaptation_at = time.time()

    def _threshold_snapshot(self) -> dict:
        return {
            "correctness_threshold": round(self.state.correctness_threshold, 3),
            "drift_threshold": round(self.state.drift_threshold, 3),
            "memory_pressure_threshold": round(self.state.memory_pressure_threshold, 3),
            "recent_error_rate": round(self.state.recent_error_rate, 3),
            "cache_serve_rate": round(self.state.cache_serve_rate, 3),
            "total_adaptations": self.state.total_adaptations,
        }

    def _log(self, out: ControllerOutput):
        self._decision_log.append({
            "ts": time.time(),
            "decision": out.decision,
            "reason": out.reason,
            "correctness": out.correctness_score,
            "drift": out.drift,
            "mem_util": round(out.memory_utilization, 3),
        })
        if len(self._decision_log) > 1000:
            self._decision_log = self._decision_log[-500:]

    def controller_stats(self) -> dict:
        return {
            "state": self._threshold_snapshot(),
            "recent_decisions_sample": self._decision_log[-5:],
        }
