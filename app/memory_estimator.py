"""
KV Cache Memory Estimator — upgraded from naive estimator.

Improvements over original:
  - Precision-aware (FP32 / INT8 / INT4)
  - GQA support (num_kv_heads != num_attention_heads)
  - Budget tracking: tells you if you can afford to cache at given precision
  - Returns recommended precision based on available budget

Used by the cache controller BEFORE allocating any entry.
Inspired by: llm-d Proactive State Management (PE-II)
"""

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Precision(str, Enum):
    FP32 = "fp32"
    FP16 = "fp16"
    INT8 = "int8"
    INT4 = "int4"


PRECISION_BYTES = {
    Precision.FP32: 4,
    Precision.FP16: 2,
    Precision.INT8: 1,
    Precision.INT4: 0.5,
}


@dataclass
class MemoryEstimate:
    bytes_fp32: int
    bytes_fp16: int
    bytes_int8: int
    bytes_int4: int
    seq_len: int
    num_layers: int
    recommended_precision: Precision
    can_cache: bool
    budget_remaining_bytes: int

    def human_readable(self, precision: Precision) -> str:
        b = {
            Precision.FP32: self.bytes_fp32,
            Precision.FP16: self.bytes_fp16,
            Precision.INT8: self.bytes_int8,
            Precision.INT4: self.bytes_int4,
        }[precision]
        return _human_readable_bytes(b)

    def to_dict(self) -> dict:
        return {
            "seq_len": self.seq_len,
            "num_layers": self.num_layers,
            "bytes": {
                "fp32": self.bytes_fp32,
                "fp16": self.bytes_fp16,
                "int8": self.bytes_int8,
                "int4": self.bytes_int4,
            },
            "human_readable": {
                "fp32": self.human_readable(Precision.FP32),
                "fp16": self.human_readable(Precision.FP16),
                "int8": self.human_readable(Precision.INT8),
                "int4": self.human_readable(Precision.INT4),
            },
            "recommended_precision": self.recommended_precision.value,
            "can_cache": self.can_cache,
            "budget_remaining_bytes": self.budget_remaining_bytes,
        }


class KVCacheMemoryEstimator:
    """
    Tracks total KV cache memory budget and estimates cost per entry.
    Call estimate() before caching to decide whether and at what precision to store.
    """

    def __init__(
        self,
        num_layers: int,
        num_attention_heads: int,
        hidden_size: int,
        num_kv_heads: Optional[int] = None,
        max_budget_bytes: int = 512 * 1024 * 1024,  # 512 MB default
    ):
        self.num_layers = num_layers
        self.num_attention_heads = num_attention_heads
        self.hidden_size = hidden_size
        self.num_kv_heads = num_kv_heads or num_attention_heads
        self.head_dim = hidden_size // num_attention_heads
        self.max_budget_bytes = max_budget_bytes
        self._used_bytes = 0

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    @property
    def available_bytes(self) -> int:
        return max(0, self.max_budget_bytes - self._used_bytes)

    @property
    def utilization(self) -> float:
        return self._used_bytes / self.max_budget_bytes if self.max_budget_bytes > 0 else 0.0

    def estimate(self, seq_len: int) -> MemoryEstimate:
        """
        Estimate memory cost for one cache entry at this seq_len.
        Returns recommended precision based on current budget pressure.
        """
        # per-token cost for K and V (2 matrices)
        per_token_elements = self.num_kv_heads * self.head_dim * 2

        def _bytes_for_precision(p: Precision) -> int:
            return math.ceil(seq_len * self.num_layers * per_token_elements * PRECISION_BYTES[p])

        b_fp32 = _bytes_for_precision(Precision.FP32)
        b_fp16 = _bytes_for_precision(Precision.FP16)
        b_int8 = _bytes_for_precision(Precision.INT8)
        b_int4 = _bytes_for_precision(Precision.INT4)

        # Decide recommended precision based on budget pressure
        available = self.available_bytes
        utilization = self.utilization

        if utilization < 0.5 and available >= b_fp16:
            recommended = Precision.FP16
        elif utilization < 0.75 and available >= b_int8:
            recommended = Precision.INT8
        elif available >= b_int4:
            recommended = Precision.INT4
        else:
            recommended = Precision.INT4  # best effort

        can_cache = available >= _bytes_for_precision(recommended)

        return MemoryEstimate(
            bytes_fp32=b_fp32,
            bytes_fp16=b_fp16,
            bytes_int8=b_int8,
            bytes_int4=b_int4,
            seq_len=seq_len,
            num_layers=self.num_layers,
            recommended_precision=recommended,
            can_cache=can_cache,
            budget_remaining_bytes=available,
        )

    def allocate(self, seq_len: int, precision: Precision) -> int:
        """Register a cache allocation. Returns bytes allocated."""
        per_token_elements = self.num_kv_heads * self.head_dim * 2
        allocated = math.ceil(seq_len * self.num_layers * per_token_elements * PRECISION_BYTES[precision])
        self._used_bytes += allocated
        return allocated

    def free(self, seq_len: int, precision: Precision):
        """Unregister a cache entry (on eviction)."""
        per_token_elements = self.num_kv_heads * self.head_dim * 2
        freed = math.ceil(seq_len * self.num_layers * per_token_elements * PRECISION_BYTES[precision])
        self._used_bytes = max(0, self._used_bytes - freed)

    def stats(self) -> dict:
        return {
            "max_budget_bytes": self.max_budget_bytes,
            "used_bytes": self._used_bytes,
            "available_bytes": self.available_bytes,
            "utilization_pct": round(self.utilization * 100, 2),
        }


def _human_readable_bytes(n: float) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PB"


# ---------------------------------------------------------------------------
# Convenience: build estimator from GPT-2 config
# ---------------------------------------------------------------------------

def estimator_from_gpt2() -> KVCacheMemoryEstimator:
    """GPT-2 small: 12 layers, 12 heads, 768 hidden."""
    return KVCacheMemoryEstimator(
        num_layers=12,
        num_attention_heads=12,
        hidden_size=768,
        num_kv_heads=12,
        max_budget_bytes=256 * 1024 * 1024,  # 256 MB for demo
    )
