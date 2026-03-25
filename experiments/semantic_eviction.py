"""
Experiment 2: Semantic Eviction vs LRU

Simulates a cache under pressure with mixed context types:
  - Static entries (system prompts, tool definitions)
  - Reasoning entries (chain-of-thought)
  - Ephemeral entries (one-shot queries)

Compares:
  A) LRU eviction (baseline — evict oldest)
  B) Semantic eviction (ours — evict by correctness × priority)

Metric: after N requests under memory pressure, what is the
correctness score of surviving entries?

Produces: reports/semantic_eviction.png
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from app.cache import AdaptiveKVCache
from app.memory_estimator import estimator_from_gpt2, Precision
from app.compression import compress_kv
from app.model import encode_to_kv, get_model_and_tokenizer
from app.semantic_tagger import CONTEXT_POLICIES, ContextType


# Simulate mixed workload
WORKLOAD = [
    ("You are a helpful assistant. Use the following tools: search, calculator, code_exec.", "static"),
    ("Tool definition: search(query: str) -> list[str]. Returns top 10 results.", "static"),
    ("Let me think about this step by step. First I need to understand the problem.", "reasoning"),
    ("What is the capital of France?", "ephemeral"),
    ("Step 1: parse the input. Step 2: validate. Step 3: transform.", "reasoning"),
    ("Quick question: what's 2+2?", "ephemeral"),
    ("The previous result showed that the algorithm converges in O(n log n).", "checkpoint"),
    ("I wonder if this approach works. Let me reason through the edge cases.", "reasoning"),
    ("hey what time is it", "ephemeral"),
    ("Given the analysis above, the recommended action is to proceed with Plan B.", "checkpoint"),
    ("Tool definition: calculator(expr: str) -> float. Evaluates mathematical expressions.", "static"),
    ("random one-off query about weather", "ephemeral"),
]


def run_lru_cache(entries_data: list, max_entries: int = 6) -> dict:
    """Simulate pure LRU: evict oldest on overflow."""
    from collections import OrderedDict
    store = OrderedDict()
    evicted_types = []

    for key, data in entries_data:
        if len(store) >= max_entries:
            # LRU: remove oldest
            oldest_key, oldest_entry = next(iter(store.items()))
            evicted_types.append(oldest_entry["type"])
            del store[oldest_key]
        store[key] = data
        store.move_to_end(key)

    surviving = list(store.values())
    return {
        "surviving": surviving,
        "evicted_types": evicted_types,
        "avg_correctness": np.mean([e["correctness"] for e in surviving]),
        "static_survived": sum(1 for e in surviving if e["type"] == "static"),
        "ephemeral_survived": sum(1 for e in surviving if e["type"] == "ephemeral"),
    }


def run_semantic_cache(entries_data: list, max_entries: int = 6) -> dict:
    """Semantic eviction: evict lowest correctness × priority."""
    store = {}
    evicted_types = []

    for key, data in entries_data:
        if len(store) >= max_entries:
            # Semantic: evict lowest score (never evict static)
            candidates = [(k, v) for k, v in store.items() if v["type"] != "static"]
            if not candidates:
                candidates = list(store.items())
            victim_key = min(candidates, key=lambda x: x[1]["eviction_score"])[0]
            evicted_types.append(store[victim_key]["type"])
            del store[victim_key]
        store[key] = data

    surviving = list(store.values())
    return {
        "surviving": surviving,
        "evicted_types": evicted_types,
        "avg_correctness": np.mean([e["correctness"] for e in surviving]),
        "static_survived": sum(1 for e in surviving if e["type"] == "static"),
        "ephemeral_survived": sum(1 for e in surviving if e["type"] == "ephemeral"),
    }


def run():
    os.makedirs("reports", exist_ok=True)
    print("Loading model for semantic eviction experiment...")
    get_model_and_tokenizer()

    # Build entry data with real correctness scores
    entries_data = []
    print(f"Encoding {len(WORKLOAD)} prompts...")
    for i, (prompt, ctx_type) in enumerate(WORKLOAD):
        print(f"  [{i+1}/{len(WORKLOAD)}] [{ctx_type}] {prompt[:50]}...")
        policy = CONTEXT_POLICIES[ContextType(ctx_type)]
        encoded = encode_to_kv(prompt)
        compression = compress_kv(encoded["kv_tensors"], Precision.INT8)
        correctness = max(0.0, 1.0 - compression.quantization_error * 10)
        eviction_score = correctness * 0.5 + (policy.eviction_priority / 100.0) * 0.5
        key = f"entry_{i}"
        entries_data.append((key, {
            "type": ctx_type,
            "correctness": correctness,
            "eviction_score": eviction_score,
            "priority": policy.eviction_priority,
            "prompt": prompt[:40],
        }))

    # Run both strategies
    MAX_ENTRIES = 7
    lru_result = run_lru_cache(entries_data, MAX_ENTRIES)
    sem_result = run_semantic_cache(entries_data, MAX_ENTRIES)

    # ── Plot ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Semantic Eviction vs LRU\nMixed Workload: Static + Reasoning + Ephemeral + Checkpoint",
                 fontsize=12, fontweight="bold")

    colors = {"static": "#4A90D9", "checkpoint": "#6DBF67", "reasoning": "#E8A838", "ephemeral": "#E05252"}

    # 1. Average correctness of surviving entries
    ax = axes[0]
    strategies = ["LRU", "Semantic\n(Ours)"]
    avgs = [lru_result["avg_correctness"], sem_result["avg_correctness"]]
    bars = ax.bar(strategies, avgs, color=["#AAAAAA", "#4A90D9"], alpha=0.85, edgecolor="white", width=0.5)
    ax.set_title("Avg Correctness Score\nof Surviving Entries", fontsize=10)
    ax.set_ylabel("Correctness Score (higher = better)")
    ax.set_ylim(0, 1.15)
    for bar, val in zip(bars, avgs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.set_facecolor("#F8F8F8")
    improvement = ((avgs[1] - avgs[0]) / avgs[0] * 100) if avgs[0] > 0 else 0
    ax.text(0.5, 0.95, f"+{improvement:.1f}% improvement", transform=ax.transAxes,
            ha="center", fontsize=9, color="#2E7D32",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#E8F5E9", alpha=0.8))

    # 2. What types got evicted?
    ax = axes[1]
    all_types = ["static", "reasoning", "ephemeral", "checkpoint"]
    lru_evicted = {t: lru_result["evicted_types"].count(t) for t in all_types}
    sem_evicted = {t: sem_result["evicted_types"].count(t) for t in all_types}
    x = np.arange(len(all_types))
    w = 0.35
    ax.bar(x - w/2, [lru_evicted[t] for t in all_types], w, label="LRU",
           color="#AAAAAA", alpha=0.85, edgecolor="white")
    ax.bar(x + w/2, [sem_evicted[t] for t in all_types], w, label="Semantic",
           color=[colors[t] for t in all_types], alpha=0.85, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(all_types, fontsize=9)
    ax.set_title("Eviction Counts by Type\n(LRU vs Semantic)", fontsize=10)
    ax.set_ylabel("Entries Evicted")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_facecolor("#F8F8F8")

    # 3. Surviving entry composition
    ax = axes[2]
    def count_types(surviving):
        counts = {t: 0 for t in all_types}
        for e in surviving:
            counts[e["type"]] += 1
        return counts

    lru_counts = count_types(lru_result["surviving"])
    sem_counts = count_types(sem_result["surviving"])

    x = np.arange(len(all_types))
    ax.bar(x - w/2, [lru_counts[t] for t in all_types], w, label="LRU",
           color="#AAAAAA", alpha=0.85, edgecolor="white")
    ax.bar(x + w/2, [sem_counts[t] for t in all_types], w, label="Semantic",
           color=[colors[t] for t in all_types], alpha=0.85, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(all_types, fontsize=9)
    ax.set_title("Surviving Entry Types\n(after cache fills up)", fontsize=10)
    ax.set_ylabel("Entries Surviving")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_facecolor("#F8F8F8")

    plt.tight_layout()
    out_path = "reports/semantic_eviction.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out_path}")

    print("\n── Results ──────────────────────────────────────────")
    print(f"LRU avg correctness:      {lru_result['avg_correctness']:.4f}")
    print(f"Semantic avg correctness: {sem_result['avg_correctness']:.4f}")
    print(f"Improvement:              +{improvement:.1f}%")
    print(f"\nLRU evicted static entries:      {lru_evicted['static']}")
    print(f"Semantic evicted static entries: {sem_evicted['static']}")


if __name__ == "__main__":
    run()
