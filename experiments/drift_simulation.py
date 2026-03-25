"""
Experiment 3: Drift Simulation + Controller Adaptation

Simulates a multi-turn conversation where the context gradually drifts.
Shows how:
  - Correctness score decays as inputs drift from the cached state
  - The controller's threshold adapts based on observed error rate
  - At high drift: controller tightens threshold, forces recompute
  - At low drift: controller relaxes, serves more from cache

Produces: reports/drift_adaptation.png
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from app.model import encode_to_kv, compute_kv_divergence, get_model_and_tokenizer
from app.cache import AdaptiveKVCache
from app.memory_estimator import estimator_from_gpt2, Precision
from app.compression import compress_kv
from app.semantic_tagger import tag_context
from app.controller import CacheController, Decision


# Simulate a conversation that gradually drifts
# First N turns share a common prefix; subsequent turns diverge
BASE_CONTEXT = "You are a helpful assistant analyzing financial data. The dataset contains quarterly revenue figures."

TURNS = [
    "What is the total revenue for Q1?",
    "How does Q1 compare to Q2?",
    "What about Q3 performance?",
    "Can you summarize all quarters?",
    # Drift begins — topic shifts
    "Actually let's talk about employee headcount instead.",
    "What are the hiring trends for the engineering team?",
    "Compare engineering vs sales headcount growth.",
    "What is the projected headcount for next year?",
    # Full drift — completely different domain
    "Now let's analyze the marketing campaign performance.",
    "What was the click-through rate on the email campaign?",
    "Compare social media vs email ROI.",
    "Give me a final marketing summary.",
]


def run():
    os.makedirs("reports", exist_ok=True)
    print("Loading model...")
    get_model_and_tokenizer()

    cache = AdaptiveKVCache(max_entries=50)
    estimator = estimator_from_gpt2()
    ctrl = CacheController(cache, estimator)

    # Encode base context and store it
    print("Encoding base context...")
    base_encoded = encode_to_kv(BASE_CONTEXT)
    policy = tag_context(BASE_CONTEXT, seq_len=base_encoded["seq_len"])
    compression = compress_kv(base_encoded["kv_tensors"], Precision.FP16)
    base_key = AdaptiveKVCache.make_key(BASE_CONTEXT)
    estimator.allocate(base_encoded["seq_len"], Precision.FP16)
    cache.put(base_key, compression, policy, base_encoded["seq_len"], compression.memory_bytes_compressed)

    drift_scores = []
    correctness_scores = []
    decisions = []
    thresholds = []

    print(f"\nSimulating {len(TURNS)} conversation turns...")
    for i, turn in enumerate(TURNS):
        full_prompt = BASE_CONTEXT + "\n" + turn
        print(f"  Turn {i+1:2d}: {turn[:60]}...")

        # Encode fresh
        fresh_encoded = encode_to_kv(full_prompt)
        fresh_kv = fresh_encoded["kv_tensors"]

        # Get cached base KV
        from app.compression import decompress_kv as decomp
        entry = cache._store.get(base_key)
        if entry:
            cached_kv = decomp(entry.compressed_kv)
            # Measure drift between fresh full prompt KV and cached base KV
            drift = compute_kv_divergence(
                fresh_kv[:len(cached_kv)],
                cached_kv
            )
        else:
            drift = 1.0
            cached_kv = None

        # Controller decides
        ctrl_out = ctrl.decide(base_key, fresh_kv[:len(cached_kv)] if cached_kv else None, cached_kv)

        drift_scores.append(drift)
        correctness_scores.append(entry.correctness_score if entry else 0.0)
        decisions.append(ctrl_out.decision)
        thresholds.append(ctrl_out.thresholds["correctness_threshold"])

        print(f"           drift={drift:.4f}  correctness={correctness_scores[-1]:.4f}  "
              f"decision={ctrl_out.decision}  threshold={thresholds[-1]:.3f}")

    # ── Plot ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Drift Simulation: Controller Adaptation Over a Multi-Turn Conversation\n"
                 "(Topic shifts from Finance → Headcount → Marketing)",
                 fontsize=12, fontweight="bold")

    x = np.arange(1, len(TURNS) + 1)
    colors_decision = ["#4A90D9" if d == Decision.SERVE_FROM_CACHE else "#E05252" for d in decisions]

    # Add vertical lines for phase transitions
    phases = [(4, "Drift begins"), (8, "Full drift")]

    def add_phases(ax):
        for px, label in phases:
            ax.axvline(x=px + 0.5, color="gray", linestyle="--", alpha=0.5)
            ax.text(px + 0.6, ax.get_ylim()[1] * 0.95, label, fontsize=7, color="gray")

    # 1. Input drift over turns
    ax = axes[0, 0]
    ax.plot(x, drift_scores, "o-", color="#E8A838", linewidth=2, markersize=6)
    ax.fill_between(x, drift_scores, alpha=0.15, color="#E8A838")
    ax.set_title("Input Drift (cosine distance)\nCached base vs fresh full prompt", fontsize=10)
    ax.set_xlabel("Conversation Turn")
    ax.set_ylabel("Drift Score (higher = more drift)")
    ax.set_ylim(0, max(drift_scores) * 1.2 + 0.01)
    add_phases(ax)
    ax.grid(alpha=0.3)
    ax.set_facecolor("#F8F8F8")

    # 2. Correctness score decay
    ax = axes[0, 1]
    ax.plot(x, correctness_scores, "s-", color="#4A90D9", linewidth=2, markersize=6, label="Correctness")
    ax.plot(x, thresholds, "--", color="#E05252", linewidth=1.5, label="Adaptive Threshold")
    ax.fill_between(x, correctness_scores, thresholds,
                    where=[c < t for c, t in zip(correctness_scores, thresholds)],
                    alpha=0.2, color="#E05252", label="Recompute zone")
    ax.set_title("Correctness Score vs Adaptive Threshold\n(threshold tightens as drift rises)", fontsize=10)
    ax.set_xlabel("Conversation Turn")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8)
    add_phases(ax)
    ax.grid(alpha=0.3)
    ax.set_facecolor("#F8F8F8")

    # 3. Controller decisions
    ax = axes[1, 0]
    serve = [1 if d == Decision.SERVE_FROM_CACHE else 0 for d in decisions]
    recompute = [1 if d == Decision.FULL_RECOMPUTE else 0 for d in decisions]
    ax.bar(x, serve, color="#4A90D9", alpha=0.8, label="Serve from cache")
    ax.bar(x, recompute, bottom=serve, color="#E05252", alpha=0.8, label="Recompute")
    ax.set_title("Controller Decisions Per Turn", fontsize=10)
    ax.set_xlabel("Conversation Turn")
    ax.set_ylabel("Decision")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Recompute", "Cache Hit"])
    ax.legend(fontsize=8)
    add_phases(ax)
    ax.set_facecolor("#F8F8F8")

    # 4. Adaptive threshold over time
    ax = axes[1, 1]
    ax.plot(x, thresholds, "D-", color="#E05252", linewidth=2, markersize=5)
    ax.fill_between(x, thresholds, min(thresholds), alpha=0.1, color="#E05252")
    ax.set_title("Adaptive Correctness Threshold\n(self-tunes based on error rate)", fontsize=10)
    ax.set_xlabel("Conversation Turn")
    ax.set_ylabel("Threshold Value")
    ax.set_ylim(0, 1.0)
    add_phases(ax)
    ax.grid(alpha=0.3)
    ax.set_facecolor("#F8F8F8")
    total_adaptations = ctrl.state.total_adaptations
    ax.text(0.05, 0.05, f"Total threshold adaptations: {total_adaptations}",
            transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF3E0", alpha=0.8))

    plt.tight_layout()
    out_path = "reports/drift_adaptation.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out_path}")

    cache_hits = sum(1 for d in decisions if d == Decision.SERVE_FROM_CACHE)
    print(f"\n── Summary ───────────────────────────────────────────")
    print(f"Cache serve rate: {cache_hits}/{len(TURNS)} ({cache_hits/len(TURNS)*100:.0f}%)")
    print(f"Threshold adaptations: {ctrl.state.total_adaptations}")
    print(f"Final threshold: {thresholds[-1]:.3f} (started at 0.5)")


if __name__ == "__main__":
    run()
