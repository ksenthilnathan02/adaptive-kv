"""
Experiment 1: Precision vs Correctness Tradeoff

Quantizes real GPT-2 KV tensors at FP16, INT8, INT4 and measures:
  - Quantization error (cosine distance: original vs reconstructed)
  - Memory savings vs FP32 baseline
  - Correctness score assigned by the cache

Produces: reports/precision_tradeoff.png
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from app.model import encode_to_kv, get_model_and_tokenizer
from app.compression import compress_kv, decompress_kv
from app.memory_estimator import Precision

PROMPTS = [
    "The transformer architecture introduced self-attention mechanisms that revolutionized natural language processing.",
    "You are a helpful assistant. Answer questions clearly and concisely.",
    "Step 1: Load the dataset. Step 2: Preprocess the features. Step 3: Train the model.",
    "The quick brown fox jumps over the lazy dog.",
    "In machine learning, the key-value cache stores intermediate attention states to avoid recomputation during autoregressive generation.",
    "Inference optimization techniques include quantization, pruning, distillation, and speculative decoding.",
    "The model achieved state-of-the-art results on multiple benchmarks including GLUE, SuperGLUE, and SQuAD.",
    "def forward(self, x): return self.linear(self.activation(self.norm(x)))",
]

PRECISIONS = [Precision.FP16, Precision.INT8, Precision.INT4]
LABELS = ["FP16", "INT8", "INT4"]
COLORS = ["#4A90D9", "#E8A838", "#E05252"]


def run():
    os.makedirs("reports", exist_ok=True)
    print("Loading model...")
    get_model_and_tokenizer()

    results = {p: {"errors": [], "ratios": [], "memory_saved_pct": []} for p in PRECISIONS}

    print(f"Running {len(PROMPTS)} prompts × {len(PRECISIONS)} precision levels...")
    for i, prompt in enumerate(PROMPTS):
        print(f"  [{i+1}/{len(PROMPTS)}] {prompt[:50]}...")
        encoded = encode_to_kv(prompt)
        kv = encoded["kv_tensors"]
        orig_bytes = sum(k.nbytes + v.nbytes for k, v in kv)

        for precision in PRECISIONS:
            result = compress_kv(kv, precision)
            results[precision]["errors"].append(result.quantization_error)
            results[precision]["ratios"].append(result.compression_ratio)
            saved_pct = (1 - result.memory_bytes_compressed / orig_bytes) * 100
            results[precision]["memory_saved_pct"].append(saved_pct)

    # ── Plot ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("KV Cache Compression: Precision vs Correctness Tradeoff\n(Real GPT-2 KV Tensors)",
                 fontsize=13, fontweight="bold", y=1.02)

    # 1. Quantization error per precision
    ax = axes[0]
    means = [np.mean(results[p]["errors"]) for p in PRECISIONS]
    stds  = [np.std(results[p]["errors"])  for p in PRECISIONS]
    bars = ax.bar(LABELS, means, yerr=stds, color=COLORS, alpha=0.85, capsize=5, edgecolor="white")
    ax.set_title("Quantization Error\n(cosine distance: original vs reconstructed)", fontsize=10)
    ax.set_ylabel("Mean Cosine Distance ↓")
    ax.set_ylim(0, max(means) * 1.5 + 0.001)
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0001,
                f"{mean:.5f}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_facecolor("#F8F8F8")

    # 2. Memory savings
    ax = axes[1]
    saved_means = [np.mean(results[p]["memory_saved_pct"]) for p in PRECISIONS]
    bars = ax.bar(LABELS, saved_means, color=COLORS, alpha=0.85, edgecolor="white")
    ax.set_title("Memory Savings vs FP32\n(% reduction)", fontsize=10)
    ax.set_ylabel("Memory Saved (%)")
    ax.set_ylim(0, 100)
    for bar, val in zip(bars, saved_means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_facecolor("#F8F8F8")

    # 3. Pareto scatter: error vs memory saved
    ax = axes[2]
    for precision, label, color in zip(PRECISIONS, LABELS, COLORS):
        errors = results[precision]["errors"]
        saved  = results[precision]["memory_saved_pct"]
        ax.scatter(saved, errors, label=label, color=color, alpha=0.7, s=60, edgecolors="white")
        ax.scatter(np.mean(saved), np.mean(errors), color=color, s=200,
                   marker="*", zorder=5, edgecolors="black", linewidths=0.5)
    ax.set_title("Pareto: Memory Savings vs Correctness Loss\n(★ = mean)", fontsize=10)
    ax.set_xlabel("Memory Saved vs FP32 (%)")
    ax.set_ylabel("Quantization Error (cosine dist)")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_facecolor("#F8F8F8")

    plt.tight_layout()
    out_path = "reports/precision_tradeoff.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out_path}")

    # Print summary
    print("\n── Summary ───────────────────────────────────────")
    print(f"{'Precision':<10} {'Error (mean)':<18} {'Memory Saved':<15} {'Compression Ratio'}")
    print("-" * 60)
    for precision, label in zip(PRECISIONS, LABELS):
        err = np.mean(results[precision]["errors"])
        saved = np.mean(results[precision]["memory_saved_pct"])
        ratio = np.mean(results[precision]["ratios"])
        print(f"{label:<10} {err:<18.6f} {saved:<15.1f}% {ratio:.2f}x")


if __name__ == "__main__":
    run()
