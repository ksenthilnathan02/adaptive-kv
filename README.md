# Adaptive KV Lab

> **Correctness-aware, semantically-typed, precision-adaptive KV cache for LLM inference.**

A production-style inference system built on real GPT-2 KV tensors that demonstrates the next generation of KV cache management — moving beyond LRU and TTL toward signal-driven, self-tuning cache control.

Developed at the intersection of three projects:
- **Stateful Inference Lab** (KV-style caching, correctness risk, agentic control)
- **KV Cache Memory Estimation** (proactive budget tracking before allocation)
- **KV Compression coursework** (INT8/INT4 quantization of real attention tensors)

Architecturally aligned with the research direction of **llm-d** (IBM / Red Hat), which describes this class of system as the missing primitive in production inference stacks.

---

## The Problem

Current KV cache eviction strategies are **correctness-blind**:

- **LRU** evicts the least recently used entry — regardless of whether it's a pinned system prompt or throwaway query
- **TTL** expires entries after a fixed duration — regardless of whether the context has actually drifted
- **Static precision** stores all entries at the same bitwidth — regardless of their importance or budget pressure

The result: LRU evicts your system prompt to make room for an ephemeral one-shot query. TTL expires entries that haven't changed. And your cache silently degrades quality while hit rate looks fine.

---

## The System

```
Incoming Request
      │
      ▼
┌─────────────────────────────────┐
│  MEMORY ESTIMATOR               │
│  "Can we afford this entry?     │
│   At what precision?"           │
│  → FP16 / INT8 / INT4           │
│  → Based on live budget         │
└──────────────┬──────────────────┘
               │ if affordable
               ▼
┌─────────────────────────────────┐
│  SEMANTIC TAGGER                │
│  "What type is this context?"   │
│  → STATIC (system prompt/tools) │
│  → CHECKPOINT (key results)     │
│  → REASONING (chain-of-thought) │
│  → EPHEMERAL (one-shot queries) │
└──────────────┬──────────────────┘
               │ type determines TTL + priority
               ▼
┌─────────────────────────────────┐
│  COMPRESSION LAYER              │
│  Real GPT-2 KV tensors          │
│  INT8/INT4 quantization         │
│  Measures quantization error    │
│  → initial correctness signal   │
└──────────────┬──────────────────┘
               │ entry stored
               ▼
┌─────────────────────────────────┐
│  CORRECTNESS CONTROLLER         │
│  Observe → Decide → Act         │
│  Signals: drift + quant error   │
│  Decision: cache / recompute    │
│  Adaptation: thresholds update  │
└─────────────────────────────────┘
```

### Four cooperating components

**Memory Estimator** — called *before* any cache write. Predicts the exact byte cost of a KV entry at each precision level. Recommends FP16/INT8/INT4 based on current budget utilization. Inspired by llm-d's Proactive State Management (PE-II).

**Semantic Tagger** — classifies each context into a type with a dedicated eviction policy. Static entries (system prompts, tool definitions) are never evicted. Ephemeral entries are evicted first. Inspired by llm-d's Semantic KV-Cache (PE-III) and Context Taints concept.

**Compression Layer** — quantizes real `past_key_values` tensors from GPT-2. Measures cosine distance between original and reconstructed KV as a ground-truth quantization error signal. This error directly initializes the entry's correctness score.

**Correctness Controller** — the agentic control loop. On every request it observes memory pressure + entry correctness score + input drift, decides whether to serve from cache or recompute, and adapts its own thresholds based on observed error rate over time.

---

## Key Innovation: The Correctness Score

Every cache entry carries a live `correctness_score ∈ [0, 1]` computed as:

```
correctness = 1.0 - (input_drift × 0.7 + quantization_error × 0.3)
```

Where:
- `input_drift` = cosine distance between cached KV and fresh KV (measured on sampled requests)
- `quantization_error` = cosine distance between FP32 original and compressed reconstruction

**Eviction is driven by this score, not by time or recency.** A static entry with score 0.95 survives. An ephemeral entry with score 0.4 is the first to go.

**The thresholds self-tune:**
```
if error_rate rising:  tighten threshold → serve less from cache
if error_rate stable:  relax threshold  → serve more from cache
```

---

## Experiments

### 1. Precision vs Correctness Tradeoff

Quantizes real GPT-2 KV tensors across 8 prompts at FP16, INT8, INT4. Plots the Pareto frontier of memory savings vs correctness loss.

```bash
python experiments/benchmark_precision.py
```

**Finding:** INT8 achieves ~50% memory reduction with quantization error < 0.001. INT4 achieves ~75% reduction with measurable but bounded error — suitable for ephemeral entries, too lossy for static context.

### 2. Semantic Eviction vs LRU

Fills a cache with a realistic mixed workload (system prompts, tool defs, reasoning steps, one-shot queries) under pressure. Compares which types survive under LRU vs semantic eviction.

```bash
python experiments/semantic_eviction.py
```

**Finding:** LRU evicts high-value static entries to make room for low-value ephemeral ones. Semantic eviction preserves static context while evicting ephemeral entries first — maintaining higher average correctness across surviving entries.

### 3. Drift Simulation + Controller Adaptation

Simulates a 12-turn conversation where the topic gradually shifts (Finance → Headcount → Marketing). Tracks correctness score decay, controller decisions, and threshold adaptation over time.

```bash
python experiments/drift_simulation.py
```

**Finding:** As drift accumulates, the controller's correctness threshold tightens automatically, increasing recomputation frequency before quality degrades. During stable phases, it relaxes — maximizing cache reuse.

---

## Run It

### Local

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Docker

```bash
docker compose -f docker/docker-compose.yml up --build
```

### Infer

```bash
curl -X POST http://localhost:8000/infer \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "You are a helpful assistant. Answer clearly.",
    "context_type": "static",
    "max_new_tokens": 20
  }'
```

Response:
```json
{
  "output": "...",
  "cache_hit": false,
  "decision": "full_recompute",
  "correctness_score": null,
  "precision_used": "fp16",
  "context_type": "static",
  "memory_utilization_pct": 1.24,
  "latency_ms": 312.4,
  "thresholds": {
    "correctness_threshold": 0.5,
    "recent_error_rate": 0.0,
    "total_adaptations": 0
  }
}
```

### Observability

```bash
# Cache + memory + controller stats
curl http://localhost:8000/cache/stats

# List all entries with correctness scores
curl http://localhost:8000/cache/entries
```

---

## Connection to Production Systems

This system demonstrates at small scale the principles that llm-d, vLLM, and SGLang are converging toward at cluster scale:

| Concept | This Project | Production (llm-d) |
|---|---|---|
| Semantic cache types | STATIC / CHECKPOINT / REASONING / EPHEMERAL | SystemPrompt / ToolDefinition / ReasoningBranch / ExecutionCheckpoint |
| Context-aware eviction | Correctness score × type priority | Context Taints + Retention API (PE-IV) |
| Proactive memory management | Estimate before allocate | Proactive State Management (PE-II) |
| Precision-aware storage | INT8/INT4 per entry based on budget | Mixed-precision KV (Hopper/Blackwell) |
| Adaptive control loop | Self-tuning thresholds | Program-Aware Scheduler (PE-I) |

---

## Project Structure

```
adaptive-kv-lab/
├── app/
│   ├── main.py              # FastAPI inference server
│   ├── model.py             # GPT-2 wrapper, real KV tensor extraction
│   ├── memory_estimator.py  # Precision-aware budget tracking
│   ├── semantic_tagger.py   # Context type classifier + policies
│   ├── compression.py       # INT8/INT4 quantization of KV tensors
│   ├── cache.py             # Correctness-scored adaptive cache
│   └── controller.py        # Agentic Observe→Decide→Act loop
├── experiments/
│   ├── benchmark_precision.py   # Compression Pareto curve
│   ├── semantic_eviction.py     # Semantic vs LRU eviction
│   └── drift_simulation.py      # Controller adaptation over turns
├── docker/
├── reports/                 # Auto-generated experiment plots
└── requirements.txt
```

---

## Related Work

- **llm-d** (IBM/Red Hat) — agentic runtime northstar, semantic KV-cache, context taints
- **vLLM PagedAttention** — memory-efficient KV cache management
- **SGLang RadixAttention** — prefix-aware KV cache reuse
- **Mooncake** — disaggregated KV cache for P/D separation
- **KVQuant** — non-uniform quantization for KV cache compression

---

## Future Work

- Adaptive TTL: adjust per-entry TTL based on observed drift rate
- Partial recompute: refresh only the top N transformer layers when lower layers are stable
- Prometheus/Grafana integration for live correctness dashboards
- Multi-model versioning: correctness scores across model updates
- GPU-native INT4 using `torch.int4` quantized tensors
