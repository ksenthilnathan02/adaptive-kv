"""
Adaptive KV Lab — FastAPI Inference Server

Endpoints:
  POST /infer          — main inference endpoint
  GET  /cache/stats    — cache + memory + controller stats
  GET  /cache/entries  — list all current cache entries
  POST /cache/clear    — clear cache
  GET  /health         — health check
"""

import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from app.model import encode_to_kv, generate_from_kv, get_model_config
from app.memory_estimator import KVCacheMemoryEstimator, Precision, estimator_from_gpt2
from app.semantic_tagger import tag_context
from app.compression import compress_kv, decompress_kv
from app.cache import AdaptiveKVCache
from app.controller import CacheController, Decision


# ── Global singletons ──────────────────────────────────────────────────────

cache = AdaptiveKVCache(max_entries=200)
memory_estimator = estimator_from_gpt2()
controller = CacheController(cache, memory_estimator)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up model on startup
    print("Loading GPT-2 model...")
    get_model_config()
    from app.model import get_model_and_tokenizer
    get_model_and_tokenizer()
    print("Model ready.")
    yield


app = FastAPI(
    title="Adaptive KV Lab",
    description="Correctness-aware, semantically-typed, precision-adaptive KV cache for LLM inference.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response schemas ─────────────────────────────────────────────

class InferRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 20
    context_type: Optional[str] = None   # explicit semantic tag override
    sample_fresh: bool = False            # force fresh KV computation for drift measurement


class InferResponse(BaseModel):
    output: str
    cache_hit: bool
    decision: str
    decision_reason: str
    correctness_score: Optional[float]
    drift: Optional[float]
    quantization_error: Optional[float]
    precision_used: Optional[str]
    memory_utilization_pct: float
    latency_ms: float
    context_type: str
    thresholds: dict


# ── Main inference endpoint ────────────────────────────────────────────────

@app.post("/infer", response_model=InferResponse)
async def infer(req: InferRequest):
    t0 = time.perf_counter()

    # 1. Cache key from prompt prefix
    cache_key = AdaptiveKVCache.make_key(req.prompt)

    # 2. Semantic tag
    # First estimate seq len cheaply (tokenizer only)
    from app.model import get_model_and_tokenizer
    _, tokenizer = get_model_and_tokenizer()
    tokens = tokenizer(req.prompt, return_tensors="pt")
    seq_len = tokens["input_ids"].shape[1]

    context_policy = tag_context(req.prompt, req.context_type, seq_len)

    # 3. Memory estimate — should we cache this at all?
    mem_estimate = memory_estimator.estimate(seq_len)

    # 4. Quick controller pre-check (before encoding)
    ctrl_out = controller.decide(cache_key)

    fresh_kv = None
    cached_kv = None
    quantization_error = None
    precision_used = None

    if ctrl_out.decision == Decision.SERVE_FROM_CACHE:
        # Cache hit — optionally sample fresh for drift measurement
        if req.sample_fresh:
            fresh_result = encode_to_kv(req.prompt)
            fresh_kv = fresh_result["kv_tensors"]
            entry = cache._store.get(cache_key)
            if entry:
                cached_kv = decompress_kv(entry.compressed_kv)
                # Re-run controller with drift signal
                ctrl_out = controller.decide(cache_key, fresh_kv, cached_kv)

        if ctrl_out.decision == Decision.SERVE_FROM_CACHE:
            entry = cache._store.get(cache_key)
            quantization_error = entry.quantization_error if entry else None
            precision_used = entry.precision.value if entry else None
            output_result = generate_from_kv(req.prompt, req.max_new_tokens)
            cache_hit = True
        else:
            # Drift caused us to recompute
            cache_hit = False
            output_result = _compute_and_store(
                req.prompt, req.max_new_tokens, cache_key,
                context_policy, mem_estimate, seq_len
            )
            entry = cache._store.get(cache_key)
            quantization_error = entry.quantization_error if entry else None
            precision_used = entry.precision.value if entry else None
    else:
        # Cache miss — compute fresh and store
        cache_hit = False
        output_result = _compute_and_store(
            req.prompt, req.max_new_tokens, cache_key,
            context_policy, mem_estimate, seq_len
        )
        entry = cache._store.get(cache_key)
        quantization_error = entry.quantization_error if entry else None
        precision_used = entry.precision.value if entry else None

    total_latency = (time.perf_counter() - t0) * 1000
    mem_stats = memory_estimator.stats()

    return InferResponse(
        output=output_result["text"],
        cache_hit=cache_hit,
        decision=ctrl_out.decision,
        decision_reason=ctrl_out.reason,
        correctness_score=ctrl_out.correctness_score,
        drift=ctrl_out.drift,
        quantization_error=quantization_error,
        precision_used=precision_used,
        memory_utilization_pct=round(mem_stats["utilization_pct"], 2),
        latency_ms=round(total_latency, 2),
        context_type=context_policy.context_type.value,
        thresholds=ctrl_out.thresholds,
    )


def _compute_and_store(prompt, max_new_tokens, cache_key, context_policy, mem_estimate, seq_len) -> dict:
    """Run full encode + generate, compress, and store in cache."""
    # Encode (expensive — this is what we're caching)
    encoded = encode_to_kv(prompt)

    # Compress at recommended precision
    precision = Precision(mem_estimate.recommended_precision.value)
    compression_result = compress_kv(encoded["kv_tensors"], precision)

    # Allocate memory budget
    allocated = memory_estimator.allocate(seq_len, precision)

    # Store in cache
    cache.put(
        key=cache_key,
        compression_result=compression_result,
        context_policy=context_policy,
        seq_len=seq_len,
        memory_bytes=allocated,
    )

    # Generate output
    output_result = generate_from_kv(prompt, max_new_tokens)
    return output_result


# ── Observability endpoints ────────────────────────────────────────────────

@app.get("/cache/stats")
async def cache_stats():
    return {
        "cache": cache.stats(),
        "memory": memory_estimator.stats(),
        "controller": controller.controller_stats(),
    }


@app.get("/cache/entries")
async def cache_entries():
    return {"entries": cache.list_entries()}


@app.post("/cache/clear")
async def clear_cache():
    cache._store.clear()
    return {"status": "cleared"}


@app.get("/health")
async def health():
    cfg = get_model_config()
    return {
        "status": "ok",
        "model": "gpt2",
        "model_config": cfg,
        "cache_entries": len(cache._store),
    }
