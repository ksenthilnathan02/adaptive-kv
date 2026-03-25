"""
GPT-2 wrapper that exposes real past_key_values (KV tensors).
This is the foundation — every other component operates on these tensors.
"""

import time
import torch
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from typing import Optional

_model: Optional[GPT2LMHeadModel] = None
_tokenizer: Optional[GPT2Tokenizer] = None


def get_model_and_tokenizer():
    global _model, _tokenizer
    if _model is None:
        _tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        _tokenizer.pad_token = _tokenizer.eos_token
        _model = GPT2LMHeadModel.from_pretrained("gpt2")
        _model.eval()
    return _model, _tokenizer


def get_model_config() -> dict:
    model, _ = get_model_and_tokenizer()
    cfg = model.config
    return {
        "num_layers": cfg.n_layer,           # 12
        "num_heads": cfg.n_head,             # 12
        "hidden_size": cfg.n_embd,           # 768
        "head_dim": cfg.n_embd // cfg.n_head # 64
    }


def encode_to_kv(text: str) -> dict:
    """
    Run a forward pass on text, return real KV tensors + metadata.
    This is the 'expensive' encoder step that we cache.

    Returns:
        {
          "kv_tensors": list of (K, V) tensors per layer,
          "seq_len": int,
          "latency_ms": float,
          "token_ids": list[int]
        }
    """
    model, tokenizer = get_model_and_tokenizer()

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    token_ids = inputs["input_ids"][0].tolist()
    seq_len = len(token_ids)

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)
    latency_ms = (time.perf_counter() - t0) * 1000

    # past_key_values: tuple of (key, value) per layer
    # each key/value shape: (batch=1, num_heads, seq_len, head_dim)
    kv_tensors = [
        (layer_kv[0].squeeze(0).numpy(),   # (num_heads, seq_len, head_dim)
         layer_kv[1].squeeze(0).numpy())
        for layer_kv in outputs.past_key_values
    ]

    return {
        "kv_tensors": kv_tensors,
        "seq_len": seq_len,
        "latency_ms": latency_ms,
        "token_ids": token_ids
    }


def generate_from_kv(prompt: str, max_new_tokens: int = 20) -> dict:
    """
    Generate text and return both the output and KV cache for reuse.
    """
    model, tokenizer = get_model_and_tokenizer()

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    latency_ms = (time.perf_counter() - t0) * 1000

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return {
        "text": generated_text,
        "latency_ms": latency_ms,
        "input_seq_len": inputs["input_ids"].shape[1]
    }


def compute_kv_divergence(kv_a: list, kv_b: list) -> float:
    """
    Measure cosine distance between two KV caches (averaged across layers/heads).
    This is our correctness signal: large divergence = stale cache = risk.
    """
    distances = []
    for (ka, va), (kb, vb) in zip(kv_a, kv_b):
        for mat_a, mat_b in [(ka, kb), (va, vb)]:
            # flatten to (seq_len, features) then average cosine distance
            a_flat = mat_a.reshape(-1)
            b_flat = mat_b.reshape(-1)
            min_len = min(len(a_flat), len(b_flat))
            if min_len == 0:
                continue
            a_flat = a_flat[:min_len]
            b_flat = b_flat[:min_len]
            norm_a = np.linalg.norm(a_flat)
            norm_b = np.linalg.norm(b_flat)
            if norm_a == 0 or norm_b == 0:
                distances.append(1.0)
            else:
                cos_sim = np.dot(a_flat, b_flat) / (norm_a * norm_b)
                distances.append(1.0 - float(cos_sim))
    return float(np.mean(distances)) if distances else 0.0
