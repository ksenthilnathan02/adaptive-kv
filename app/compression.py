"""
KV Cache Compression Layer

Quantizes real GPT-2 KV tensors (numpy float32 arrays) to INT8 or INT4.
Measures quantization error — this becomes a correctness signal fed to the controller.

The key insight: compression isn't free. INT4 uses 8x less memory than FP32
but introduces quantization error. The correctness controller uses this error
as one of its signals when deciding whether to serve from cache or recompute.
"""

import numpy as np
from dataclasses import dataclass
from typing import NamedTuple
from app.memory_estimator import Precision


class QuantizedKV(NamedTuple):
    """A compressed KV tensor pair (one layer)."""
    k_data: np.ndarray       # quantized int8 or int4-packed uint8
    v_data: np.ndarray
    k_scale: float           # dequantization scale
    v_scale: float
    k_zero: float            # zero point
    v_zero: float
    precision: Precision
    original_shape: tuple


@dataclass
class CompressionResult:
    quantized_layers: list[QuantizedKV]
    precision: Precision
    quantization_error: float   # mean cosine distance: original vs reconstructed
    memory_bytes_original: int
    memory_bytes_compressed: int
    compression_ratio: float


def _quantize_array_int8(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Symmetric int8 quantization. Returns (quantized, scale, zero_point)."""
    arr_min = float(arr.min())
    arr_max = float(arr.max())
    scale = max(abs(arr_min), abs(arr_max)) / 127.0 if max(abs(arr_min), abs(arr_max)) > 0 else 1.0
    quantized = np.clip(np.round(arr / scale), -128, 127).astype(np.int8)
    return quantized, scale, 0.0


def _dequantize_int8(q: np.ndarray, scale: float, zero: float) -> np.ndarray:
    return q.astype(np.float32) * scale


def _quantize_array_int4(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """
    INT4 quantization: clamp to [-8, 7], pack two int4 values per byte.
    Returns packed uint8 array, scale, zero_point.
    """
    arr_min = float(arr.min())
    arr_max = float(arr.max())
    scale = max(abs(arr_min), abs(arr_max)) / 7.0 if max(abs(arr_min), abs(arr_max)) > 0 else 1.0
    quantized = np.clip(np.round(arr / scale), -8, 7).astype(np.int8)

    # Pack two int4 values per byte
    flat = quantized.flatten()
    if len(flat) % 2 != 0:
        flat = np.append(flat, 0)
    low = (flat[0::2] & 0x0F).astype(np.uint8)
    high = ((flat[1::2] & 0x0F) << 4).astype(np.uint8)
    packed = low | high
    return packed, scale, 0.0


def _dequantize_int4(packed: np.ndarray, scale: float, zero: float, original_shape: tuple) -> np.ndarray:
    """Unpack and dequantize INT4."""
    low = (packed & 0x0F).astype(np.int8)
    high = ((packed >> 4) & 0x0F).astype(np.int8)
    # sign extend from 4-bit
    low = np.where(low > 7, low - 16, low)
    high = np.where(high > 7, high - 16, high)
    interleaved = np.empty(len(low) + len(high), dtype=np.int8)
    interleaved[0::2] = low
    interleaved[1::2] = high
    total_elements = int(np.prod(original_shape))
    flat = interleaved[:total_elements].astype(np.float32) * scale
    return flat.reshape(original_shape)


def _cosine_error(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Cosine distance between original and reconstructed tensors."""
    a = original.flatten()
    b = reconstructed.flatten()
    min_len = min(len(a), len(b))
    a, b = a[:min_len], b[:min_len]
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 1.0
    return float(1.0 - np.dot(a, b) / (norm_a * norm_b))


def compress_kv(
    kv_tensors: list[tuple[np.ndarray, np.ndarray]],
    precision: Precision,
) -> CompressionResult:
    """
    Compress a list of (K, V) layer tensors to the given precision.
    Returns compressed tensors + quantization error (correctness signal).
    """
    if precision == Precision.FP16:
        # FP16: just cast, no packing needed
        compressed = []
        errors = []
        orig_bytes = 0
        comp_bytes = 0
        for k, v in kv_tensors:
            k16 = k.astype(np.float16)
            v16 = v.astype(np.float16)
            k_rec = k16.astype(np.float32)
            v_rec = v16.astype(np.float32)
            errors.append(_cosine_error(k, k_rec))
            errors.append(_cosine_error(v, v_rec))
            orig_bytes += k.nbytes + v.nbytes
            comp_bytes += k16.nbytes + v16.nbytes
            compressed.append(QuantizedKV(
                k_data=k16, v_data=v16,
                k_scale=1.0, v_scale=1.0,
                k_zero=0.0, v_zero=0.0,
                precision=precision,
                original_shape=k.shape
            ))
        return CompressionResult(
            quantized_layers=compressed,
            precision=precision,
            quantization_error=float(np.mean(errors)),
            memory_bytes_original=orig_bytes,
            memory_bytes_compressed=comp_bytes,
            compression_ratio=orig_bytes / comp_bytes if comp_bytes > 0 else 1.0,
        )

    elif precision == Precision.INT8:
        compressed = []
        errors = []
        orig_bytes = 0
        comp_bytes = 0
        for k, v in kv_tensors:
            kq, ks, kz = _quantize_array_int8(k)
            vq, vs, vz = _quantize_array_int8(v)
            k_rec = _dequantize_int8(kq, ks, kz)
            v_rec = _dequantize_int8(vq, vs, vz)
            errors.append(_cosine_error(k, k_rec.reshape(k.shape)))
            errors.append(_cosine_error(v, v_rec.reshape(v.shape)))
            orig_bytes += k.nbytes + v.nbytes
            comp_bytes += kq.nbytes + vq.nbytes
            compressed.append(QuantizedKV(
                k_data=kq, v_data=vq,
                k_scale=ks, v_scale=vs,
                k_zero=kz, v_zero=vz,
                precision=precision,
                original_shape=k.shape
            ))
        return CompressionResult(
            quantized_layers=compressed,
            precision=precision,
            quantization_error=float(np.mean(errors)),
            memory_bytes_original=orig_bytes,
            memory_bytes_compressed=comp_bytes,
            compression_ratio=orig_bytes / comp_bytes if comp_bytes > 0 else 1.0,
        )

    elif precision == Precision.INT4:
        compressed = []
        errors = []
        orig_bytes = 0
        comp_bytes = 0
        for k, v in kv_tensors:
            kq, ks, kz = _quantize_array_int4(k)
            vq, vs, vz = _quantize_array_int4(v)
            k_rec = _dequantize_int4(kq, ks, kz, k.shape)
            v_rec = _dequantize_int4(vq, vs, vz, v.shape)
            errors.append(_cosine_error(k, k_rec))
            errors.append(_cosine_error(v, v_rec))
            orig_bytes += k.nbytes + v.nbytes
            comp_bytes += kq.nbytes + vq.nbytes
            compressed.append(QuantizedKV(
                k_data=kq, v_data=vq,
                k_scale=ks, v_scale=vs,
                k_zero=kz, v_zero=vz,
                precision=precision,
                original_shape=k.shape
            ))
        return CompressionResult(
            quantized_layers=compressed,
            precision=precision,
            quantization_error=float(np.mean(errors)),
            memory_bytes_original=orig_bytes,
            memory_bytes_compressed=comp_bytes,
            compression_ratio=orig_bytes / comp_bytes if comp_bytes > 0 else 1.0,
        )

    else:  # FP32 — no compression
        orig_bytes = sum(k.nbytes + v.nbytes for k, v in kv_tensors)
        return CompressionResult(
            quantized_layers=[
                QuantizedKV(k_data=k, v_data=v, k_scale=1.0, v_scale=1.0,
                            k_zero=0.0, v_zero=0.0, precision=Precision.FP32,
                            original_shape=k.shape)
                for k, v in kv_tensors
            ],
            precision=Precision.FP32,
            quantization_error=0.0,
            memory_bytes_original=orig_bytes,
            memory_bytes_compressed=orig_bytes,
            compression_ratio=1.0,
        )


def decompress_kv(compressed: list[QuantizedKV]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Reconstruct FP32 KV tensors from compressed storage."""
    result = []
    for entry in compressed:
        p = entry.precision
        if p == Precision.FP16:
            k = entry.k_data.astype(np.float32)
            v = entry.v_data.astype(np.float32)
        elif p == Precision.INT8:
            k = _dequantize_int8(entry.k_data, entry.k_scale, entry.k_zero).reshape(entry.original_shape)
            v = _dequantize_int8(entry.v_data, entry.v_scale, entry.v_zero).reshape(entry.original_shape)
        elif p == Precision.INT4:
            k = _dequantize_int4(entry.k_data, entry.k_scale, entry.k_zero, entry.original_shape)
            v = _dequantize_int4(entry.v_data, entry.v_scale, entry.v_zero, entry.original_shape)
        else:  # FP32
            k = entry.k_data
            v = entry.v_data
        result.append((k, v))
    return result
