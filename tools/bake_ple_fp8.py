#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bake Qwen4 PLE n-gram table (per_layer_token_embd.weight) to FP8 e4m3fn sidecar.

Streams the GGUF tensor via mmap in chunked GPU-free CPU buffers (peak RSS < 1 GB),
computes the exact global amax (Pass 1), writes ``ple_fp8_table.bin`` (Pass 2)
plus ``ple_fp8_meta.json`` (including 1M-row sampled relative RMS error).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import gguf
import numpy as np
import torch

_C_SRC = r"""
#include <stdint.h>
#include <math.h>
#include <omp.h>

static const float KVALUES_IQ4NL[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
};

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    __builtin_memcpy(&out, &f, 4);
    return out;
}

float iq4nl_amax(const uint8_t *src, int64_t n_blocks) {
    float global_max = 0.0f;
    #pragma omp parallel reduction(max:global_max)
    {
        float local_max = 0.0f;
        #pragma omp for schedule(static)
        for (int64_t b = 0; b < n_blocks; ++b) {
            const uint8_t *blk = src + b * 18;
            uint16_t h = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = fabsf(fp16_to_fp32(h));
            if (d == 0.0f) continue;
            // Max |kvalue| in any block is <= 127, scan exact nibbles present
            uint8_t max_k = 0;
            const uint8_t *qs = blk + 2;
            for (int j = 0; j < 16; ++j) {
                uint8_t q = qs[j];
                float v0 = fabsf(KVALUES_IQ4NL[q & 0x0F]);
                float v1 = fabsf(KVALUES_IQ4NL[q >> 4]);
                float m = v0 > v1 ? v0 : v1;
                if (m > max_k) max_k = (uint8_t)m;
            }
            float bmax = d * (float)max_k;
            if (bmax > local_max) local_max = bmax;
        }
        if (local_max > global_max) global_max = local_max;
    }
    return global_max;
}

void iq4nl_dequant(const uint8_t *src, float *dst, int64_t n_blocks) {
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint8_t *blk = src + b * 18;
        uint16_t h = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = fp16_to_fp32(h);
        const uint8_t *qs = blk + 2;
        float *out = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            out[j]      = d * KVALUES_IQ4NL[q & 0x0F];
            out[j + 16] = d * KVALUES_IQ4NL[q >> 4];
        }
    }
}
"""


def _load_c_lib():
    so_path = Path(tempfile.gettempdir()) / "ple_iq4nl_bake.so"
    if not so_path.exists():
        c_path = Path(tempfile.gettempdir()) / "ple_iq4nl_bake.c"
        c_path.write_text(_C_SRC)
        try:
            subprocess.run(
                ["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", str(c_path), "-lm", "-o", str(so_path)],
                check=True,
                capture_output=True,
                text=True,
            )
        except Exception:
            return None
    lib = ctypes.CDLL(str(so_path))
    lib.iq4nl_amax.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    lib.iq4nl_amax.restype = ctypes.c_float
    lib.iq4nl_dequant.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.iq4nl_dequant.restype = None
    return lib


def _dequant_chunk_py(raw: np.ndarray, qt: gguf.GGMLQuantizationType) -> np.ndarray:
    if qt == gguf.GGMLQuantizationType.BF16:
        u16 = raw.view(np.uint16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    return gguf.dequantize(raw, qt)


def bake_ple_fp8(
    gguf_path: str | Path,
    out_dir: str | Path,
    *,
    tensor_name: str = "per_layer_token_embd.weight",
    chunk_rows: int = 262_144,
    sample_rows: int = 1_000_000,
    dtype: str = "float8_e4m3fn",
) -> dict:
    if dtype not in ("float8_e4m3fn", "bfloat16"):
        raise ValueError(f"Unsupported PLE sidecar dtype {dtype!r}; expected 'float8_e4m3fn' or 'bfloat16'")
    t0 = time.time()
    gguf_path = Path(gguf_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reader = gguf.GGUFReader(str(gguf_path))
    target = None
    for t in reader.tensors:
        if t.name == tensor_name:
            target = t
            break
    if target is None:
        raise KeyError(f"Tensor {tensor_name!r} not found in {gguf_path}")

    qt = target.tensor_type
    # shape in PyTorch/numpy order: (num_rows, row_dim_or_packed)
    row_dim = int(target.shape[0])
    num_rows = int(target.shape[1])
    data = target.data  # memmap-backed ndarray of shape (num_rows, packed_bytes)
    assert data.shape[0] == num_rows, f"Unexpected shape {data.shape} vs num_rows={num_rows}"

    c_lib = _load_c_lib() if qt == gguf.GGMLQuantizationType.IQ4_NL else None
    blocks_per_row = row_dim // 32

    # Pass 1: global amax (only required for float8_e4m3fn)
    amax: float | None = None
    weight_scale: float | None = None
    if dtype == "float8_e4m3fn":
        amax = 0.0
        if c_lib is not None:
            # Process in chunks to keep page-cache pressure bounded
            for start in range(0, num_rows, chunk_rows):
                end = min(num_rows, start + chunk_rows)
                chunk = np.ascontiguousarray(data[start:end])
                n_blocks = (end - start) * blocks_per_row
                cmax = float(c_lib.iq4nl_amax(chunk.ctypes.data, n_blocks))
                if cmax > amax:
                    amax = cmax
        else:
            for start in range(0, num_rows, chunk_rows):
                end = min(num_rows, start + chunk_rows)
                dq = _dequant_chunk_py(np.ascontiguousarray(data[start:end]), qt)
                cmax = float(np.max(np.abs(dq)))
                if cmax > amax:
                    amax = cmax

        fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0
        weight_scale = amax / fp8_max if amax > 0.0 else 1.0
        inv_scale = 1.0 / weight_scale
        bin_name = "ple_fp8_table.bin"
    else:
        fp8_max = 0.0
        inv_scale = 1.0
        bin_name = "ple_bf16_table.bin"

    # Pass 2: convert & write sidecar binary
    bin_path = out_dir / bin_name
    tmp_path = out_dir / f"{bin_name}.tmp"
    buf = np.empty((min(chunk_rows, num_rows), row_dim), dtype=np.float32)

    with open(tmp_path, "wb") as f:
        for start in range(0, num_rows, chunk_rows):
            end = min(num_rows, start + chunk_rows)
            n = end - start
            chunk = np.ascontiguousarray(data[start:end])
            if c_lib is not None:
                sub = buf[:n]
                c_lib.iq4nl_dequant(chunk.ctypes.data, sub.ctypes.data, n * blocks_per_row)
                t_f32 = torch.from_numpy(sub)
            else:
                dq = _dequant_chunk_py(chunk, qt)
                t_f32 = torch.from_numpy(np.ascontiguousarray(dq))
            if dtype == "bfloat16":
                out_bytes = t_f32.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            else:
                t_fp8 = (t_f32 * inv_scale).clamp_(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
                out_bytes = t_fp8.view(torch.uint8).numpy().tobytes()
            f.write(out_bytes)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, bin_path)

    # Sampled relative RMS error check
    n_sample = min(sample_rows, num_rows)
    rng = np.random.default_rng(1234)
    idx = np.sort(rng.choice(num_rows, size=n_sample, replace=False))
    raw_sample = np.ascontiguousarray(data[idx])
    ref_f32 = _dequant_chunk_py(raw_sample, qt)
    if dtype == "bfloat16":
        mm = np.memmap(bin_path, dtype=np.uint16, mode="r", shape=(num_rows, row_dim))
        cand_sample = torch.from_numpy(np.ascontiguousarray(mm[idx])).view(torch.bfloat16).to(torch.float32)
    else:
        mm = np.memmap(bin_path, dtype=np.uint8, mode="r", shape=(num_rows, row_dim))
        cand_sample = torch.from_numpy(np.ascontiguousarray(mm[idx])).view(torch.float8_e4m3fn).to(torch.float32) * weight_scale
    diff = cand_sample.numpy() - ref_f32
    rel_rms = float(np.sqrt(np.mean(diff * diff)) / (np.sqrt(np.mean(ref_f32 * ref_f32)) + 1e-12))

    elapsed = time.time() - t0
    meta = {
        "source_gguf": str(gguf_path.name),
        "tensor_name": tensor_name,
        "source_qtype": qt.name,
        "dtype": dtype,
        "bin_file": bin_name,
        "num_rows": num_rows,
        "row_dim": row_dim,
        "amax": amax,
        "weight_scale": weight_scale,
        "bin_bytes": bin_path.stat().st_size,
        "sampled_rows": n_sample,
        "sampled_rel_rms_error": rel_rms,
        "elapsed_seconds": round(elapsed, 2),
    }
    meta_path = out_dir / "ple_fp8_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gguf", help="Path to shard holding per_layer_token_embd.weight")
    ap.add_argument("out_dir", help="Output directory for PLE table binary and ple_fp8_meta.json")
    ap.add_argument("--dtype", choices=("float8_e4m3fn", "bfloat16"), default="float8_e4m3fn")
    ap.add_argument("--chunk-rows", type=int, default=262_144)
    ap.add_argument("--sample-rows", type=int, default=1_000_000)
    args = ap.parse_args()

    meta = bake_ple_fp8(
        args.gguf,
        args.out_dir,
        chunk_rows=args.chunk_rows,
        sample_rows=args.sample_rows,
        dtype=args.dtype,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
