# vLLM GGUF Plugin — Qwen3.5/3.6 & Qwen4-Exp hybrid fork (localweights)

Fork of [vllm-project/vllm-gguf-plugin](https://github.com/vllm-project/vllm-gguf-plugin)
(the out-of-tree GGUF quantization plugin for vLLM ≥0.25 through 0.33, after
in-tree GGUF deprecation, [vllm#39583](https://github.com/vllm-project/vllm/issues/39583))
extended to serve **Qwen3.5 / Qwen3.6 hybrid and Qwen4-Exp (`qwen4exp`) hybrid
MoE + GatedDeltaNet + PLE + baked MTP GGUFs at ik_llama.cpp-class speeds.**

Supports both vLLM 0.25 (Model Runner V1) and vLLM 0.33 (Model Runner V2; see
[PORT_NOTES_0.33.md](PORT_NOTES_0.33.md)). Validated on
`Qwen3.6-27B-MTP-IMAT-IQ4_XS-Q8nextn` (dense, 64 layers = 48 GDN + 16 full-attn),
`Qwen3.6-35B-A3B-MTP-IMAT-IQ4_XS-Q8nextn` (MoE, 256 experts), and
`Qwen4-35B-A3B` (`IQ4` / `IQ3` / `IQ2` + direct `Q8_0` / `Q5_0` / `IQ4_NL` PLE)
on single RTX 3090 Ti 24GB. Model cards:
[Qwen3.6-27B](https://huggingface.co/localweights/Qwen3.6-27B-MTP-IMAT-IQ4_XS-Q8nextn-GGUF) /
[Qwen3.6-35B](https://huggingface.co/localweights/Qwen3.6-35B-A3B-MTP-IMAT-IQ4_XS-Q8nextn-GGUF).

## What this fork adds over upstream

### Qwen4-Exp (`qwen4exp`) hybrid + Direct GGUF PLE offload
- **GGUF → HF config synthesis (`qwen4exp_config.py`)**: builds
  `Qwen4ExpTextConfig` (`Qwen4ExpForCausalLM`) directly from GGUF metadata KVs,
  including skipping QSA indexer tensors when `indexer_n_heads` is `None`,
  undoing llama.cpp GDN/hyper-connection transforms
  (`weights_adapter/qwen4exp.py`), and mapping baked `blk.<N>.nextn.*` MTP
  drafter weights (`nextn.eh_proj` → `mtp.fc_embedding` / `mtp.fc_hidden`).
- **Direct compressed GGUF PLE disk offload (`ple_gguf_offload.py`)**: reads
  `per_layer_token_embd.weight` rows directly from the GGUF file (`F32`, `F16`,
  `BF16`, `Q8_0`, `Q5_0`, `IQ4_NL`, `Q4_0`) using `posix_fadvise` + `preadv` and
  dequantizes only the unique active tokens per batch into pinned BF16 host
  staging memory — no sidecar files required. When split shards share a
  directory, shards are scanned in reverse filename order so shard 2
  (`*-00002-of-00002.gguf`) is discovered directly.
- **Memory-guarded PLE page-cache prewarm (`VLLM_GGUF_PLE_PREWARM`)**: enabled
  by default (`1`), sequentially warming compressed PLE bytes into the Linux OS
  page cache in a background thread whenever `tensor_bytes <= 85%` of
  `MemAvailable`. Set to `0`/`false`/`no`/`off` to skip or `force` to bypass
  the 85% guard.
- **Optional PLE sidecars**: if `ple_fp8_meta.json` (`float8_e4m3fn` or lossless
  `bfloat16` generated via `tools/bake_ple_fp8.py`, or pointed to by
  `VLLM_GGUF_PLE_FP8_DIR`) is present, it takes precedence over direct GGUF PLE
  offload.

### Qwen3.5/3.6 hybrid support (dense + MoE)
- GGUF→HF config synthesis for `qwen35` / `qwen35moe` archs (`qwen35_config.py`),
  tokenizer/serve-dir glue for config-less GGUF repos (`prepare_serve_dir.py`).
- Full tensor-name mapping incl. undoing llama.cpp's GDN weight transforms at
  load, merged-layer shard handling, MoE expert + `shared_expert_gate` mapping.
- Hybrid model registration; 262k-context serving on 24GB
  (`--kv-cache-dtype fp8 --enable-prefix-caching --mamba-cache-mode align`).

### CUDA kernel work (`csrc/gguf/`)
- **Vectorized `__dp4a` low-bit `vec_dot` (`vecdotq.cuh`)**: `__dp4a` dot
  products and `unpack_ksigns` for `IQ2_XXS`, `IQ2_XS`, and `IQ3_XXS`.
- **Register-only PRMT nibble lookup** for `iq4_xs`/`iq4_nl` vec-dot (from
  ik_llama.cpp): 8 byte-indexed memory loads/word → 2 `__byte_perm`; kernel
  743→884 GB/s.
- **Single 64-bit block-header load** (`d` + `scales_h` + `scales_l`) in
  `vec_dot_iq4_xs_q8_1`.
- **Multi-column dst kernels for small batch (`nvecs` 2–8)** — upstream's
  `blockIdx.y = column` layout re-reads the entire weight matrix per dst
  column (batch-2 ≈ 1.9× batch-1 cost, which silently cancels speculative
  decoding's verify win). One thread now accumulates all dst columns per
  weight fetch; fused 2-col `iq4_xs` vec-dot for the MTP verify shape. Applied
  to `iq4_xs`, `iq4_nl`, `q8_0`, `q4_K`, `q5_K`, `q6_K`. Bitwise-identical outputs.
- **2-warp thread blocks** for the small-batch kernels — 1-warp blocks cap
  Ampere at 16 resident warps/SM (16-blocks/SM limit) and starve large-K
  shapes (e.g. `ffn_down`) of latency hiding.
- Contiguity guards on the custom-op call sites — `torch.compile` graph regions
  pass non-contiguous views; raw `data_ptr()` kernels then read out of bounds
  (intermittent `CUDA illegal memory access` under CUDA graphs).

### MTP (nextn) speculative decoding from the baked head
- Maps `blk.<N>.nextn.*` tensors from the GGUF directly into vLLM's
  `Qwen3_5MTP` / `Qwen3_5MoeMTP` / Qwen4 MTP drafters (`mtp_enable.py`) so
  `--speculative-config '{"method":"mtp",...}'` works off the GGUF file without
  a separate draft checkpoint. Inert unless the flag is passed.
- Embed/lm_head shared with the target model (quantized-weight-safe).
- **Dynamic SD `k=0` drafter skip (`mtp_dynamic_skip.py`)**: supports
  `num_speculative_tokens_per_batch_size` on both MRV1 (`SpecDecodeBaseProposer`)
  and MRV2 (`TargetDependentARSpeculator`) without skipping draft prefill
  chunks when dynamic SD resolves `k=0`.

## Measured results (RTX 3090 Ti 24GB @350W, single stream, temp 0)

| model | upstream plugin | this fork (base) | this fork (MTP k=1) | ik_llama.cpp (MTP) |
|---|---|---|---|---|
| Qwen3.6-27B IQ4_XS | ~29 tok/s (enforce-eager) | 44.0 | **64.4** | 79 |
| Qwen3.6-35B-A3B IQ4_XS | ~41 tok/s | 179.6 | **203.6** | 200 |

- Quality gates on every kernel/MTP change: bitwise-identical kernel outputs,
  10-prompt graded eval vs the AWQ reference, long-context needle recall.
- Qwen3.6 batch caveat: MTP verify never amortizes on MoE (each spec token
  routes its own experts) — for multi-stream Qwen3.6 MoE serving run without
  MTP; for Qwen3.6 dense or Qwen4 MoE with dynamic SD, use
  `num_speculative_tokens_per_batch_size` (`[[1,1,2],[2,64,0]]` or `k=1`).

## Usage (this fork)

### Installation

```bash
# Build _C_gguf extension (set TORCH_CUDA_ARCH_LIST e.g. "8.0;8.6;8.9;9.0")
pip install -e . --torch-backend=auto
```

The package auto-registers with vLLM via its `vllm.general_plugins` entry point
(`vllm_gguf_plugin:register`).

### Serving Qwen4-Exp (`qwen4exp`, single or 2-shard split GGUF)

1. Place shard 1 (`*-00001-of-00002.gguf`) and the compressed PLE shard 2
   (`*-00002-of-00002.gguf`) in the same folder with matching shard prefixes,
   then generate `config.json` and copy tokenizer files using
   `tools/prepare_serve_dir.py`:

```bash
python tools/prepare_serve_dir.py \
  /path/to/Qwen4-35B-A3B-MTP-00001-of-00002.gguf \
  /path/to/serve-dir \
  --tokenizer-dir /path/to/qwen4-tokenizer-dir
```

2. Launch `vllm serve` (single RTX 3090 Ti 24GB example with direct GGUF PLE
   offload and dynamic MTP `k=2` at batch 1):

```bash
vllm serve /path/to/serve-dir/Qwen4-35B-A3B-MTP-00001-of-00002.gguf \
  --hf-config-path /path/to/serve-dir \
  --tokenizer /path/to/serve-dir \
  --served-model-name qwen4-35b-gguf \
  --load-format gguf --quantization gguf --dtype bfloat16 \
  --kv-cache-dtype fp8 \
  --engram-config '{"disk_offload": true}' \
  --enable-prefix-caching \
  --tool-call-parser qwen4 --enable-auto-tool-choice \
  --reasoning-parser qwen4 \
  --max-model-len 131072 --max-num-seqs 4 \
  --kv-cache-memory-bytes 2500M \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"num_speculative_tokens_per_batch_size":[[1,1,2],[2,64,0]]}' \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,3,4,6,8,12]}'
```

**Qwen4 operational notes:**
- `--engram-config '{"disk_offload": true}'` is required to activate direct
  GGUF PLE offload (`ple_gguf_offload.py`). Without a sidecar file,
  `per_layer_token_embd.weight` is streamed directly from shard 2.
- Size host/container RAM (`--memory`) for the compressed shard-2 OS page cache
  (`~11.5 GB` for `IQ4_NL`, `~14.1 GB` for `Q5_0`, `~20.5 GB` for `Q8_0`) plus
  process overhead (~6–8 GB), otherwise page-cache prewarm (`VLLM_GGUF_PLE_PREWARM`)
  may skip or cold disk reads will bottleneck decode.
- Align `cudagraph_capture_sizes` with your max batch × `(1 + max_k)`: use
  `[1,2,4,8]` for `k=1`, `[1,2,3,4,6,8,12]` for `k=2`, or
  `[1,2,3,4,6,8,12,16]` for `k=3`. Uncaptured spec steps fall off a cliff.
- Do **not** pass `--enforce-eager` (CUDA graphs are ~1.5–3.9× decode on these
  hybrids).

### Serving Qwen3.5 / Qwen3.6

```bash
# dense 27B with MTP:
vllm serve /path/Qwen3.6-27B-MTP-IMAT-IQ4_XS-Q8nextn.gguf \
  --served-model-name qwen3.6-27b-iq4xs \
  --hf-config-path /path/to/config-dir \
  --kv-cache-dtype fp8 --enable-prefix-caching --mamba-cache-mode align \
  --gpu-memory-utilization 0.93 --max-model-len 131072 \
  --compilation-config '{"cudagraph_capture_sizes":[1,2]}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `VLLM_GGUF_PLE_PREWARM` | `1` | Background OS page-cache prewarm for direct GGUF PLE (`0`/`false`/`off` disables; `force` ignores the 85% `MemAvailable` guard) |
| `VLLM_GGUF_PLE_FP8_DIR` | unset | Override directory containing legacy `ple_fp8_meta.json` + sidecar table (`float8_e4m3fn` or `bfloat16`) |
| `VLLM_GGUF_USE_CUDA` | `1` | Set `0` to disable custom `_C_gguf` CUDA kernels |
| `GGUF_MMQ_MAX_M` | `128` | Max token batch size `M` routed to custom MMQ/vec-dot kernels |
| `GGUF_PLUGIN_PLAN_CACHE` | `1` | Set `0` to disable FlashInfer spec-decode metadata plan caching |
| `VLLM_GGUF_MEM_DEBUG` | `0` | Set `1` to log per-tensor CUDA allocations during model load |
| `VLLM_GGUF_OFFLOAD_INSTRUMENT` | `1` | Set `0` to disable CPU offload instrumentation (`VLLM_GGUF_OFFLOAD_INSTRUMENT_LOG` sets log path) |

## Upstream README (installation, development, pre-commit)

Everything below the fork-specific parts follows upstream: install with
`uv pip install -e . --torch-backend=auto`, dev extras `.[dev]`, pre-commit
hooks mirrored in CI. Upstream usage
(`vllm serve Qwen/Qwen3-0.6B-GGUF:Q8_0 --tokenizer Qwen/Qwen3-0.6B`) still
works unchanged.
