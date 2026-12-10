# SPDX-License-Identifier: Apache-2.0
"""Qwen4-Exp (qwen4exp) GGUF -> HF config mapping and registration."""

from __future__ import annotations

from typing import Any

import transformers.modeling_gguf_pytorch_utils as _gguf_utils
from transformers import PretrainedConfig

from .qwen35_config import _read_gguf_metadata, _safe_float, _safe_int

_ARCH = "qwen4exp"


def _extract_vocab_size(meta: dict[str, Any], default: int = 248320) -> int:
    tok_tokens = meta.get("tokenizer.ggml.tokens")
    if isinstance(tok_tokens, list):
        return len(tok_tokens)
    if isinstance(tok_tokens, dict):
        return int(tok_tokens.get("__omitted_array__", default))
    return default


def _build_layer_types(meta: dict[str, Any], num_hidden_layers: int, full_attn_interval: int) -> list[str]:
    rec = meta.get(f"{_ARCH}.attention.recurrent_layers")
    if isinstance(rec, list) and len(rec) >= num_hidden_layers:
        return [
            "linear_attention" if bool(rec[i]) else "indexed_attention"
            for i in range(num_hidden_layers)
        ]
    return [
        "indexed_attention" if (i + 1) % full_attn_interval == 0 else "linear_attention"
        for i in range(num_hidden_layers)
    ]


def map_qwen4exp_config(
    meta: dict[str, Any],
    *,
    ple_row_count: int | None = None,
    split_ngram_parts: int = 128,
    ple_embedding_dtype: str | None = "float8_e4m3fn",
) -> PretrainedConfig:
    """Build a ``Qwen4ExpTextConfig`` from GGUF metadata KVs.

    Works for both full checkpoints (with ``qwen4exp.ple.*`` KVs) and
    standalone MTP GGUFs (where ``qwen4exp.ple.*`` KVs are omitted).
    """
    from transformers.models.qwen4_exp import Qwen4ExpTextConfig

    p = f"{_ARCH}."
    block_count = _safe_int(meta, f"{p}block_count")
    nextn = _safe_int(meta, f"{p}nextn_predict_layers")
    num_hidden_layers = block_count - nextn if block_count > nextn else block_count

    hidden_size = _safe_int(meta, f"{p}embedding_length") or 2048
    max_position_embeddings = _safe_int(meta, f"{p}context_length") or 1048576
    num_attention_heads = _safe_int(meta, f"{p}attention.head_count") or 16
    num_key_value_heads = _safe_int(meta, f"{p}attention.head_count_kv") or 2
    head_dim = _safe_int(meta, f"{p}attention.key_length") or 256
    rms_norm_eps = _safe_float(meta, f"{p}attention.layer_norm_rms_epsilon", default=1e-6)
    rope_theta = _safe_float(meta, f"{p}rope.freq_base", default=10000000.0)
    rope_dim = _safe_int(meta, f"{p}rope.dimension_count") or 64
    partial_rotary_factor = rope_dim / head_dim if head_dim else 0.25

    dim_sections = meta.get(f"{p}rope.dimension_sections")
    if isinstance(dim_sections, list) and len(dim_sections) >= 3:
        mrope_section = [int(x) for x in dim_sections[:3]]
    else:
        mrope_section = [11, 11, 10]

    linear_conv_kernel_dim = _safe_int(meta, f"{p}ssm.conv_kernel") or 4
    state_size = _safe_int(meta, f"{p}ssm.state_size") or 128
    inner_size = _safe_int(meta, f"{p}ssm.inner_size") or 4096
    linear_num_key_heads = _safe_int(meta, f"{p}ssm.group_count") or 16
    linear_num_value_heads = inner_size // state_size if state_size else 32

    full_attention_interval = _safe_int(meta, f"{p}full_attention_interval") or 4
    layer_types = _build_layer_types(meta, num_hidden_layers, full_attention_interval)

    num_experts = _safe_int(meta, f"{p}expert_count") or 256
    num_experts_per_tok = _safe_int(meta, f"{p}expert_used_count") or 8
    moe_intermediate_size = _safe_int(meta, f"{p}expert_feed_forward_length") or 512
    shared_expert_intermediate_size = (
        _safe_int(meta, f"{p}expert_shared_feed_forward_length") or 512
    )

    hc_count = _safe_int(meta, f"{p}hyper_connection.count") or 4
    hc_lowrank = _safe_int(meta, f"{p}hyper_connection.low_rank") or 256

    indexer_n_heads = _safe_int(meta, f"{p}attention.indexer.head_count") or 4
    indexer_head_dim = _safe_int(meta, f"{p}attention.indexer.key_length") or 128
    indexer_budget = _safe_int(meta, f"{p}attention.indexer.top_k") or 2048
    compress_ratios = meta.get(f"{p}attention.compress_ratios")
    if isinstance(compress_ratios, list) and compress_ratios:
        nonzero = [int(x) for x in compress_ratios[:num_hidden_layers] if int(x) > 0]
        indexer_compress_ratio = nonzero[0] if nonzero else 4
    else:
        indexer_compress_ratio = 4

    vocab_size = _extract_vocab_size(meta)
    eos_token_id = (
        _safe_int(meta, f"{p}ple.eos_token_id")
        or _safe_int(meta, "tokenizer.ggml.eos_token_id")
        or 248044
    )
    bos_token_id = _safe_int(meta, "tokenizer.ggml.bos_token_id") or eos_token_id

    # PLE fields (tolerate absence on MTP-only GGUFs)
    raw_ple_layers = meta.get(f"{p}ple.layers")
    if isinstance(raw_ple_layers, list) and raw_ple_layers:
        ple_layer_ids = [int(i) + 1 for i in raw_ple_layers]
    else:
        ple_layer_ids = []

    ngram_size = _safe_int(meta, f"{p}ple.ngram_size") or 3
    heads_per_ngram = _safe_int(meta, f"{p}ple.heads_per_ngram") or 8
    ple_conv_kernel_size = _safe_int(meta, f"{p}ple.conv_kernel") or 4
    ple_in_dim = _safe_int(meta, f"{p}embedding_length_per_layer_input") or 128
    ple_embed_dim = ple_in_dim * (ngram_size - 1) * heads_per_ngram

    head_vocab_sizes = meta.get(f"{p}ple.head_vocab_sizes")
    if isinstance(head_vocab_sizes, list) and head_vocab_sizes:
        ngram_vocab_size_base = int(head_vocab_sizes[0])
        raw_sum = sum(int(x) for x in head_vocab_sizes)
        div_by = 512
        if ple_row_count is not None and ple_row_count >= raw_sum:
            for cand in (512, 256, 128, 64):
                if ((raw_sum + cand - 1) // cand) * cand == ple_row_count:
                    div_by = cand
                    break
    else:
        ngram_vocab_size_base = 10000000
        div_by = 512

    cfg_kwargs: dict[str, Any] = {
        "architectures": ["Qwen4ExpForCausalLM"],
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "max_position_embeddings": max_position_embeddings,
        "rms_norm_eps": rms_norm_eps,
        "tie_word_embeddings": False,
        "eos_token_id": eos_token_id,
        "bos_token_id": bos_token_id,
        "linear_conv_kernel_dim": linear_conv_kernel_dim,
        "linear_key_head_dim": state_size,
        "linear_value_head_dim": state_size,
        "linear_num_key_heads": linear_num_key_heads,
        "linear_num_value_heads": linear_num_value_heads,
        "layer_types": layer_types,
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "moe_intermediate_size": moe_intermediate_size,
        "shared_expert_intermediate_size": shared_expert_intermediate_size,
        "hc_count": hc_count,
        "hc_lowrank": hc_lowrank,
        "indexer_n_heads": indexer_n_heads,
        "indexer_kv_heads": 1,
        "indexer_head_dim": indexer_head_dim,
        "indexer_budget": indexer_budget,
        "indexer_compress_ratio": indexer_compress_ratio,
        "output_gate_type": "sigmoid",
        "ple_layer_ids": ple_layer_ids,
        "ple_embed_dim": ple_embed_dim,
        "ple_conv_kernel_size": ple_conv_kernel_size,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "ngram_vocab_size_base": ngram_vocab_size_base,
        "make_ngram_vocab_size_divisible_by": div_by,
        "split_ngram_parts": split_ngram_parts,
        "seed": 1234,
        "rope_parameters": {
            "rope_theta": rope_theta,
            "rope_type": "default",
            "partial_rotary_factor": partial_rotary_factor,
            "mrope_section": mrope_section,
            "mrope_interleaved": True,
        },
        # Extra dynamic fields read by vLLM Qwen4ExpModel / Qwen4ExpNGramEmbedding
        # Upstream from_quant_config expects None for unquantized bfloat16 PLE
        "ple_embedding_dtype": None if ple_embedding_dtype == "bfloat16" else ple_embedding_dtype,
        "mtp_num_hidden_layers": nextn,
        "num_nextn_predict_layers": nextn,
    }

    config = Qwen4ExpTextConfig(**cfg_kwargs)
    return config


def detect_ple_sidecar_dtype(search_dirs: list[str | Path] | None = None) -> str | None:
    """Detect active PLE dtype from ``ple_fp8_meta.json`` or direct GGUF PLE."""
    import json
    import os
    from pathlib import Path

    candidates: list[Path] = []
    env_dir = os.environ.get("VLLM_GGUF_PLE_FP8_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    for d in search_dirs or ():
        if d:
            candidates.append(Path(d))

    for d in candidates:
        meta_p = d / "ple_fp8_meta.json"
        if meta_p.is_file():
            try:
                meta = json.loads(meta_p.read_text())
            except Exception:
                continue
            dtype = meta.get("dtype")
            if dtype in ("float8_e4m3fn", "bfloat16"):
                return str(dtype)

    from .ple_gguf_offload import find_gguf_ple

    if find_gguf_ple(candidates) is not None:
        return "bfloat16"
    return None


def register() -> None:
    """Register ``qwen4exp`` in transformers' GGUF loader (idempotent)."""
    if _ARCH not in _gguf_utils.GGUF_SUPPORTED_ARCHITECTURES:
        _gguf_utils.GGUF_SUPPORTED_ARCHITECTURES.append(_ARCH)

    if getattr(_gguf_utils.load_gguf_checkpoint, "_qwen4exp_wrapped", False):
        return

    original_load = _gguf_utils.load_gguf_checkpoint

    def _wrapped_load_gguf_checkpoint(
        gguf_checkpoint_path,
        return_tensors=False,
        model_to_load=None,
        torch_dtype=None,
    ):
        try:
            meta = _read_gguf_metadata(gguf_checkpoint_path)
            arch = meta.get("general.architecture")
        except Exception:
            meta = None
            arch = None

        if arch != _ARCH or meta is None:
            return original_load(
                gguf_checkpoint_path, return_tensors, model_to_load, torch_dtype
            )

        from pathlib import Path

        detected_dtype = detect_ple_sidecar_dtype([Path(gguf_checkpoint_path).parent])
        config = map_qwen4exp_config(
            meta,
            ple_embedding_dtype=None if detected_dtype == "bfloat16" else (detected_dtype or "float8_e4m3fn"),
        )
        if not return_tensors:
            return {"config": config, "tensors": {}}

        result = original_load(
            gguf_checkpoint_path, return_tensors, model_to_load, torch_dtype
        )
        result["config"] = config
        return result

    _wrapped_load_gguf_checkpoint._qwen4exp_wrapped = True  # type: ignore[attr-defined]
    _gguf_utils.load_gguf_checkpoint = _wrapped_load_gguf_checkpoint
