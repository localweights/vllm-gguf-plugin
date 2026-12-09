# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for qwen4exp_config (GGUF KV -> Qwen4ExpTextConfig)."""

import json
from pathlib import Path

import pytest

from vllm_gguf_plugin.qwen4exp_config import map_qwen4exp_config

FIXTURE = Path(__file__).parent / "fixtures" / "qwen4exp_inventory.json"


def _load_kvs(key: str) -> dict:
    data = json.loads(FIXTURE.read_text())
    raw = data[key]["kvs"]
    # Expand summary marker {"__array_len__": 248320} -> {"__omitted_array__": 248320}
    out = {}
    for k, v in raw.items():
        if isinstance(v, dict) and "__array_len__" in v:
            out[k] = {"__omitted_array__": v["__array_len__"]}
        else:
            out[k] = v
    return out


def test_map_qwen4exp_config_full_shard():
    meta = _load_kvs("unsloth_ud_iq4xs_1")
    cfg = map_qwen4exp_config(meta, ple_row_count=160003584)

    assert cfg.model_type == "qwen4_exp_text"
    assert cfg.architectures == ["Qwen4ExpForCausalLM"]
    assert cfg.num_hidden_layers == 40
    assert cfg.mtp_num_hidden_layers == 1
    assert cfg.num_nextn_predict_layers == 1
    assert cfg.hidden_size == 2048
    assert cfg.vocab_size == 248320
    assert cfg.max_position_embeddings == 1048576
    assert cfg.num_attention_heads == 16
    assert cfg.num_key_value_heads == 2
    assert cfg.head_dim == 256
    assert cfg.tie_word_embeddings is False
    assert cfg.eos_token_id == 248044

    # Hybrid layer types: 3 linear : 1 indexed x 10
    assert len(cfg.layer_types) == 40
    assert all(
        cfg.layer_types[i] == ("indexed_attention" if (i + 1) % 4 == 0 else "linear_attention")
        for i in range(40)
    )

    # GDN
    assert cfg.linear_conv_kernel_dim == 4
    assert cfg.linear_key_head_dim == 128
    assert cfg.linear_value_head_dim == 128
    assert cfg.linear_num_key_heads == 16
    assert cfg.linear_num_value_heads == 32

    # MoE + HC + Indexer
    assert cfg.num_experts == 256
    assert cfg.num_experts_per_tok == 8
    assert cfg.moe_intermediate_size == 512
    assert cfg.shared_expert_intermediate_size == 512
    assert cfg.hc_count == 4
    assert cfg.hc_lowrank == 256
    assert cfg.indexer_n_heads == 4
    assert cfg.indexer_kv_heads == 1
    assert cfg.indexer_head_dim == 128
    assert cfg.indexer_budget == 2048
    assert cfg.indexer_compress_ratio == 4

    # RoPE
    assert cfg.rope_parameters["rope_theta"] == 10000000.0
    assert cfg.rope_parameters["partial_rotary_factor"] == pytest.approx(0.25)
    assert cfg.rope_parameters["mrope_section"] == [11, 11, 10]
    assert cfg.rope_parameters["mrope_interleaved"] is True

    # PLE
    assert cfg.ple_layer_ids == [2]
    assert cfg.ple_embed_dim == 2048
    assert cfg.ple_conv_kernel_size == 4
    assert cfg.ngram_size == 3
    assert cfg.heads_per_ngram == 8
    assert cfg.ngram_vocab_size_base == 10000019
    assert cfg.make_ngram_vocab_size_divisible_by == 512
    assert cfg.split_ngram_parts == 128
    assert cfg.ple_embedding_dtype == "float8_e4m3fn"


def test_map_qwen4exp_config_mtp_without_ple_kvs():
    meta = _load_kvs("unsloth_mtp_q8_0")
    cfg = map_qwen4exp_config(meta)
    assert cfg.num_hidden_layers == 40
    assert cfg.mtp_num_hidden_layers == 1
    assert cfg.ple_layer_ids == []


def test_ple_hash_buffers_match_gguf_kvs():
    from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpNGramEmbedding

    meta = _load_kvs("unsloth_ud_iq4xs_1")
    cfg = map_qwen4exp_config(meta, ple_row_count=160003584)

    mults = Qwen4ExpNGramEmbedding._make_layer_multipliers(
        ngram_size=cfg.ngram_size,
        unigram_vocab_size=cfg.vocab_size,
        seed=cfg.seed,
        ple_dense_layer_id=0,
    )
    sizes, offsets, raw_sum = Qwen4ExpNGramEmbedding._make_vocab_layout(
        ngram_vocab_size_base=cfg.ngram_vocab_size_base,
        ngram_heads=(cfg.ngram_size - 1) * cfg.heads_per_ngram,
        ple_dense_layer_id=0,
    )
    div = cfg.make_ngram_vocab_size_divisible_by
    total_rows = ((raw_sum + div - 1) // div) * div

    assert mults == meta["qwen4exp.ple.layer_multipliers"]
    assert offsets == meta["qwen4exp.ple.head_offsets"]
    assert sizes == meta["qwen4exp.ple.head_vocab_sizes"]
    assert total_rows == 160003584


def test_map_qwen4exp_config_bf16_ple(tmp_path: Path):
    from vllm_gguf_plugin.qwen4exp_config import detect_ple_sidecar_dtype

    meta = _load_kvs("unsloth_ud_iq4xs_1")
    cfg = map_qwen4exp_config(meta, ple_row_count=160003584, ple_embedding_dtype="bfloat16")
    assert cfg.ple_embedding_dtype == "bfloat16"

    assert detect_ple_sidecar_dtype([tmp_path]) is None
    (tmp_path / "ple_fp8_meta.json").write_text(json.dumps({"dtype": "bfloat16"}))
    assert detect_ple_sidecar_dtype([tmp_path]) == "bfloat16"

