# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for Qwen4ExpGGUFAdapter and tools/bake_ple_fp8.py."""

from __future__ import annotations

import json
import mmap
import sys
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch

from vllm_gguf_plugin.errors import GGUFUnmappedTensorError
from vllm_gguf_plugin.qwen4exp_config import map_qwen4exp_config
from vllm_gguf_plugin.weight_utils import partition_unmapped_gguf_tensors
from vllm_gguf_plugin.weights_adapter.qwen4exp import (
    Qwen4ExpGGUFAdapter,
    _P_BA,
    _P_HC_DOWN_INJ,
    _P_HC_PLAIN,
    _P_IDX_K,
    _P_IDX_Q,
    _P_QKV_GATE,
)

FIXTURE = Path(__file__).parent / "fixtures" / "qwen4exp_inventory.json"


def _forward_reorder_v_heads(t: torch.Tensor, dim: int, k: int, vpk: int, hd: int) -> torch.Tensor:
    """Mirror llama.cpp's _reorder_v_heads: grouped (K, vpk, hd) -> tiled (vpk, K, hd)."""
    shape = list(t.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [k, vpk, hd] + shape[dim + 1 :]
    t = t.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.permute(*perm).contiguous().reshape(*shape)


def _make_config():
    data = json.loads(FIXTURE.read_text())
    raw = data["unsloth_ud_iq4xs_1"]["kvs"]
    meta = {
        k: ({"__omitted_array__": v["__array_len__"]} if isinstance(v, dict) and "__array_len__" in v else v)
        for k, v in raw.items()
    }
    return map_qwen4exp_config(meta, ple_row_count=160003584)


def test_real_inventory_all_tensors_mapped_and_bogus_fails():
    data = json.loads(FIXTURE.read_text())
    cfg = _make_config()
    adapter = Qwen4ExpGGUFAdapter(cfg)
    mc = SimpleNamespace(hf_config=cfg)
    gguf_to_hf = adapter.build_name_map(mc)

    s1_names = {t["name"] for t in data["unsloth_ud_iq4xs_1"]["tensors"]}
    s2_names = {t["name"] for t in data["unsloth_ud_iq4xs_2"]["tensors"]}
    all_names = s1_names | s2_names

    active_map = {k: v for k, v in gguf_to_hf.items() if k in all_names}
    skipped = partition_unmapped_gguf_tensors(all_names, set(active_map.keys()), 40, "qwen4exp")
    # blk.40.* has 30 tensors in shard 1; shard 2's per_layer_token_embd.weight is excluded cleanly
    assert skipped == sum(1 for n in s1_names if n.startswith("blk.40.")) == 30

    with pytest.raises(GGUFUnmappedTensorError):
        partition_unmapped_gguf_tensors(
            all_names | {"blk.0.mystery_tensor.weight"},
            set(active_map.keys()),
            40,
            "qwen4exp",
        )


def test_inverse_transforms_round_trip():
    cfg = _make_config()
    adapter = Qwen4ExpGGUFAdapter(cfg)
    mc = SimpleNamespace(hf_config=cfg)
    adapter.build_name_map(mc)

    k, v, vpk, hd = 16, 32, 2, 128

    # 1. Merged attn_qkv_gate -> in_proj_qkv + in_proj_z
    q_w = torch.randn(k * hd, 64)
    k_w = torch.randn(k * hd, 64)
    v_w = torch.randn(v * hd, 64)
    z_w = torch.randn(v * hd, 64)
    v_reord = _forward_reorder_v_heads(v_w, 0, k, vpk, hd)
    z_reord = _forward_reorder_v_heads(z_w, 0, k, vpk, hd)
    qkv_gate = torch.cat([q_w, k_w, v_reord, z_reord], dim=0)

    # 2. Merged ssm_beta_alpha -> in_proj_b + in_proj_a
    b_w = torch.randn(v, 64)
    a_w = torch.randn(v, 64)
    ba = torch.cat(
        [
            _forward_reorder_v_heads(b_w.unsqueeze(-1), 0, k, vpk, 1).squeeze(-1),
            _forward_reorder_v_heads(a_w.unsqueeze(-1), 0, k, vpk, 1).squeeze(-1),
        ],
        dim=0,
    )

    # 3. ssm_a (a = -exp(A_log) + V-reorder), dt_bias, conv1d
    a_log_hf = torch.linspace(-2.0, -0.5, v)
    ssm_a_gguf = _forward_reorder_v_heads((-torch.exp(a_log_hf)).unsqueeze(-1), 0, k, vpk, 1).squeeze(-1)
    dt_hf = torch.randn(v)
    dt_gguf = _forward_reorder_v_heads(dt_hf.unsqueeze(-1), 0, k, vpk, 1).squeeze(-1)
    conv_hf = torch.randn(2 * k * hd + v * hd, 4)
    conv_gguf = torch.cat(
        [
            conv_hf[: 2 * k * hd],
            _forward_reorder_v_heads(conv_hf[2 * k * hd :], 0, k, vpk, hd),
        ],
        dim=0,
    )

    # 4. Norms (+1 applied in GGUF except ssm_norm)
    hc_norm_hf = torch.randn(8192)
    hc_norm_gguf = hc_norm_hf + 1.0
    ssm_norm_hf = torch.randn(128)
    idx_qnorm_hf = torch.randn(128)
    idx_qnorm_gguf = idx_qnorm_hf + 1.0

    # 5. HC down_inject (quantized Q8_0 -> BF16 split)
    hc_raw = np.zeros((260, 34), dtype=np.uint8)  # 32-elem Q8_0 row = 34 bytes
    hc_raw[:256, 0:2] = np.frombuffer(np.float16(1.0).tobytes(), dtype=np.uint8)
    hc_raw[256:, 0:2] = np.frombuffer(np.float16(2.0).tobytes(), dtype=np.uint8)
    hc_raw[:, 2:] = 1  # value = scale * 1

    # 6. Indexer q_proj + k_proj concat & ple_conv1d unsqueeze & attn_q untouched
    idx_q = torch.randn(512, 64)
    idx_k = torch.randn(128, 64)
    ple_conv = torch.randn(8192, 4)
    attn_q = torch.randn(8192, 64)

    inp = [
        (f"{_P_QKV_GATE}0.qweight_type", torch.tensor(int(gguf.GGMLQuantizationType.Q5_K))),
        (f"{_P_QKV_GATE}0.qweight", qkv_gate),
        (f"{_P_BA}0.qweight_type", torch.tensor(int(gguf.GGMLQuantizationType.Q8_0))),
        (f"{_P_BA}0.qweight", ba),
        ("model.layers.0.linear_attn.A_log", ssm_a_gguf),
        ("model.layers.0.linear_attn.dt_bias", dt_gguf),
        ("model.layers.0.linear_attn.conv1d.weight", conv_gguf),
        ("model.layers.0.linear_attn.norm.weight", ssm_norm_hf),
        ("model.layers.0.attn_hyper_connection.hc_norm.weight", hc_norm_gguf),
        ("model.layers.3.self_attn.indexer.q_layernorm.weight", idx_qnorm_gguf),
        (f"{_P_HC_DOWN_INJ}0.attn.qweight_type", torch.tensor(int(gguf.GGMLQuantizationType.Q8_0))),
        (f"{_P_HC_DOWN_INJ}0.attn.qweight", torch.from_numpy(hc_raw)),
        (f"{_P_IDX_Q}3.weight", idx_q),
        (f"{_P_IDX_K}3.weight", idx_k),
        ("model.layers.1.ple.conv1d.weight", ple_conv),
        ("model.layers.3.self_attn.q_proj.weight", attn_q),
    ]

    out = dict(adapter.map_weights(inp))

    assert torch.allclose(out["model.layers.0.linear_attn.in_proj_qkv.qweight"], torch.cat([q_w, k_w, v_w], dim=0))
    assert torch.allclose(out["model.layers.0.linear_attn.in_proj_z.qweight"], z_w)
    assert torch.allclose(out["model.layers.0.linear_attn.in_proj_b.qweight"], b_w)
    assert torch.allclose(out["model.layers.0.linear_attn.in_proj_a.qweight"], a_w)
    assert torch.allclose(out["model.layers.0.linear_attn.A_log"], a_log_hf, atol=1e-5)
    assert torch.allclose(out["model.layers.0.linear_attn.dt_bias"], dt_hf)
    assert torch.allclose(out["model.layers.0.linear_attn.conv1d.weight"], conv_hf.unsqueeze(1))
    assert torch.equal(out["model.layers.0.linear_attn.norm.weight"], ssm_norm_hf)
    assert torch.allclose(out["model.layers.0.attn_hyper_connection.hc_norm.weight"], hc_norm_hf, atol=1e-6)
    assert torch.allclose(out["model.layers.3.self_attn.indexer.q_layernorm.weight"], idx_qnorm_hf, atol=1e-6)

    # HC dequant + split
    assert "model.layers.0.attn_hyper_connection.input_mix_weight_down.qweight_type" not in out
    hc_down = out["model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"]
    hc_inj = out["model.layers.0.attn_hyper_connection.block_inject_weight.weight"]
    assert hc_down.dtype == torch.bfloat16 and hc_down.shape == (256, 32)
    assert hc_inj.dtype == torch.bfloat16 and hc_inj.shape == (4, 32)
    assert torch.allclose(hc_down.float(), torch.ones(256, 32))
    assert torch.allclose(hc_inj.float(), torch.full((4, 32), 2.0))

    # Indexer concat + PLE conv unsqueeze + attn_q untouched
    assert torch.equal(
        out["model.layers.3.self_attn.indexer.index_qk_proj.weight"],
        torch.cat([idx_q, idx_k], dim=0),
    )
    assert torch.equal(out["model.layers.1.ple.conv1d.weight"], ple_conv.unsqueeze(1))
    assert torch.equal(out["model.layers.3.self_attn.q_proj.weight"], attn_q)


def test_bake_ple_fp8_iq4nl_and_mmap_binding(tmp_path: Path):
    tools_dir = str(Path(__file__).resolve().parent.parent / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from bake_ple_fp8 import _load_c_lib, bake_ple_fp8
    from vllm.models.qwen4_exp.nvidia.ngram_embedding import _maps_entry

    # Build a synthetic IQ4_NL GGUF with 128 rows x 128 cols (4 blocks/row, 18 B/block = 72 B/row)
    num_rows, row_dim = 128, 128
    blocks_per_row = row_dim // 32
    rng = np.random.default_rng(42)
    raw_blocks = np.zeros((num_rows * blocks_per_row, 18), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.2, size=(num_rows * blocks_per_row,)).astype(np.float16)
    raw_blocks[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    raw_blocks[:, 2:] = rng.integers(0, 256, size=(num_rows * blocks_per_row, 16), dtype=np.uint8)
    raw_2d = raw_blocks.reshape(num_rows, blocks_per_row * 18)

    # Verify C IQ4_NL dequant matches gguf.dequantize exactly if gcc is available
    ref_f32 = gguf.dequantize(raw_2d, gguf.GGMLQuantizationType.IQ4_NL)
    c_lib = _load_c_lib()
    if c_lib is not None:
        out_f32 = np.empty((num_rows, row_dim), dtype=np.float32)
        c_lib.iq4nl_dequant(raw_2d.ctypes.data, out_f32.ctypes.data, num_rows * blocks_per_row)
        np.testing.assert_allclose(out_f32, ref_f32, rtol=0, atol=1e-6)
        c_amax = c_lib.iq4nl_amax(raw_2d.ctypes.data, num_rows * blocks_per_row)
        assert c_amax == pytest.approx(float(np.max(np.abs(ref_f32))), rel=1e-6)

    # Write synthetic GGUF file
    gguf_path = tmp_path / "ple_test.gguf"
    writer = gguf.GGUFWriter(str(gguf_path), "qwen4exp")
    writer.add_tensor(
        "per_layer_token_embd.weight",
        raw_2d,
        raw_shape=raw_2d.shape,
        raw_dtype=gguf.GGMLQuantizationType.IQ4_NL,
    )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    meta = bake_ple_fp8(gguf_path, tmp_path, chunk_rows=32, sample_rows=128)
    assert meta["num_rows"] == num_rows
    assert meta["row_dim"] == row_dim
    assert meta["bin_bytes"] == num_rows * row_dim
    assert meta["sampled_rel_rms_error"] < 0.05

    # Verify adapter mmap shards resolve via vLLM _maps_entry
    cfg = _make_config()
    cfg.split_ngram_parts = 4
    adapter = Qwen4ExpGGUFAdapter(cfg)
    adapter._ple_layer_indices = [1]
    adapter._ple_split_parts = 4
    adapter._ple_sidecar_dir = tmp_path
    adapter._ple_meta = meta
    adapter._ple_kv_buffers = {}

    emitted = dict(adapter._iter_ple_sidecar_weights())
    assert len([k for k in emitted if ".shard_" in k]) == 4
    s0 = emitted["model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"]
    s1 = emitted["model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"]
    assert s0.dtype == torch.float8_e4m3fn and s0.shape == (32, 128)
    p0, o0 = _maps_entry(s0.data_ptr())
    p1, o1 = _maps_entry(s1.data_ptr())
    assert Path(p0).resolve() == (tmp_path / "ple_fp8_table.bin").resolve()
    assert o1 - o0 == 32 * 128
    assert adapter._ple_mmap is not None
    adapter._ple_mmap.close()


def test_get_unquantized_modules_on_real_inventory(monkeypatch):
    from vllm_gguf_plugin import gguf_reader_cache

    data = json.loads(FIXTURE.read_text())
    type_names = {t["name"]: t["qname"] for t in data["unsloth_ud_iq4xs_1"]["tensors"]}
    monkeypatch.setattr(gguf_reader_cache, "tensor_type_names", lambda _p: type_names)

    cfg = _make_config()
    adapter = Qwen4ExpGGUFAdapter(cfg)
    monkeypatch.setattr(adapter, "_get_all_gguf_files", lambda _p: ["shard1.gguf"])
    gguf_to_hf = adapter.build_name_map(SimpleNamespace(hf_config=cfg))
    active_map = {k: v for k, v in gguf_to_hf.items() if k in type_names}

    weight_type_map = adapter.get_weight_type_map("shard1.gguf", active_map)
    unquantized = set(adapter.get_unquantized_modules(weight_type_map))

    for expected in (
        "model.layers.3.self_attn.indexer.index_qk_proj",
        "model.layers.1.ple.key_proj",
        "model.layers.1.ple.value_proj",
        "model.layers.0.mlp.gate",
        "model.layers.0.mlp.shared_expert_gate",
    ):
        assert expected in unquantized

    for quantized in (
        "model.layers.0.linear_attn.in_proj_qkv",
        "model.layers.0.linear_attn.in_proj_z",
        "model.layers.0.linear_attn.in_proj_b",
        "model.layers.0.linear_attn.in_proj_a",
        "model.layers.3.self_attn.q_proj",
        "model.layers.3.self_attn.k_proj",
        "model.layers.3.self_attn.v_proj",
    ):
        assert quantized not in unquantized
