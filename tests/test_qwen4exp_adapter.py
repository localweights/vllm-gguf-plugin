# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for Qwen4ExpGGUFAdapter and tools/bake_ple_fp8.py."""

from __future__ import annotations

import json
import mmap
import os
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


def test_bake_ple_bf16_and_mmap_binding(tmp_path: Path, monkeypatch):
    tools_dir = str(Path(__file__).resolve().parent.parent / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from bake_ple_fp8 import bake_ple_fp8
    from vllm.models.qwen4_exp.nvidia.ngram_embedding import _maps_entry

    num_rows, row_dim = 128, 128
    blocks_per_row = row_dim // 32
    rng = np.random.default_rng(77)
    raw_blocks = np.zeros((num_rows * blocks_per_row, 18), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.2, size=(num_rows * blocks_per_row,)).astype(np.float16)
    raw_blocks[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    raw_blocks[:, 2:] = rng.integers(0, 256, size=(num_rows * blocks_per_row, 16), dtype=np.uint8)
    raw_2d = raw_blocks.reshape(num_rows, blocks_per_row * 18)

    gguf_path = tmp_path / "ple_bf16_test.gguf"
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

    meta = bake_ple_fp8(
        gguf_path,
        tmp_path,
        chunk_rows=32,
        sample_rows=128,
        dtype="bfloat16",
    )
    assert meta["dtype"] == "bfloat16"
    assert meta["bin_file"] == "ple_bf16_table.bin"
    assert meta["weight_scale"] is None
    assert meta["bin_bytes"] == num_rows * row_dim * 2
    assert meta["sampled_rel_rms_error"] < 0.005

    cfg = _make_config()
    cfg.split_ngram_parts = 4
    cfg.ple_embedding_dtype = "bfloat16"
    adapter = Qwen4ExpGGUFAdapter(cfg)

    monkeypatch.setenv("VLLM_GGUF_PLE_FP8_DIR", str(tmp_path))
    found_bin, found_meta = adapter._find_ple_sidecar(str(gguf_path), type("MC", (), {"hf_config_path": None, "model": str(gguf_path)})())
    assert found_bin.name == "ple_bf16_table.bin"
    assert found_meta["dtype"] == "bfloat16"

    adapter._ple_layer_indices = [1]
    adapter._ple_split_parts = 4
    adapter._ple_sidecar_dir = tmp_path
    adapter._ple_meta = found_meta
    adapter._ple_kv_buffers = {}

    emitted = dict(adapter._iter_ple_sidecar_weights())
    assert len([k for k in emitted if ".shard_" in k]) == 4
    assert not any(k.endswith(".weight_scale") for k in emitted)

    s0 = emitted["model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"]
    s1 = emitted["model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"]
    assert s0.dtype == torch.bfloat16 and s0.shape == (32, 128)
    p0, o0 = _maps_entry(s0.data_ptr())
    p1, o1 = _maps_entry(s1.data_ptr())
    assert Path(p0).resolve() == (tmp_path / "ple_bf16_table.bin").resolve()
    assert o1 - o0 == 32 * 128 * 2
    assert adapter._ple_mmap is not None
    adapter._ple_mmap.close()
    if adapter._ple_fd is not None:
        os.close(adapter._ple_fd)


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


def test_qwen4exp_mtp_matches_and_name_map(monkeypatch):
    from vllm_gguf_plugin import gguf_reader_cache

    data = json.loads(FIXTURE.read_text())
    type_names = {t["name"]: t["qname"] for t in data["unsloth_ud_iq4xs_1"]["tensors"]}
    blk40 = {n for n in type_names if n.startswith("blk.40.")}
    assert len(blk40) == 30

    monkeypatch.setattr(gguf_reader_cache, "tensor_names", lambda _p: set(type_names))
    monkeypatch.setattr(gguf_reader_cache, "tensor_type_names", lambda _p: type_names)

    cfg = _make_config()
    cfg.model_type = "qwen4_exp_mtp"
    assert Qwen4ExpGGUFAdapter.matches(cfg)

    adapter = Qwen4ExpGGUFAdapter(cfg)
    monkeypatch.setattr(adapter, "_get_all_gguf_files", lambda _p: ["shard1.gguf"])
    monkeypatch.setattr(adapter, "patch_hf_config", lambda _p, hc: hc)

    mc = SimpleNamespace(hf_config=cfg)
    gguf_to_hf = adapter.build_name_map(mc)
    assert set(gguf_to_hf.keys()) == blk40
    assert "token_embd.weight" not in gguf_to_hf
    assert "output.weight" not in gguf_to_hf

    spec = adapter.prepare_loading("shard1.gguf", mc)
    unq = set(spec.unquantized_modules)
    for expected in (
        "mtp.layers.0.self_attn.indexer.index_qk_proj",
        "mtp.layers.40.self_attn.indexer.index_qk_proj",
        "mtp.layers.0.mlp.gate",
        "mtp.layers.40.mlp.gate",
        "mtp.layers.0.mlp.shared_expert_gate",
        "mtp.layers.40.mlp.shared_expert_gate",
    ):
        assert expected in unq


def test_qwen4exp_mtp_map_weights_round_trip():
    from vllm_gguf_plugin.weights_adapter.qwen4exp import _P_MTP_EH

    cfg = _make_config()
    cfg.model_type = "qwen4_exp_mtp"
    adapter = Qwen4ExpGGUFAdapter(cfg)
    adapter.build_name_map(SimpleNamespace(hf_config=cfg))

    eh_raw = torch.randint(0, 256, (2048, 2816), dtype=torch.uint8)
    enorm = torch.full((2048,), 1.15, dtype=torch.float32)
    hnorm = torch.full((8192,), 1.66, dtype=torch.float32)
    hc_head_norm = torch.full((8192,), 5.18, dtype=torch.float32)
    hc_arr = np.concatenate(
        [np.ones((256, 32), dtype=np.float32), np.full((4, 32), 2.0, dtype=np.float32)],
        axis=0,
    )
    hc_raw = gguf.quants.quantize(hc_arr, gguf.GGMLQuantizationType.Q8_0)
    idx_q = torch.randn(16, 32, dtype=torch.bfloat16)
    idx_k = torch.randn(4, 32, dtype=torch.bfloat16)

    inp = [
        (f"{_P_MTP_EH}qweight_type", torch.tensor(int(gguf.GGMLQuantizationType.Q5_K))),
        (f"{_P_MTP_EH}qweight", eh_raw),
        ("mtp.pre_fc_norm_embedding.weight", enorm),
        ("mtp.pre_fc_norm_hidden.weight", hnorm),
        ("mtp.hyper_connection_mixer.hc_norm.weight", hc_head_norm),
        (f"{_P_HC_DOWN_INJ}mtp.0.attn.qweight_type", torch.tensor(int(gguf.GGMLQuantizationType.Q8_0))),
        (f"{_P_HC_DOWN_INJ}mtp.0.attn.qweight", torch.from_numpy(hc_raw)),
        (f"{_P_HC_DOWN_INJ}mtp.0.mlp.qweight_type", torch.tensor(int(gguf.GGMLQuantizationType.Q8_0))),
        (f"{_P_HC_DOWN_INJ}mtp.0.mlp.qweight", torch.from_numpy(hc_raw)),
        (f"{_P_IDX_Q}mtp.0.weight", idx_q),
        (f"{_P_IDX_K}mtp.0.weight", idx_k),
    ]
    out = dict(adapter.map_weights(inp))

    assert out["mtp.fc_embedding.qweight"].shape == (2048, 1408)
    assert out["mtp.fc_hidden.qweight"].shape == (2048, 1408)
    assert torch.equal(out["mtp.fc_embedding.qweight"], eh_raw[:, :1408])
    assert torch.equal(out["mtp.fc_hidden.qweight"], eh_raw[:, 1408:])
    assert int(out["mtp.fc_embedding.qweight_type"].item()) == int(gguf.GGMLQuantizationType.Q5_K)
    assert int(out["mtp.fc_hidden.qweight_type"].item()) == int(gguf.GGMLQuantizationType.Q5_K)

    assert torch.allclose(out["mtp.pre_fc_norm_embedding.weight"], torch.full((2048,), 0.15))
    assert torch.allclose(out["mtp.pre_fc_norm_hidden.weight"], torch.full((8192,), 0.66))
    assert torch.allclose(out["mtp.hyper_connection_mixer.hc_norm.weight"], torch.full((8192,), 4.18))
    assert torch.allclose(out["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"].float(), torch.ones(256, 32))
    assert torch.allclose(out["mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"].float(), torch.full((4, 32), 2.0))
    assert torch.equal(out["mtp.layers.0.self_attn.indexer.index_qk_proj.weight"], torch.cat([idx_q, idx_k], dim=0))


def test_qwen4exp_mtp_placeholder_sharing(monkeypatch):
    import torch.nn as nn
    from vllm.config import speculative as spec
    from vllm.models.qwen4_exp.nvidia import mtp as q4
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eu
    import vllm_gguf_plugin.mtp_enable as mtp_enable
    from vllm_gguf_plugin.weights_adapter import default as wa

    allocs = []

    class FakePred(nn.Module):
        def __init__(self, *, vllm_config, prefix=""):
            super().__init__()
            self.embed_tokens = q4.VocabParallelEmbedding(64, 16)

    class FakeQ4MTP(nn.Module):
        def __init__(self, *, vllm_config, prefix=""):
            super().__init__()
            self.model = FakePred(vllm_config=vllm_config)
            self.lm_head = q4.ParallelLMHead(64, 16)

    monkeypatch.setattr(q4, "VocabParallelEmbedding", lambda *a, **k: (allocs.append("embed"), nn.Embedding(64, 16))[1])
    monkeypatch.setattr(q4, "ParallelLMHead", lambda *a, **k: (allocs.append("lm_head"), nn.Linear(16, 64))[1])
    monkeypatch.setattr(q4, "Qwen4ExpMultiTokenPredictor", FakePred)
    monkeypatch.setattr(q4, "Qwen4ExpMTP", FakeQ4MTP)
    monkeypatch.setattr(q4, "_gguf_mtp_placeholder_patched", False, raising=False)
    monkeypatch.setattr(eu, "_gguf_mtp_log_patched", False, raising=False)
    monkeypatch.setattr(eu, "maybe_share_target_embed", eu.maybe_share_target_embed)
    monkeypatch.setattr(eu, "in_single_pp_stage", lambda: True)
    monkeypatch.setattr(spec.SpeculativeConfig, "_gguf_mtp_patched", False, raising=False)
    monkeypatch.setattr(spec.SpeculativeConfig, "hf_config_override", spec.SpeculativeConfig.hf_config_override)
    monkeypatch.setattr(spec.SpeculativeConfig, "__post_init__", spec.SpeculativeConfig.__post_init__)
    monkeypatch.setattr(wa.GGUFWeightsAdapter, "_gguf_mtp_namemap_patched", False, raising=False)
    monkeypatch.setattr(wa.GGUFWeightsAdapter, "build_name_map", wa.GGUFWeightsAdapter.build_name_map)
    mtp_enable.install()

    gguf_vc = SimpleNamespace(quant_config=SimpleNamespace(get_name=lambda: "gguf"), load_config=None)
    draft = q4.Qwen4ExpMTP(vllm_config=gguf_vc)
    assert allocs == []

    target_inner = nn.Module()
    target_inner.embed_tokens = nn.Embedding(64, 16)
    eu.maybe_share_target_embed(draft, draft.model, target_inner)
    assert draft.model.embed_tokens is target_inner.embed_tokens


def test_qwen4exp_mtp_signature_and_draft_unquantized(monkeypatch):
    import inspect
    from vllm.config import speculative as spec
    from vllm.models.qwen4_exp.nvidia import mtp as q4
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eu
    import vllm_gguf_plugin.mtp_enable as mtp_enable
    from vllm_gguf_plugin.weights_adapter import default as wa

    class FakePred:
        def __init__(self, *, vllm_config, prefix=""):
            self.vllm_config = vllm_config

    class FakeQ4MTP:
        packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

        def __init__(self, *, vllm_config, prefix=""):
            self.vllm_config = vllm_config

    def fake_make_draft(vllm_config, mtp_start_layer_idx, num_mtp_layers):
        return SimpleNamespace(
            quant_config=SimpleNamespace(get_name=lambda: "gguf", unquantized_modules=[]),
            load_config=None,
        )

    monkeypatch.setattr(q4, "Qwen4ExpMultiTokenPredictor", FakePred)
    monkeypatch.setattr(q4, "Qwen4ExpMTP", FakeQ4MTP)
    monkeypatch.setattr(q4, "_make_draft_vllm_config", fake_make_draft)
    monkeypatch.setattr(q4, "_gguf_mtp_placeholder_patched", False, raising=False)
    monkeypatch.setattr(eu, "_gguf_mtp_log_patched", False, raising=False)
    monkeypatch.setattr(eu, "maybe_share_target_embed", eu.maybe_share_target_embed)
    monkeypatch.setattr(spec.SpeculativeConfig, "_gguf_mtp_patched", False, raising=False)
    monkeypatch.setattr(spec.SpeculativeConfig, "hf_config_override", spec.SpeculativeConfig.hf_config_override)
    monkeypatch.setattr(spec.SpeculativeConfig, "__post_init__", spec.SpeculativeConfig.__post_init__)
    monkeypatch.setattr(wa.GGUFWeightsAdapter, "_gguf_mtp_namemap_patched", False, raising=False)
    monkeypatch.setattr(wa.GGUFWeightsAdapter, "build_name_map", wa.GGUFWeightsAdapter.build_name_map)
    mtp_enable.install()

    sig = inspect.signature(q4.Qwen4ExpMTP.__init__)
    assert "vllm_config" in sig.parameters
    assert "prefix" in sig.parameters

    src_vc = SimpleNamespace(
        quant_config=SimpleNamespace(
            get_name=lambda: "gguf",
            unquantized_modules=[
                "mtp.layers.40.mlp.gate",
                "mtp.layers.40.mlp.shared_expert_gate",
                "mtp.layers.40.self_attn.indexer.index_qk_proj",
            ],
        ),
        load_config=None,
    )
    draft_vc = q4._make_draft_vllm_config(src_vc, 40, 1)
    assert draft_vc.quant_config.unquantized_modules == [
        "mtp.layers.40.mlp.gate",
        "mtp.layers.40.mlp.shared_expert_gate",
        "mtp.layers.40.self_attn.indexer.index_qk_proj",
    ]

    # When upstream get_draft_quant_config returns None (draft_model_config.quantization is None),
    # _make_draft_vllm_config wrapper creates a GGUFConfig and applies configure_quant_config.
    monkeypatch.setattr(
        q4,
        "_make_draft_vllm_config",
        lambda vc, s, n: SimpleNamespace(quant_config=None, load_config=None),
    )
    monkeypatch.setattr(q4, "_gguf_mtp_placeholder_patched", False, raising=False)
    monkeypatch.setattr(eu, "_gguf_mtp_log_patched", False, raising=False)
    monkeypatch.setattr(spec.SpeculativeConfig, "_gguf_mtp_patched", False, raising=False)
    monkeypatch.setattr(wa.GGUFWeightsAdapter, "_gguf_mtp_namemap_patched", False, raising=False)
    # Restore outer fake_make_draft behavior on wrapped none-returning func:
    # install wraps q4._make_draft_vllm_config directly.
    mtp_enable.install()
    draft_vc_none = q4._make_draft_vllm_config(src_vc, 40, 1)
    from vllm_gguf_plugin.quantization.config import GGUFConfig

    assert isinstance(draft_vc_none.quant_config, GGUFConfig)
    assert draft_vc_none.quant_config.unquantized_modules == [
        "mtp.layers.40.mlp.gate",
        "mtp.layers.40.mlp.shared_expert_gate",
        "mtp.layers.40.self_attn.indexer.index_qk_proj",
    ]
    assert draft_vc_none.quant_config.packed_modules_mapping == {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"]
    }


def test_gguf_linear_apply_flattens_3d_input(monkeypatch):
    import vllm_gguf_plugin.quantization as qpkg
    from vllm_gguf_plugin.quantization.config import GGUFConfig
    from vllm_gguf_plugin.quantization.linear import GGUFLinearMethod

    seen_shapes = []

    def fake_fused(x, qweight, wtype):
        seen_shapes.append(tuple(x.shape))
        return torch.zeros((x.shape[0], 8), dtype=x.dtype, device=x.device)

    monkeypatch.setattr(qpkg, "fused_mul_mat_gguf", fake_fused)
    method = GGUFLinearMethod(GGUFConfig())
    layer = SimpleNamespace(
        qweight=SimpleNamespace(shard_id=[]),
        qweight_type=SimpleNamespace(weight_type=13),
    )
    x = torch.randn(3, 4, 16, dtype=torch.bfloat16)
    out = method.apply(layer, x)
    assert seen_shapes == [(12, 16)]
    assert tuple(out.shape) == (3, 4, 8)


def test_qwen4exp_skips_indexer_when_indexer_n_heads_is_none():
    data = json.loads(FIXTURE.read_text())
    cfg = _make_config()
    cfg.indexer_n_heads = None

    # Main model map
    adapter = Qwen4ExpGGUFAdapter(cfg)
    gguf_to_hf = adapter.build_name_map(SimpleNamespace(hf_config=cfg))
    assert not any(".indexer." in k for k in gguf_to_hf)
    assert adapter._indexer_pairs_by_layer == {}
    assert not any(
        k.startswith(_P_IDX_Q) or k.startswith(_P_IDX_K) for k in adapter._virtual_targets
    )

    # Real inventory partition succeeds with skip_indexer=True and fails without it
    s1_names = {t["name"] for t in data["unsloth_ud_iq4xs_1"]["tensors"]}
    s2_names = {t["name"] for t in data["unsloth_ud_iq4xs_2"]["tensors"]}
    all_names = s1_names | s2_names
    active_map = {k: v for k, v in gguf_to_hf.items() if k in all_names}
    skipped = partition_unmapped_gguf_tensors(
        all_names, set(active_map.keys()), 40, "qwen4exp", skip_indexer=True
    )
    assert skipped == sum(1 for n in s1_names if n.startswith("blk.40.")) == 30

    with pytest.raises(GGUFUnmappedTensorError):
        partition_unmapped_gguf_tensors(
            all_names, set(active_map.keys()), 40, "qwen4exp", skip_indexer=False
        )
    with pytest.raises(GGUFUnmappedTensorError):
        partition_unmapped_gguf_tensors(
            all_names | {"blk.0.mystery_tensor.weight"},
            set(active_map.keys()),
            40,
            "qwen4exp",
            skip_indexer=True,
        )

    # MTP draft map
    cfg.model_type = "qwen4_exp_mtp"
    mtp_adapter = Qwen4ExpGGUFAdapter(cfg)
    mtp_map = mtp_adapter.build_name_map(SimpleNamespace(hf_config=cfg))
    assert not any(".indexer." in k for k in mtp_map)
    assert not any(
        k.startswith(_P_IDX_Q) or k.startswith(_P_IDX_K)
        for k in mtp_adapter._virtual_targets
    )
