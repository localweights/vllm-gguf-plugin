# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for direct GGUF-backed PLE disk offload."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch

from vllm_gguf_plugin.ple_gguf_offload import (
    clear_active_gguf_ple,
    dequant_gguf_ple_rows,
    find_gguf_ple,
    inspect_gguf_ple,
    install as install_ple_gguf_offload,
    register_active_gguf_ple,
)
from vllm_gguf_plugin.qwen4exp_config import detect_ple_sidecar_dtype, map_qwen4exp_config
from vllm_gguf_plugin.weights_adapter.qwen4exp import Qwen4ExpGGUFAdapter

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "qwen4exp_inventory.json"


def _make_config(ple_dtype: str | None = None):
    data = json.loads(FIXTURE.read_text())
    raw = data["unsloth_ud_iq4xs_1"]["kvs"]
    meta = {
        k: (
            {"__omitted_array__": v["__array_len__"]}
            if isinstance(v, dict) and "__array_len__" in v
            else v
        )
        for k, v in raw.items()
    }
    return map_qwen4exp_config(
        meta,
        ple_row_count=160003584,
        ple_embedding_dtype="bfloat16" if ple_dtype is None else ple_dtype,
    )


def _write_quantized_ple_gguf(
    path: Path,
    qtype: gguf.GGMLQuantizationType,
    num_rows: int = 128,
    row_dim: int = 128,
    seed: int = 123,
) -> tuple[np.ndarray, torch.Tensor]:
    rng = np.random.default_rng(seed)
    blocks_per_row = row_dim // 32
    try:
        data_f32 = rng.standard_normal((num_rows, row_dim), dtype=np.float32) * 0.25
        q_arr = gguf.quants.quantize(data_f32, qtype)
        raw_u8 = np.ascontiguousarray(q_arr.view(np.uint8).reshape(num_rows, -1))
    except NotImplementedError:
        blk_bytes = gguf.quants.GGML_QUANT_SIZES[qtype][1]
        raw_blk = np.empty((num_rows * blocks_per_row, blk_bytes), dtype=np.uint8)
        scales = rng.uniform(0.01, 0.25, size=(num_rows * blocks_per_row,)).astype(np.float16)
        raw_blk[:, :2] = scales.view(np.uint8).reshape(-1, 2)
        raw_blk[:, 2:] = rng.integers(
            0, 256, size=(num_rows * blocks_per_row, blk_bytes - 2), dtype=np.uint8
        )
        raw_u8 = np.ascontiguousarray(raw_blk.reshape(num_rows, blocks_per_row * blk_bytes))

    ref_bf16 = torch.from_numpy(
        np.ascontiguousarray(gguf.dequantize(raw_u8, qtype))
    ).to(torch.bfloat16)

    writer = gguf.GGUFWriter(str(path), "qwen4exp")
    writer.add_tensor(
        "per_layer_token_embd.weight",
        raw_u8,
        raw_shape=raw_u8.shape,
        raw_dtype=qtype,
    )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return raw_u8, ref_bf16


@pytest.mark.parametrize(
    "qtype",
    [
        gguf.GGMLQuantizationType.Q8_0,
        gguf.GGMLQuantizationType.Q5_0,
        gguf.GGMLQuantizationType.IQ4_NL,
        gguf.GGMLQuantizationType.Q4_0,
    ],
)
def test_dequant_gguf_ple_rows_matches_reference(tmp_path: Path, qtype: gguf.GGMLQuantizationType):
    gguf_path = tmp_path / f"ple_{qtype.name.lower()}-00002-of-00002.gguf"
    raw_u8, ref_bf16 = _write_quantized_ple_gguf(gguf_path, qtype, num_rows=64, row_dim=128)

    spec = inspect_gguf_ple(gguf_path)
    assert spec is not None
    assert spec.qtype_id == int(qtype)
    assert spec.num_rows == 64
    assert spec.row_dim == 128

    got_bf16 = dequant_gguf_ple_rows(torch.from_numpy(raw_u8), spec)
    assert got_bf16.dtype == torch.bfloat16
    assert torch.equal(got_bf16, ref_bf16)

    # Empty batch edge case
    empty_out = dequant_gguf_ple_rows(torch.empty((0, spec.row_bytes), dtype=torch.uint8), spec)
    assert empty_out.shape == (0, 128)
    assert empty_out.dtype == torch.bfloat16


def test_detect_ple_sidecar_dtype_prefers_meta_else_gguf(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("VLLM_GGUF_PLE_FP8_DIR", raising=False)
    assert detect_ple_sidecar_dtype([tmp_path]) is None

    s2 = tmp_path / "model-00002-of-00002.gguf"
    _write_quantized_ple_gguf(s2, gguf.GGMLQuantizationType.IQ4_NL, num_rows=32)

    assert find_gguf_ple([tmp_path]) is not None
    assert detect_ple_sidecar_dtype([tmp_path]) == "bfloat16"

    # Explicit sidecar metadata retains precedence when present.
    (tmp_path / "ple_fp8_meta.json").write_text(json.dumps({"dtype": "float8_e4m3fn"}))
    assert detect_ple_sidecar_dtype([tmp_path]) == "float8_e4m3fn"


def test_disk_offload_embedding_gather_direct_gguf(tmp_path: Path):
    from vllm.models.qwen4_exp.nvidia.ngram_embedding import (
        Qwen4ExpPLEDiskOffloadEmbedding,
    )

    install_ple_gguf_offload()
    clear_active_gguf_ple()

    num_rows, row_dim = 128, 128
    gguf_path = tmp_path / "model-00002-of-00002.gguf"
    _, ref_bf16 = _write_quantized_ple_gguf(
        gguf_path, gguf.GGMLQuantizationType.IQ4_NL, num_rows=num_rows, row_dim=row_dim
    )
    spec = inspect_gguf_ple(gguf_path)
    assert spec is not None

    class _FakeDiskEmb:
        def __init__(self, org_vocab_size: int, embedding_dim: int, max_tokens: int, heads: int):
            self.prefix = "model.layers.1.ple.ple_embedding.ngram_embedding"
            self.org_vocab_size = org_vocab_size
            self.embedding_dim = embedding_dim
            self.weight = torch.empty(0, embedding_dim, dtype=torch.bfloat16)
            host = torch.empty((max_tokens, heads, embedding_dim), dtype=torch.bfloat16)
            self._planes = {"weight": (torch.empty(0), host)}
            self._distinct_rows = {"weight": torch.empty_like(host).view(torch.uint8).flatten(0, 1)}
            self._dummy = False
            self._shards = {"weight": {}}
            self._shard_size = 0
            self._bound = False
            self._fds: dict[str, int] = {}
            self._sources: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        accept_checkpoint_shard = Qwen4ExpPLEDiskOffloadEmbedding.accept_checkpoint_shard
        bind_file_shards = Qwen4ExpPLEDiskOffloadEmbedding.bind_file_shards
        _gather_host_rows = Qwen4ExpPLEDiskOffloadEmbedding._gather_host_rows
        _read_rows = Qwen4ExpPLEDiskOffloadEmbedding._read_rows

    try:
        emb = _FakeDiskEmb(org_vocab_size=num_rows, embedding_dim=row_dim, max_tokens=8, heads=4)
        register_active_gguf_ple(spec, prefix=emb.prefix)

        shard_size = 32
        sentinel = torch.empty((shard_size, row_dim), dtype=torch.bfloat16)
        for idx in range(4):
            s = sentinel[:]
            s._gguf_ple_spec = spec
            emb.accept_checkpoint_shard(idx, s, shard_size, "weight")

        assert emb._shards == {"weight": {}}
        emb.bind_file_shards()
        assert emb._bound is True

        ids = torch.tensor(
            [
                [0, 5, 5, 127],
                [64, 1, 2, 3],
                [127, 65, 66, 0],
            ],
            dtype=torch.long,
        )
        emb._gather_host_rows(ids)
        host = emb._planes["weight"][1][:3]
        assert torch.equal(host, ref_bf16[ids])

        with pytest.raises(IndexError):
            emb._gather_host_rows(torch.tensor([[0, num_rows, 1, 2]], dtype=torch.long))
    finally:
        clear_active_gguf_ple()


def test_adapter_emits_gguf_ple_shards_without_sidecar(tmp_path: Path):
    gguf_path = tmp_path / "model-00002-of-00002.gguf"
    _write_quantized_ple_gguf(
        gguf_path, gguf.GGMLQuantizationType.Q5_0, num_rows=128, row_dim=128
    )
    spec = inspect_gguf_ple(gguf_path)
    assert spec is not None

    cfg = _make_config(ple_dtype=None)
    cfg.split_ngram_parts = 4
    adapter = Qwen4ExpGGUFAdapter(cfg)
    adapter.build_name_map(SimpleNamespace(hf_config=cfg))
    adapter._ple_gguf_spec = spec
    adapter._ple_kv_buffers = {}

    emitted = dict(adapter._iter_ple_gguf_weights())
    assert len(emitted) == 4
    for idx in range(4):
        key = f"model.layers.1.ple.ple_embedding.ngram_embedding.shard_{idx}.weight"
        assert key in emitted
        t = emitted[key]
        assert t.dtype == torch.bfloat16
        assert tuple(t.shape) == (32, 128)
        assert getattr(t, "_gguf_ple_spec", None) == spec
    clear_active_gguf_ple()


def test_page_cache_prewarm_guards_and_execution(tmp_path: Path, monkeypatch):
    from vllm_gguf_plugin import ple_gguf_offload as pgo

    if Path("/proc/meminfo").is_file():
        mem = pgo._mem_available_bytes()
        assert mem is not None and mem > 0

    gguf_path = tmp_path / "prewarm.gguf"
    payload = b"\xAB" * (17 * 1024 * 1024)
    gguf_path.write_bytes(payload)
    spec = pgo.GGUFPLESpec(
        gguf_path=str(gguf_path),
        tensor_name="per_layer_token_embd.weight",
        qtype_id=20,
        qtype_name="IQ4_NL",
        num_rows=len(payload) // 72,
        row_dim=128,
        data_offset=0,
        row_bytes=72,
    )

    monkeypatch.setenv("VLLM_GGUF_PLE_PREWARM", "0")
    assert pgo._maybe_start_page_cache_prewarm(spec) is None

    monkeypatch.setenv("VLLM_GGUF_PLE_PREWARM", "1")
    monkeypatch.setattr(pgo, "_mem_available_bytes", lambda: 1024 * 1024)
    assert pgo._maybe_start_page_cache_prewarm(spec) is None

    monkeypatch.setenv("VLLM_GGUF_PLE_PREWARM", "force")
    t = pgo._maybe_start_page_cache_prewarm(spec)
    assert t is not None
    t.join(timeout=10)
    assert not t.is_alive()
