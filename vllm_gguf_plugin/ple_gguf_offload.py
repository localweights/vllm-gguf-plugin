# SPDX-License-Identifier: Apache-2.0
"""Direct GGUF-backed PLE disk offload (Q8_0 / Q5_0 / IQ4_NL / Q4_0 -> BF16).

Eliminates the separate ``ple_fp8_table.bin`` / ``ple_bf16_table.bin`` sidecar by
reading quantized ``per_layer_token_embd.weight`` rows directly from the GGUF
shard via ``posix_fadvise`` + ``preadv`` and dequantizing only the unique active
rows per batch to pinned BF16 host staging memory.
"""

from __future__ import annotations

import mmap
import os
import threading
import time
import weakref
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gguf
import torch
from vllm.logger import init_logger

from . import gguf_reader_cache

logger = init_logger("vllm.gguf_plugin." + __name__.rsplit(".", 1)[-1])

_DEFAULT_TENSOR_NAME = "per_layer_token_embd.weight"

# (ggml_type_name, block_size, type_bytes)
_SUPPORTED_QTYPES: dict[int, tuple[str, int, int]] = {
    int(gguf.GGMLQuantizationType.F32): ("F32", 1, 4),
    int(gguf.GGMLQuantizationType.F16): ("F16", 1, 2),
    int(gguf.GGMLQuantizationType.BF16): ("BF16", 1, 2),
    int(gguf.GGMLQuantizationType.Q4_0): ("Q4_0", 32, 18),
    int(gguf.GGMLQuantizationType.Q5_0): ("Q5_0", 32, 22),
    int(gguf.GGMLQuantizationType.Q8_0): ("Q8_0", 32, 34),
    int(gguf.GGMLQuantizationType.IQ4_NL): ("IQ4_NL", 32, 18),
}

_BIT_SHIFTS_0_7 = torch.arange(8, dtype=torch.uint8).view(1, 1, 8)
_IQ4_NL_LUT = torch.tensor(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=torch.float32,
)

_LOCK = threading.RLock()
_ACTIVE_SPECS: dict[str, GGUFPLESpec] = {}
_INSTALLED = False


@dataclass(frozen=True)
class GGUFPLESpec:
    """Descriptor for a compressed PLE embedding table inside a GGUF file."""

    gguf_path: str
    tensor_name: str
    qtype_id: int
    qtype_name: str
    num_rows: int
    row_dim: int
    data_offset: int
    row_bytes: int


def inspect_gguf_ple(
    gguf_path: str | Path,
    tensor_name: str = _DEFAULT_TENSOR_NAME,
) -> GGUFPLESpec | None:
    """Return a ``GGUFPLESpec`` if *gguf_path* contains a supported PLE tensor."""
    path = Path(gguf_path)
    if not path.is_file():
        return None
    reader = gguf_reader_cache.get_reader(str(path))
    for tensor in reader.tensors:
        if tensor.name != tensor_name:
            continue
        qtype_id = int(tensor.tensor_type)
        info = _SUPPORTED_QTYPES.get(qtype_id)
        if info is None or len(tensor.shape) != 2:
            return None
        qtype_name, block_size, type_bytes = info
        row_dim = int(tensor.shape[0])
        num_rows = int(tensor.shape[1])
        if row_dim <= 0 or num_rows <= 0 or row_dim % block_size != 0:
            return None
        row_bytes = (row_dim // block_size) * type_bytes
        if int(tensor.n_bytes) < num_rows * row_bytes:
            return None
        return GGUFPLESpec(
            gguf_path=os.path.realpath(str(path)),
            tensor_name=tensor_name,
            qtype_id=qtype_id,
            qtype_name=qtype_name,
            num_rows=num_rows,
            row_dim=row_dim,
            data_offset=int(tensor.data_offset),
            row_bytes=row_bytes,
        )
    return None


def find_gguf_ple(
    search_paths: Iterable[str | Path],
    tensor_name: str = _DEFAULT_TENSOR_NAME,
) -> GGUFPLESpec | None:
    """Scan GGUF files/directories for a direct-offload PLE tensor.

    Searches files in reverse filename order inside directories so split shard 2
    (``*-00002-of-00002.gguf``, tiny header, no tokenizer array) is checked before
    shard 1.
    """
    candidates: list[str] = []
    seen: set[str] = set()
    for item in search_paths:
        if not item:
            continue
        p = Path(item)
        if p.is_file():
            files = [p] if p.suffix.lower() == ".gguf" else []
        elif p.is_dir():
            files = sorted(p.glob("*.gguf"), key=lambda f: f.name, reverse=True)
        else:
            continue
        for f in files:
            real = os.path.realpath(str(f))
            if real not in seen:
                seen.add(real)
                candidates.append(real)

    for gf in candidates:
        spec = inspect_gguf_ple(gf, tensor_name=tensor_name)
        if spec is not None:
            return spec
    return None


def dequant_gguf_ple_rows(
    raw_bytes: torch.Tensor,
    spec: GGUFPLESpec,
    out_bf16: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized CPU dequantization of raw GGUF PLE rows into ``torch.bfloat16``.

    Args:
        raw_bytes: ``uint8`` CPU tensor of shape ``(n_rows, spec.row_bytes)``.
        spec: GGUF PLE descriptor matching the row layout of ``raw_bytes``.
        out_bf16: Optional preallocated ``torch.bfloat16`` tensor of shape
            ``(n_rows, spec.row_dim)`` to fill in-place.
    """
    n_rows = raw_bytes.shape[0]
    row_dim = spec.row_dim
    if out_bf16 is None:
        out_bf16 = torch.empty((n_rows, row_dim), dtype=torch.bfloat16)
    if n_rows == 0:
        return out_bf16

    qid = spec.qtype_id
    if qid == int(gguf.GGMLQuantizationType.BF16):
        out_bf16.copy_(raw_bytes.contiguous().view(torch.bfloat16).view(n_rows, row_dim))
        return out_bf16
    if qid == int(gguf.GGMLQuantizationType.F16):
        out_bf16.copy_(
            raw_bytes.contiguous().view(torch.float16).view(n_rows, row_dim).to(torch.bfloat16)
        )
        return out_bf16
    if qid == int(gguf.GGMLQuantizationType.F32):
        out_bf16.copy_(
            raw_bytes.contiguous().view(torch.float32).view(n_rows, row_dim).to(torch.bfloat16)
        )
        return out_bf16

    blocks_per_row = row_dim // 32
    _, _, type_bytes = _SUPPORTED_QTYPES[qid]
    blk = raw_bytes.contiguous().view(n_rows * blocks_per_row, type_bytes)
    d = blk[:, :2].contiguous().view(torch.float16).to(torch.float32)

    if qid == int(gguf.GGMLQuantizationType.Q8_0):
        vals = blk[:, 2:].view(torch.int8).to(torch.float32)
    elif qid == int(gguf.GGMLQuantizationType.Q5_0):
        qh_bits = (
            (blk[:, 2:6].unsqueeze(-1) >> _BIT_SHIFTS_0_7) & 1
        ).reshape(-1, 32)
        qs = blk[:, 6:]
        ql = torch.cat((qs & 0x0F, qs >> 4), dim=1)
        vals = ((ql | (qh_bits << 4)).to(torch.int16) - 16).to(torch.float32)
    elif qid == int(gguf.GGMLQuantizationType.Q4_0):
        qs = blk[:, 2:]
        q = torch.cat((qs & 0x0F, qs >> 4), dim=1).to(torch.int16) - 8
        vals = q.to(torch.float32)
    elif qid == int(gguf.GGMLQuantizationType.IQ4_NL):
        qs = blk[:, 2:]
        idx = torch.cat((qs & 0x0F, qs >> 4), dim=1).to(torch.long)
        vals = _IQ4_NL_LUT[idx]
    else:
        raise ValueError(f"Unsupported GGUF PLE quantization type id={qid}")

    deq = (d * vals).view(n_rows, row_dim).to(torch.bfloat16)
    out_bf16.copy_(deq)
    return out_bf16


def register_active_gguf_ple(spec: GGUFPLESpec, prefix: str | None = None) -> None:
    """Register the active GGUF PLE spec for ``Qwen4ExpPLEDiskOffloadEmbedding``."""
    with _LOCK:
        _ACTIVE_SPECS["__default__"] = spec
        if prefix:
            _ACTIVE_SPECS[prefix] = spec


def get_active_gguf_ple(prefix: str | None = None) -> GGUFPLESpec | None:
    """Look up a registered GGUF PLE spec by embedding prefix or default slot."""
    with _LOCK:
        if prefix and prefix in _ACTIVE_SPECS:
            return _ACTIVE_SPECS[prefix]
        return _ACTIVE_SPECS.get("__default__")


def clear_active_gguf_ple() -> None:
    """Clear registered specs (primarily for test isolation)."""
    with _LOCK:
        _ACTIVE_SPECS.clear()


def _close_fd(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _mem_available_bytes() -> int | None:
    """Return Linux ``MemAvailable`` in bytes, or ``None`` if unavailable."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        return None
    return None


def _maybe_start_page_cache_prewarm(spec: GGUFPLESpec) -> threading.Thread | None:
    """Sequentially read compressed PLE bytes into the OS page cache in background."""
    mode = os.environ.get("VLLM_GGUF_PLE_PREWARM", "1").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return None

    tensor_bytes = spec.num_rows * spec.row_bytes
    if tensor_bytes < 16 * 1024 * 1024:
        return None

    if mode != "force":
        mem_avail = _mem_available_bytes()
        if mem_avail is not None and tensor_bytes > int(0.85 * mem_avail):
            logger.info(
                "Skipping GGUF PLE page-cache prewarm (%.2f GB > 85%% of %.2f GB MemAvailable)",
                tensor_bytes / 1e9,
                mem_avail / 1e9,
            )
            return None

    def _prewarm() -> None:
        t0 = time.monotonic()
        chunk_bytes = 8 * 1024 * 1024
        buf = bytearray(chunk_bytes)
        mv = memoryview(buf)
        pos = spec.data_offset
        end = spec.data_offset + tensor_bytes
        pfd = os.open(spec.gguf_path, os.O_RDONLY)
        try:
            while pos < end:
                to_read = min(chunk_bytes, end - pos)
                n = os.preadv(pfd, [mv[:to_read]], pos)
                if n <= 0:
                    break
                pos += n
        finally:
            os.close(pfd)
        dt = max(time.monotonic() - t0, 1e-6)
        logger.info(
            "Prewarmed GGUF PLE page cache (%s): %.2f GB in %.2fs",
            spec.qtype_name,
            (pos - spec.data_offset) / 1e9,
            dt,
        )

    thread = threading.Thread(
        target=_prewarm, name="gguf-ple-prewarm", daemon=True
    )
    thread.start()
    return thread


def install() -> None:
    """Patch ``Qwen4ExpPLEDiskOffloadEmbedding`` for direct compressed GGUF reads."""
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        from vllm.models.qwen4_exp.nvidia.ngram_embedding import (
            Qwen4ExpPLEDiskOffloadEmbedding,
        )
    except ImportError:
        return

    if getattr(Qwen4ExpPLEDiskOffloadEmbedding, "_gguf_direct_ple_patched", False):
        _INSTALLED = True
        return

    orig_accept = Qwen4ExpPLEDiskOffloadEmbedding.accept_checkpoint_shard
    orig_bind = Qwen4ExpPLEDiskOffloadEmbedding.bind_file_shards
    orig_gather = Qwen4ExpPLEDiskOffloadEmbedding._gather_host_rows

    def _accept_checkpoint_shard(
        self: Any,
        shard_index: int,
        loaded_weight: torch.Tensor,
        shard_size: int,
        name: str,
    ) -> None:
        spec = getattr(loaded_weight, "_gguf_ple_spec", None) or get_active_gguf_ple(
            getattr(self, "prefix", None)
        )
        if spec is None:
            orig_accept(self, shard_index, loaded_weight, shard_size, name)
            return

        if self._bound:
            raise RuntimeError("PLE disk offload does not support weight reload")
        if name != "weight":
            raise ValueError(
                f"Direct GGUF PLE offload only supports 'weight', got '{name}'"
            )
        dtype = getattr(self, name).dtype
        if loaded_weight.dtype != dtype:
            raise ValueError(
                f"PLE shard {name} dtype {loaded_weight.dtype} must match embedding dtype {dtype}"
            )
        shard_rows = getattr(self, "_gguf_shard_rows", None)
        if shard_rows is None:
            shard_rows = {}
            self._gguf_shard_rows = shard_rows
        if shard_index in shard_rows:
            raise ValueError(f"Duplicate PLE embedding shard {shard_index} {name}")
        shard_rows[shard_index] = int(loaded_weight.shape[0])
        self._gguf_ple_spec = spec
        self._shard_size = shard_size

    def _bind_file_shards(self: Any) -> None:
        spec: GGUFPLESpec | None = getattr(self, "_gguf_ple_spec", None)
        if spec is None:
            orig_bind(self)
            return
        if self._bound or self._dummy:
            self._bound = True
            return

        shard_rows: dict[int, int] = getattr(self, "_gguf_shard_rows", {})
        total_rows = sum(shard_rows.values())
        if total_rows != self.org_vocab_size:
            raise ValueError(
                f"PLE weight shards cover {total_rows} of {self.org_vocab_size} rows"
            )
        if spec.num_rows < self.org_vocab_size or spec.row_dim != self.embedding_dim:
            raise ValueError(
                f"GGUF PLE tensor shape ({spec.num_rows}, {spec.row_dim}) incompatible "
                f"with expected ({self.org_vocab_size}, {self.embedding_dim})"
            )

        fd = os.open(spec.gguf_path, os.O_RDONLY)
        weakref.finalize(self, _close_fd, fd)
        self._gguf_fd = fd
        self._fds = {spec.gguf_path: fd}
        max_distinct = next(iter(self._distinct_rows.values())).shape[0]
        self._gguf_raw_buf = torch.empty(
            (max_distinct, spec.row_bytes), dtype=torch.uint8
        )
        shard_rows.clear()
        self._bound = True
        logger.info(
            "Bound direct GGUF PLE offload (%s): path=%s rows=%d dim=%d row_bytes=%d",
            spec.qtype_name,
            spec.gguf_path,
            spec.num_rows,
            spec.row_dim,
            spec.row_bytes,
        )
        _maybe_start_page_cache_prewarm(spec)

    def _gather_host_rows(self: Any, ids: torch.Tensor) -> None:
        spec: GGUFPLESpec | None = getattr(self, "_gguf_ple_spec", None)
        if spec is None:
            orig_gather(self, ids)
            return

        num_tokens = ids.shape[0]
        if not self._fds:
            for _, host in self._planes.values():
                host[:num_tokens].view(torch.uint8).zero_()
            return

        ids_u, inverse = ids.flatten().unique(return_inverse=True)
        n_unique = int(ids_u.numel())
        if n_unique and not 0 <= int(ids_u[0]) <= int(ids_u[-1]) < self.org_vocab_size:
            raise IndexError(f"PLE id out of range for {self.org_vocab_size} rows")

        row_bytes = spec.row_bytes
        raw_buf = self._gguf_raw_buf[:n_unique]
        if n_unique:
            fd = self._gguf_fd
            offsets = spec.data_offset + ids_u.to(torch.int64) * row_bytes
            page = mmap.PAGESIZE
            first = offsets // page
            last = (offsets + row_bytes - 1) // page
            run = torch.ones_like(first, dtype=torch.bool)
            if n_unique > 1:
                run[1:] = first[1:] > (last[:-1] + 1)
            for lo, hi in zip(first[run].tolist(), last[run.roll(-1)].tolist()):
                os.posix_fadvise(
                    fd, lo * page, (hi - lo + 1) * page, os.POSIX_FADV_WILLNEED
                )

            raw_np = raw_buf.numpy()
            off_list = offsets.tolist()
            # Coalesce contiguous row ids to reduce preadv syscall count.
            id_list = ids_u.tolist()
            i = 0
            while i < n_unique:
                j = i + 1
                while j < n_unique and id_list[j] == id_list[j - 1] + 1:
                    j += 1
                expected = (j - i) * row_bytes
                span = raw_np[i:j].reshape(-1)
                if os.preadv(fd, [span], off_list[i]) != expected:
                    raise ValueError(
                        f"GGUF PLE file {spec.gguf_path} truncated at offset {off_list[i]}"
                    )
                i = j

        for name, (_, host) in self._planes.items():
            distinct_bf16 = (
                self._distinct_rows[name][:n_unique]
                .view(torch.bfloat16)
                .view(n_unique, spec.row_dim)
            )
            dequant_gguf_ple_rows(raw_buf, spec, out_bf16=distinct_bf16)
            out = host[:num_tokens].flatten(0, 1)
            torch.index_select(distinct_bf16, 0, inverse, out=out)

    Qwen4ExpPLEDiskOffloadEmbedding.accept_checkpoint_shard = _accept_checkpoint_shard
    Qwen4ExpPLEDiskOffloadEmbedding.bind_file_shards = _bind_file_shards
    Qwen4ExpPLEDiskOffloadEmbedding._gather_host_rows = _gather_host_rows
    Qwen4ExpPLEDiskOffloadEmbedding._gguf_direct_ple_patched = True
    _INSTALLED = True
