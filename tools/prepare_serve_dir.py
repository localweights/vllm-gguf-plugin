#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare a vLLM serve directory for a config-less Qwen3.5/3.6 or Qwen4 GGUF.

Canonical artifacts ship no config.json or tokenizer. vLLM needs both next to
the gguf (pass the dir via --hf-config-path):

  1. symlink the gguf (plus any sibling shards and ple_fp8_* sidecars) into <out_dir>
  2. generate config.json from gguf metadata via map_qwen35_config / map_qwen4exp_config
  3. copy tokenizer files from a reference HF checkout (or tokenizer-compat subdir)

Usage:
  prepare_serve_dir.py <model.gguf> <out_dir> --tokenizer-dir <hf_or_compat_dir>
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import sys

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "special_tokens_map.json",
)

_ARCH_CLASS = {
    "qwen35": "Qwen3_5ForCausalLM",
    "qwen35moe": "Qwen3_5MoeForCausalLM",
    "qwen4exp": "Qwen4ExpForCausalLM",
}


def _symlink_force(src: str, dst: str) -> None:
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def _sibling_shards(gguf_path: str) -> list[str]:
    m = re.search(r"-(\d+)-of-(\d+)\.gguf$", gguf_path)
    if not m:
        return [gguf_path]
    total = int(m.group(2))
    nd = len(m.group(1))
    prefix = gguf_path[: m.start(1)]
    suffix = gguf_path[m.end(2) :]
    out = []
    for i in range(1, total + 1):
        cand = f"{prefix}{i:0{nd}d}-of-{total:0{nd}d}{suffix}"
        if os.path.isfile(cand):
            out.append(cand)
    return out or [gguf_path]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gguf", help="path to the .gguf file (shard 1 if split)")
    ap.add_argument("out_dir", help="serve directory to create/populate")
    ap.add_argument(
        "--tokenizer-dir",
        required=True,
        help="HF model dir (or tokenizer-compat dir) to copy tokenizer files from",
    )
    args = ap.parse_args()

    from vllm_gguf_plugin.qwen35_config import (
        _read_gguf_metadata,
        map_qwen35_config,
    )
    from vllm_gguf_plugin.qwen4exp_config import (
        detect_ple_sidecar_dtype,
        map_qwen4exp_config,
    )

    gguf_path = os.path.abspath(args.gguf)
    os.makedirs(args.out_dir, exist_ok=True)

    meta = _read_gguf_metadata(gguf_path)
    arch = meta.get("general.architecture")
    if arch not in _ARCH_CLASS:
        print(f"unsupported architecture {arch!r} (want {sorted(_ARCH_CLASS)})")
        return 1

    linked_ggufs = []
    for shard in _sibling_shards(gguf_path):
        dst = os.path.join(args.out_dir, os.path.basename(shard))
        _symlink_force(shard, dst)
        linked_ggufs.append(os.path.basename(shard))

    link = os.path.join(args.out_dir, os.path.basename(gguf_path))

    # Symlink baked PLE sidecars if present next to the GGUF
    src_dir = os.path.dirname(gguf_path)
    for sidecar in ("ple_fp8_table.bin", "ple_bf16_table.bin", "ple_fp8_meta.json"):
        sp = os.path.join(src_dir, sidecar)
        if os.path.isfile(sp):
            _symlink_force(sp, os.path.join(args.out_dir, sidecar))

    if arch == "qwen4exp":
        detected_ple_dtype = detect_ple_sidecar_dtype([src_dir]) or "float8_e4m3fn"
        config = map_qwen4exp_config(meta, ple_embedding_dtype=detected_ple_dtype)
    else:
        config = map_qwen35_config(arch, meta)
    config.architectures = [_ARCH_CLASS[arch]]
    config.save_pretrained(args.out_dir)

    tok_src_dir = args.tokenizer_dir
    compat_sub = os.path.join(tok_src_dir, "tokenizer-compat")
    if os.path.isdir(compat_sub):
        tok_src_dir = compat_sub

    copied = []
    for f in TOKENIZER_FILES:
        src = os.path.join(tok_src_dir, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(args.out_dir, f))
            copied.append(f)
    if "tokenizer.json" not in copied and "vocab.json" not in copied:
        print(f"no tokenizer files found in {tok_src_dir}")
        return 1

    print(f"serve dir ready: {args.out_dir}")
    print(f"  gguf: {', '.join(linked_ggufs)} (symlink)")
    print(f"  config.json: arch {_ARCH_CLASS[arch]}")
    print(f"  tokenizer: {', '.join(copied)}")
    print(f"serve with: vllm serve {link} --hf-config-path {args.out_dir} ...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
