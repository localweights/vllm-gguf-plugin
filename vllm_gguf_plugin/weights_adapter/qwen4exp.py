# SPDX-License-Identifier: Apache-2.0
"""Weights adapter for Qwen4-Exp (``qwen4exp``) GGUF models."""

from __future__ import annotations

import json
import mmap
import os
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import gguf
import numpy as np
import torch
from vllm.logger import init_logger

from .. import gguf_reader_cache
from ..weight_utils import (
    get_gguf_extra_tensor_names,
    get_gguf_weight_type_map,
    gguf_quant_weights_iterator_multi,
    partition_unmapped_gguf_tensors,
)
from .base import GGUFLoadSpec
from ..ple_gguf_offload import (
    GGUFPLESpec,
    find_gguf_ple,
    install as _install_ple_gguf_offload,
    register_active_gguf_ple,
)
from .default import (
    GGUFWeightsAdapter,
    _apply_gdn_1d_fixup,
    _apply_gdn_row_fixup,
    _apply_norm_minus_one,
    _compute_out_proj_col_perm,
    _inverse_reorder_v_heads,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

_QWEN4_MODEL_TYPES = frozenset(
    {"qwen4_exp_text", "qwen4_exp", "qwen4_moe", "qwen4_moe_text", "qwen4_exp_mtp"}
)
_UNQUANTIZED_NAMES = frozenset({"F32", "BF16", "F16"})

# Virtual GGUF -> HF sentinel prefixes for 1->N, N->1, and dequant-to-BF16 tensors.
_P_QKV_GATE = "__qwen4_qkv_gate__."
_P_BA = "__qwen4_ba__."
_P_HC_DOWN_INJ = "__qwen4_hc_down_inject__."
_P_HC_PLAIN = "__qwen4_hc_plain__."
_P_IDX_Q = "__qwen4_idx_q__."
_P_IDX_K = "__qwen4_idx_k__."
_P_MTP_EH = "__qwen4_mtp_eh__."


def _dequantize_to_bf16(tensor: torch.Tensor, qtype: int | None) -> torch.Tensor:
    """Dequantize a raw GGUF tensor (if quantized) to CPU ``torch.bfloat16``."""
    if qtype is None:
        return tensor.to(dtype=torch.bfloat16)
    qt = gguf.GGMLQuantizationType(int(qtype))
    if qt.name in _UNQUANTIZED_NAMES:
        return tensor.to(dtype=torch.bfloat16)
    arr = tensor.detach().cpu().numpy()
    dq = gguf.dequantize(arr, qt)
    return torch.from_numpy(np.ascontiguousarray(dq)).to(dtype=torch.bfloat16)


class Qwen4ExpGGUFAdapter(GGUFWeightsAdapter):
    """GGUF weights adapter for Qwen4-Exp (GDN + QSA + HC + PLE + MoE)."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self._ple_layer_indices: list[int] = []
        self._ple_split_parts: int = 128
        self._ple_row_dim: int = 128
        self._ple_sidecar_dir: Path | None = None
        self._ple_meta: dict | None = None
        self._ple_mmap: mmap.mmap | None = None
        self._ple_fd: int | None = None
        self._ple_gguf_spec: GGUFPLESpec | None = None
        self._ple_kv_buffers: dict[str, torch.Tensor] = {}
        self._hc_lowrank: int = 256
        self._hc_count: int = 4
        self._hc_target_map: dict[str, str] = {}
        self._qsa_layer_indices: set[int] = set()
        self._gdn_layer_indices: set[int] = set()
        self._virtual_targets: dict[str, list[str]] = {}
        self._indexer_pairs_by_layer: dict[int, tuple[str, str]] = {}
        self._is_mtp: bool = False
        self._mtp_layer_idx: int = 0

    @classmethod
    def matches(cls, config) -> bool:
        mt = getattr(config, "model_type", None)
        if mt in _QWEN4_MODEL_TYPES:
            return True
        text_mt = getattr(config.get_text_config(), "model_type", None)
        return text_mt in _QWEN4_MODEL_TYPES

    def _init_dims(self, model_config: ModelConfig) -> None:
        text_cfg = model_config.hf_config.get_text_config()
        k_heads = int(getattr(text_cfg, "linear_num_key_heads", 16))
        v_heads = int(getattr(text_cfg, "linear_num_value_heads", 32))
        head_dim = int(getattr(text_cfg, "linear_key_head_dim", 128))
        v_per_k = v_heads // k_heads
        self._has_gdn = True
        self._gdn_k_heads = k_heads
        self._gdn_v_heads = v_heads
        self._gdn_v_per_k = v_per_k
        self._gdn_head_dim = head_dim
        self._gdn_out_proj_perm = _compute_out_proj_col_perm(
            k_heads, v_heads, v_per_k, head_dim
        )
        self._hc_lowrank = int(getattr(text_cfg, "hc_lowrank", 256))
        self._hc_count = int(getattr(text_cfg, "hc_count", 4))
        ple_ids_1based = list(getattr(text_cfg, "ple_layer_ids", None) or [])
        self._ple_layer_indices = [int(x) - 1 for x in ple_ids_1based]
        self._ple_split_parts = int(getattr(text_cfg, "split_ngram_parts", 128))
        self._ple_row_dim = int(getattr(text_cfg, "ple_embed_dim", 2048)) // (
            (int(getattr(text_cfg, "ngram_size", 3)) - 1)
            * int(getattr(text_cfg, "heads_per_ngram", 8))
        )

    def build_name_map(self, model_config: ModelConfig) -> dict[str, str]:
        """Build deterministic GGUF->HF tensor map covering merged & unmerged layouts."""
        self._init_dims(model_config)
        text_cfg = model_config.hf_config.get_text_config()
        if getattr(model_config.hf_config, "model_type", None) == "qwen4_exp_mtp":
            return self._build_mtp_name_map(text_cfg)
        self._is_mtp = False
        num_layers = int(text_cfg.num_hidden_layers)
        layer_types = list(text_cfg.layer_types)
        use_qsa = getattr(text_cfg, "indexer_n_heads", None) is not None

        self._gdn_layer_indices = {
            i for i in range(num_layers) if layer_types[i] == "linear_attention"
        }
        self._qsa_layer_indices = {
            i for i in range(num_layers) if layer_types[i] != "linear_attention"
        }

        gguf_to_hf: dict[str, str] = {
            "token_embd.weight": "model.embed_tokens.weight",
            "output.weight": "lm_head.weight",
            "output_hc_norm.weight": "model.hyper_connection_mixer.hc_norm.weight",
            "output_hc_down.weight": (
                f"{_P_HC_PLAIN}output_hc_down.weight"
            ),
            "output_hc_up.weight": (
                f"{_P_HC_PLAIN}output_hc_up.weight"
            ),
        }
        self._hc_target_map = {
            "output_hc_down": "model.hyper_connection_mixer.input_mix_weight_down.weight",
            "output_hc_up": "model.hyper_connection_mixer.input_mix_weight_up.weight",
        }
        self._virtual_targets = {}
        self._indexer_pairs_by_layer = {}

        # Optional per-GGUF tensor-set filtering happens when prepare_loading inspects
        # the actual GGUF tensor names (so merged vs unmerged never conflict).
        for i in range(num_layers):
            b = f"blk.{i}"
            m = f"model.layers.{i}"

            # ── Hyper-Connections ──
            gguf_to_hf[f"{b}.hc_attn_norm.weight"] = (
                f"{m}.attn_hyper_connection.hc_norm.weight"
            )
            gguf_to_hf[f"{b}.hc_ffn_norm.weight"] = (
                f"{m}.mlp_hyper_connection.hc_norm.weight"
            )
            gguf_to_hf[f"{b}.hc_attn_down_inject.weight"] = (
                f"{_P_HC_DOWN_INJ}{i}.attn.weight"
            )
            gguf_to_hf[f"{b}.hc_ffn_down_inject.weight"] = (
                f"{_P_HC_DOWN_INJ}{i}.mlp.weight"
            )
            # Unmerged HC variants
            gguf_to_hf[f"{b}.hc_attn_down.weight"] = (
                f"{_P_HC_PLAIN}{i}.attn_down.weight"
            )
            gguf_to_hf[f"{b}.hc_attn_inject.weight"] = (
                f"{_P_HC_PLAIN}{i}.attn_inject.weight"
            )
            gguf_to_hf[f"{b}.hc_ffn_down.weight"] = (
                f"{_P_HC_PLAIN}{i}.mlp_down.weight"
            )
            gguf_to_hf[f"{b}.hc_ffn_inject.weight"] = (
                f"{_P_HC_PLAIN}{i}.mlp_inject.weight"
            )
            gguf_to_hf[f"{b}.hc_attn_up.weight"] = f"{_P_HC_PLAIN}{i}.attn_up.weight"
            gguf_to_hf[f"{b}.hc_ffn_up.weight"] = f"{_P_HC_PLAIN}{i}.mlp_up.weight"

            self._hc_target_map[f"{i}.attn_down"] = (
                f"{m}.attn_hyper_connection.input_mix_weight_down.weight"
            )
            self._hc_target_map[f"{i}.attn_inject"] = (
                f"{m}.attn_hyper_connection.block_inject_weight.weight"
            )
            self._hc_target_map[f"{i}.mlp_down"] = (
                f"{m}.mlp_hyper_connection.input_mix_weight_down.weight"
            )
            self._hc_target_map[f"{i}.mlp_inject"] = (
                f"{m}.mlp_hyper_connection.block_inject_weight.weight"
            )
            self._hc_target_map[f"{i}.attn_up"] = (
                f"{m}.attn_hyper_connection.input_mix_weight_up.weight"
            )
            self._hc_target_map[f"{i}.mlp_up"] = (
                f"{m}.mlp_hyper_connection.input_mix_weight_up.weight"
            )

            # ── Attention / GDN ──
            if i in self._gdn_layer_indices:
                # Merged GDN layout
                gguf_to_hf[f"{b}.attn_qkv_gate.weight"] = f"{_P_QKV_GATE}{i}.weight"
                gguf_to_hf[f"{b}.ssm_beta_alpha.weight"] = f"{_P_BA}{i}.weight"
                self._virtual_targets[f"{_P_QKV_GATE}{i}.weight"] = [
                    f"{m}.linear_attn.in_proj_qkv.weight",
                    f"{m}.linear_attn.in_proj_z.weight",
                ]
                self._virtual_targets[f"{_P_BA}{i}.weight"] = [
                    f"{m}.linear_attn.in_proj_b.weight",
                    f"{m}.linear_attn.in_proj_a.weight",
                ]
                # Unmerged GDN layout
                gguf_to_hf[f"{b}.attn_qkv.weight"] = (
                    f"{m}.linear_attn.in_proj_qkv.weight"
                )
                gguf_to_hf[f"{b}.attn_gate.weight"] = (
                    f"{m}.linear_attn.in_proj_z.weight"
                )
                gguf_to_hf[f"{b}.ssm_beta.weight"] = (
                    f"{m}.linear_attn.in_proj_b.weight"
                )
                gguf_to_hf[f"{b}.ssm_alpha.weight"] = (
                    f"{m}.linear_attn.in_proj_a.weight"
                )

                gguf_to_hf[f"{b}.ssm_a"] = f"{m}.linear_attn.A_log"
                gguf_to_hf[f"{b}.ssm_dt.bias"] = f"{m}.linear_attn.dt_bias"
                gguf_to_hf[f"{b}.ssm_conv1d.weight"] = f"{m}.linear_attn.conv1d.weight"
                gguf_to_hf[f"{b}.ssm_norm.weight"] = f"{m}.linear_attn.norm.weight"
                gguf_to_hf[f"{b}.ssm_out.weight"] = f"{m}.linear_attn.out_proj.weight"
            else:
                gguf_to_hf[f"{b}.attn_q.weight"] = f"{m}.self_attn.q_proj.weight"
                gguf_to_hf[f"{b}.attn_k.weight"] = f"{m}.self_attn.k_proj.weight"
                gguf_to_hf[f"{b}.attn_v.weight"] = f"{m}.self_attn.v_proj.weight"
                gguf_to_hf[f"{b}.attn_output.weight"] = f"{m}.self_attn.o_proj.weight"
                gguf_to_hf[f"{b}.attn_q_norm.weight"] = f"{m}.self_attn.q_norm.weight"
                gguf_to_hf[f"{b}.attn_k_norm.weight"] = f"{m}.self_attn.k_norm.weight"
                if use_qsa:
                    gguf_to_hf[f"{b}.indexer.q_proj.weight"] = f"{_P_IDX_Q}{i}.weight"
                    gguf_to_hf[f"{b}.indexer.k_proj.weight"] = f"{_P_IDX_K}{i}.weight"
                    gguf_to_hf[f"{b}.indexer.q_norm.weight"] = (
                        f"{m}.self_attn.indexer.q_layernorm.weight"
                    )
                    gguf_to_hf[f"{b}.indexer.k_norm.weight"] = (
                        f"{m}.self_attn.indexer.k_layernorm.weight"
                    )
                    self._indexer_pairs_by_layer[i] = (
                        f"{b}.indexer.q_proj.weight",
                        f"{b}.indexer.k_proj.weight",
                    )
                    self._virtual_targets[f"{_P_IDX_Q}{i}.weight"] = [
                        f"{m}.self_attn.indexer.index_qk_proj.weight"
                    ]
                    self._virtual_targets[f"{_P_IDX_K}{i}.weight"] = [
                        f"{m}.self_attn.indexer.index_qk_proj.weight"
                    ]

            # ── PLE layer projections ──
            if i in self._ple_layer_indices:
                gguf_to_hf[f"{b}.ple_key.weight"] = f"{m}.ple.key_proj.weight"
                gguf_to_hf[f"{b}.ple_value.weight"] = f"{m}.ple.value_proj.weight"
                gguf_to_hf[f"{b}.ple_conv1d.weight"] = f"{m}.ple.conv1d.weight"
                gguf_to_hf[f"{b}.ple_norm_key.weight"] = f"{m}.ple.norm_key.weight"
                gguf_to_hf[f"{b}.ple_norm_query.weight"] = f"{m}.ple.norm_query.weight"
                gguf_to_hf[f"{b}.ple_norm_conv.weight"] = f"{m}.ple.norm_conv.weight"

            # ── MoE ──
            gguf_to_hf[f"{b}.ffn_gate_inp.weight"] = f"{m}.mlp.gate.weight"
            gguf_to_hf[f"{b}.ffn_gate_inp_shexp.weight"] = (
                f"{m}.mlp.shared_expert_gate.weight"
            )
            gguf_to_hf[f"{b}.ffn_gate_shexp.weight"] = (
                f"{m}.mlp.shared_expert.gate_proj.weight"
            )
            gguf_to_hf[f"{b}.ffn_up_shexp.weight"] = (
                f"{m}.mlp.shared_expert.up_proj.weight"
            )
            gguf_to_hf[f"{b}.ffn_down_shexp.weight"] = (
                f"{m}.mlp.shared_expert.down_proj.weight"
            )
            gguf_to_hf[f"{b}.ffn_gate_exps.weight"] = (
                f"{m}.mlp.experts.0.gate_proj.weight"
            )
            gguf_to_hf[f"{b}.ffn_up_exps.weight"] = (
                f"{m}.mlp.experts.0.up_proj.weight"
            )
            gguf_to_hf[f"{b}.ffn_down_exps.weight"] = (
                f"{m}.mlp.experts.0.down_proj.weight"
            )
            gguf_to_hf[f"{b}.ffn_gate_up_exps.weight"] = (
                f"{m}.mlp.experts.0.gate_up_proj.weight"
            )

        return gguf_to_hf

    def _build_mtp_name_map(self, text_cfg) -> dict[str, str]:
        """Build deterministic GGUF->HF tensor map for Qwen4ExpMTP (blk.<L>.*)."""
        self._is_mtp = True
        self._ple_layer_indices = []
        layer_idx = int(text_cfg.num_hidden_layers)
        self._mtp_layer_idx = layer_idx
        self._gdn_layer_indices = set()
        self._qsa_layer_indices = {layer_idx}
        use_qsa = getattr(text_cfg, "indexer_n_heads", None) is not None

        b = f"blk.{layer_idx}"
        m = "mtp.layers.0"
        gguf_to_hf: dict[str, str] = {
            f"{b}.nextn.eh_proj.weight": f"{_P_MTP_EH}weight",
            f"{b}.nextn.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
            f"{b}.nextn.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
            f"{b}.nextn.hc_head_norm.weight": "mtp.hyper_connection_mixer.hc_norm.weight",
            f"{b}.nextn.hc_head_down.weight": f"{_P_HC_PLAIN}mtp_hc_head_down.weight",
            f"{b}.nextn.hc_head_up.weight": f"{_P_HC_PLAIN}mtp_hc_head_up.weight",
            f"{b}.hc_attn_norm.weight": f"{m}.attn_hyper_connection.hc_norm.weight",
            f"{b}.hc_attn_down_inject.weight": f"{_P_HC_DOWN_INJ}mtp.0.attn.weight",
            f"{b}.hc_attn_up.weight": f"{_P_HC_PLAIN}mtp_0_hc_attn_up.weight",
            f"{b}.hc_ffn_norm.weight": f"{m}.mlp_hyper_connection.hc_norm.weight",
            f"{b}.hc_ffn_down_inject.weight": f"{_P_HC_DOWN_INJ}mtp.0.mlp.weight",
            f"{b}.hc_ffn_up.weight": f"{_P_HC_PLAIN}mtp_0_hc_ffn_up.weight",
            f"{b}.attn_q.weight": f"{m}.self_attn.q_proj.weight",
            f"{b}.attn_k.weight": f"{m}.self_attn.k_proj.weight",
            f"{b}.attn_v.weight": f"{m}.self_attn.v_proj.weight",
            f"{b}.attn_output.weight": f"{m}.self_attn.o_proj.weight",
            f"{b}.attn_q_norm.weight": f"{m}.self_attn.q_norm.weight",
            f"{b}.attn_k_norm.weight": f"{m}.self_attn.k_norm.weight",
            f"{b}.ffn_gate_inp.weight": f"{m}.mlp.gate.weight",
            f"{b}.ffn_gate_inp_shexp.weight": f"{m}.mlp.shared_expert_gate.weight",
            f"{b}.ffn_gate_shexp.weight": f"{m}.mlp.shared_expert.gate_proj.weight",
            f"{b}.ffn_up_shexp.weight": f"{m}.mlp.shared_expert.up_proj.weight",
            f"{b}.ffn_down_shexp.weight": f"{m}.mlp.shared_expert.down_proj.weight",
            f"{b}.ffn_gate_exps.weight": f"{m}.mlp.experts.0.gate_proj.weight",
            f"{b}.ffn_up_exps.weight": f"{m}.mlp.experts.0.up_proj.weight",
            f"{b}.ffn_down_exps.weight": f"{m}.mlp.experts.0.down_proj.weight",
        }
        self._hc_target_map = {
            "mtp_hc_head_down": "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            "mtp_hc_head_up": "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
            "mtp_0_hc_attn_up": f"{m}.attn_hyper_connection.input_mix_weight_up.weight",
            "mtp_0_hc_ffn_up": f"{m}.mlp_hyper_connection.input_mix_weight_up.weight",
        }
        self._virtual_targets = {
            f"{_P_MTP_EH}weight": ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"],
        }
        if use_qsa:
            gguf_to_hf[f"{b}.indexer.q_proj.weight"] = f"{_P_IDX_Q}mtp.0.weight"
            gguf_to_hf[f"{b}.indexer.k_proj.weight"] = f"{_P_IDX_K}mtp.0.weight"
            gguf_to_hf[f"{b}.indexer.q_norm.weight"] = f"{m}.self_attn.indexer.q_layernorm.weight"
            gguf_to_hf[f"{b}.indexer.k_norm.weight"] = f"{m}.self_attn.indexer.k_layernorm.weight"
            self._virtual_targets[f"{_P_IDX_Q}mtp.0.weight"] = [
                f"{m}.self_attn.indexer.index_qk_proj.weight"
            ]
            self._virtual_targets[f"{_P_IDX_K}mtp.0.weight"] = [
                f"{m}.self_attn.indexer.index_qk_proj.weight"
            ]
        self._indexer_pairs_by_layer = {}
        return gguf_to_hf

    def _find_ple_sidecar(
        self, model_path: str, model_config: ModelConfig
    ) -> tuple[Path, dict]:
        candidates: list[Path] = []
        env_dir = os.environ.get("VLLM_GGUF_PLE_FP8_DIR")
        if env_dir:
            candidates.append(Path(env_dir))
        candidates.append(Path(model_path).parent)
        for attr in ("hf_config_path", "model"):
            val = getattr(model_config, attr, None)
            if isinstance(val, str) and os.path.isdir(val):
                candidates.append(Path(val))

        for d in candidates:
            meta_p = d / "ple_fp8_meta.json"
            if not meta_p.is_file():
                continue
            meta = json.loads(meta_p.read_text())
            dtype = str(meta.get("dtype", "float8_e4m3fn"))
            default_bin = "ple_bf16_table.bin" if dtype == "bfloat16" else "ple_fp8_table.bin"
            bin_p = d / str(meta.get("bin_file") or default_bin)
            if bin_p.is_file():
                return bin_p, meta

        tried = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            "Qwen4 PLE sidecar (ple_fp8_meta.json + table binary) not found. "
            f"Searched: [{tried}]. Run tools/bake_ple_fp8.py on shard 2 first or set "
            "VLLM_GGUF_PLE_FP8_DIR."
        )

    def _read_ple_kv_buffers(self, shard1_path: str) -> dict[str, torch.Tensor]:
        reader = gguf_reader_cache.get_reader(shard1_path)

        def _get_list(key: str) -> list[int] | None:
            f = reader.get_field(key)
            if f is None:
                return None
            return [int(x) for x in f.contents()]

        out: dict[str, torch.Tensor] = {}
        mult = _get_list("qwen4exp.ple.layer_multipliers")
        offs = _get_list("qwen4exp.ple.head_offsets")
        vsz = _get_list("qwen4exp.ple.head_vocab_sizes")
        if mult is not None:
            out["layer_multipliers"] = torch.tensor(mult, dtype=torch.int64)
        if offs is not None:
            out["ngram_heads_offsets"] = torch.tensor(offs, dtype=torch.int64)
        if vsz is not None:
            out["ngram_heads_vocab_sizes"] = torch.tensor(vsz, dtype=torch.int64)
        return out

    def get_weight_type_map(
        self,
        model_path: str,
        gguf_to_hf_name_map: dict[str, str],
    ) -> dict[str, str]:
        raw_map: dict[str, str] = {}
        for gf in self._get_all_gguf_files(model_path):
            raw_map.update(get_gguf_weight_type_map(gf, gguf_to_hf_name_map))

        expanded: dict[str, str] = {}
        for hf_name, wtype in raw_map.items():
            if hf_name in self._virtual_targets:
                for real_hf in self._virtual_targets[hf_name]:
                    if real_hf in expanded and expanded[real_hf] != wtype:
                        expanded[real_hf] = "BF16"
                    else:
                        expanded[real_hf] = wtype
            elif hf_name.startswith(_P_HC_DOWN_INJ) or hf_name.startswith(_P_HC_PLAIN):
                # HC tensors always dequantize to BF16 for quant_config=None GatedResidual.
                continue
            else:
                expanded[hf_name] = wtype
        return expanded

    def prepare_loading(
        self,
        model_path: str,
        model_config: ModelConfig,
    ) -> GGUFLoadSpec:
        model_config.hf_config = self.patch_hf_config(
            model_path, model_config.hf_config
        )
        gguf_to_hf = self.build_name_map(model_config)
        text_config = model_config.hf_config.get_text_config()

        all_files = self._get_all_gguf_files(model_path)
        active_sources: list[str] = []
        all_gguf_names: set[str] = set()
        for gf in all_files:
            tnames = set(gguf_reader_cache.tensor_names(gf))
            all_gguf_names |= tnames
            if tnames & set(gguf_to_hf.keys()):
                active_sources.append(gf)

        if not active_sources:
            active_sources = [model_path]

        # Prune unused alternate keys (e.g., unmerged aliases when merged keys exist)
        gguf_to_hf = {k: v for k, v in gguf_to_hf.items() if k in all_gguf_names}

        if not self._is_mtp:
            partition_unmapped_gguf_tensors(
                all_gguf_names,
                set(gguf_to_hf.keys()),
                text_config.num_hidden_layers,
                "qwen4exp",
                skip_indexer=(getattr(text_config, "indexer_n_heads", None) is None),
            )

        # PLE FP8/BF16 sidecar OR direct GGUF PLE + KV buffers (if PLE layers are active)
        self._ple_sidecar_dir = None
        self._ple_meta = None
        self._ple_gguf_spec = None
        if not self._is_mtp and self._ple_layer_indices:
            try:
                bin_p, meta = self._find_ple_sidecar(model_path, model_config)
            except FileNotFoundError:
                gguf_ple = find_gguf_ple(all_files)
                if gguf_ple is None:
                    raise FileNotFoundError(
                        f"Neither PLE sidecar (ple_fp8_meta.json) nor GGUF tensor "
                        f"'per_layer_token_embd.weight' found for {model_path}"
                    )
                _install_ple_gguf_offload()
                register_active_gguf_ple(gguf_ple)
                for layer_idx in self._ple_layer_indices:
                    register_active_gguf_ple(
                        gguf_ple,
                        prefix=f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding",
                    )
                self._ple_gguf_spec = gguf_ple
            else:
                self._ple_sidecar_dir = bin_p.parent
                self._ple_meta = meta
            self._ple_kv_buffers = self._read_ple_kv_buffers(active_sources[0])

        self.update_tie_word_embeddings(model_path, model_config.hf_config, gguf_to_hf)
        weight_type_map = self.get_weight_type_map(model_path, gguf_to_hf)
        unquantized = self.get_unquantized_modules(weight_type_map)
        if self._is_mtp:
            # Qwen4ExpMultiTokenPredictor constructs layers with prefix
            # mtp.layers.<num_hidden_layers> while load_weights uses mtp.layers.0.
            aliased = list(unquantized)
            for mod_name in unquantized:
                if mod_name.startswith("mtp.layers.0."):
                    aliased.append(
                        mod_name.replace(
                            "mtp.layers.0.",
                            f"mtp.layers.{self._mtp_layer_idx}.",
                            1,
                        )
                    )
            unquantized = aliased
        self.load_spec = GGUFLoadSpec(
            weights_source=active_sources,
            gguf_to_hf_name_map=gguf_to_hf,
            unquantized_modules=unquantized,
        )
        return self.load_spec

    def _transform_gdn_and_norm(
        self, hf_name: str, weight: torch.Tensor
    ) -> torch.Tensor:
        """Apply inverse GDN row/1D fixups and Gemma -1.0 norm undo."""
        k = self._gdn_k_heads
        v = self._gdn_v_heads
        vpk = self._gdn_v_per_k
        hd = self._gdn_head_dim

        if hf_name.endswith(".qweight_type"):
            return weight
        base = (
            hf_name.removesuffix(".qweight")
            if hf_name.endswith(".qweight")
            else hf_name.removesuffix(".weight")
            if hf_name.endswith(".weight")
            else hf_name
        )

        if base.endswith(".in_proj_qkv"):
            return _apply_gdn_row_fixup(weight, "in_proj_qkv", k, v, vpk, hd)
        if base.endswith(".in_proj_z"):
            return _apply_gdn_row_fixup(weight, "in_proj_z", k, v, vpk, hd)
        if base.endswith(".in_proj_a") or base.endswith(".in_proj_b"):
            return _apply_gdn_row_fixup(weight, "in_proj_a", k, v, vpk, 1)
        if hf_name.endswith(".dt_bias"):
            return _apply_gdn_1d_fixup(weight, k, vpk)
        if hf_name.endswith(".A_log"):
            weight = _apply_gdn_1d_fixup(weight, k, vpk)
            return torch.log(-weight)
        if hf_name.endswith(".conv1d.weight") and ".linear_attn." in hf_name:
            qk_channels = k * hd * 2
            qk = weight[:qk_channels, :]
            v_part = _inverse_reorder_v_heads(weight[qk_channels:, :], 0, k, vpk, hd)
            return torch.cat([qk, v_part], dim=0)
        if hf_name.endswith(".weight"):
            return _apply_norm_minus_one(weight, hf_name)
        return weight

    def _iter_ple_sidecar_weights(self) -> Iterable[tuple[str, torch.Tensor]]:
        if not self._ple_layer_indices or self._ple_sidecar_dir is None:
            return
        assert self._ple_meta is not None
        dtype = str(self._ple_meta.get("dtype", "float8_e4m3fn"))
        default_bin = "ple_bf16_table.bin" if dtype == "bfloat16" else "ple_fp8_table.bin"
        bin_p = self._ple_sidecar_dir / str(self._ple_meta.get("bin_file") or default_bin)
        num_rows = int(self._ple_meta["num_rows"])
        row_dim = int(self._ple_meta["row_dim"])

        fd = os.open(bin_p, os.O_RDONLY)
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        # Keep mmap + fd alive on self so bind_file_shards() sees the /proc/self/maps
        # backing during process_weights_after_loading().
        self._ple_fd = fd
        self._ple_mmap = mm

        if dtype == "bfloat16":
            table = (
                torch.frombuffer(mm, dtype=torch.uint16)
                .view(num_rows, row_dim)
                .view(torch.bfloat16)
            )
            weight_scale = None
        else:
            weight_scale = float(self._ple_meta["weight_scale"])
            table = (
                torch.frombuffer(mm, dtype=torch.uint8)
                .view(num_rows, row_dim)
                .view(torch.float8_e4m3fn)
            )

        parts = self._ple_split_parts
        shard_size = (num_rows + parts - 1) // parts
        ple_idx = self._ple_layer_indices[0]
        prefix = f"model.layers.{ple_idx}.ple.ple_embedding"

        for s in range(parts):
            start = s * shard_size
            end = min(num_rows, start + shard_size)
            if start >= end:
                break
            yield f"{prefix}.ngram_embedding.shard_{s}.weight", table[start:end]

        if weight_scale is not None:
            yield (
                f"{prefix}.ngram_embedding.weight_scale",
                torch.tensor([weight_scale], dtype=torch.float32),
            )
        for buf_name, buf_tensor in self._ple_kv_buffers.items():
            yield f"{prefix}.{buf_name}", buf_tensor

    def map_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[tuple[str, torch.Tensor]]:
        pending_qtype: dict[str, int] = {}
        pending_idx_q: dict[tuple[str, int], tuple[torch.Tensor, int | None]] = {}
        pending_idx_k: dict[tuple[str, int], tuple[torch.Tensor, int | None]] = {}

        k = self._gdn_k_heads
        v = self._gdn_v_heads
        hd = self._gdn_head_dim
        qkv_rows = (2 * k + v) * hd  # 8192

        for name, weight in weights:
            # ── MTP 1->N nextn.eh_proj -> fc_embedding + fc_hidden ──
            if name.startswith(_P_MTP_EH):
                kind = name[len(_P_MTP_EH) :]
                if kind == "qweight_type":
                    yield "mtp.fc_embedding.qweight_type", weight
                    yield "mtp.fc_hidden.qweight_type", weight.clone()
                else:
                    half = weight.shape[1] // 2
                    yield f"mtp.fc_embedding.{kind}", weight[:, :half].contiguous()
                    yield f"mtp.fc_hidden.{kind}", weight[:, half:].contiguous()
                continue

            # ── 1->N merged GDN attn_qkv_gate ──
            if name.startswith(_P_QKV_GATE):
                rest = name[len(_P_QKV_GATE) :]
                layer_s, kind = rest.split(".", 1)
                i = int(layer_s)
                m = f"model.layers.{i}.linear_attn"
                if kind == "qweight_type":
                    yield f"{m}.in_proj_qkv.qweight_type", weight
                    yield f"{m}.in_proj_z.qweight_type", weight.clone()
                else:
                    qkv_w = self._transform_gdn_and_norm(
                        f"{m}.in_proj_qkv.{kind}", weight[:qkv_rows]
                    )
                    z_w = self._transform_gdn_and_norm(
                        f"{m}.in_proj_z.{kind}", weight[qkv_rows:]
                    )
                    yield f"{m}.in_proj_qkv.{kind}", qkv_w
                    yield f"{m}.in_proj_z.{kind}", z_w
                continue

            # ── 1->N merged GDN ssm_beta_alpha ──
            if name.startswith(_P_BA):
                rest = name[len(_P_BA) :]
                layer_s, kind = rest.split(".", 1)
                i = int(layer_s)
                m = f"model.layers.{i}.linear_attn"
                if kind == "qweight_type":
                    yield f"{m}.in_proj_b.qweight_type", weight
                    yield f"{m}.in_proj_a.qweight_type", weight.clone()
                else:
                    b_w = self._transform_gdn_and_norm(
                        f"{m}.in_proj_b.{kind}", weight[:v]
                    )
                    a_w = self._transform_gdn_and_norm(
                        f"{m}.in_proj_a.{kind}", weight[v : 2 * v]
                    )
                    yield f"{m}.in_proj_b.{kind}", b_w
                    yield f"{m}.in_proj_a.{kind}", a_w
                continue

            # ── HC down+inject (dequant to BF16 + split [lowrank; count]) ──
            if name.startswith(_P_HC_DOWN_INJ):
                stem, kind = name[len(_P_HC_DOWN_INJ) :].rsplit(".", 1)
                if kind == "qweight_type":
                    pending_qtype[stem] = int(weight.item())
                    continue
                qt = pending_qtype.pop(stem, None)
                bf16 = _dequantize_to_bf16(weight, qt)
                if stem.startswith("mtp."):
                    layer_s, sub = stem[4:].split(".", 1)
                    layer_prefix = f"mtp.layers.{int(layer_s)}"
                else:
                    layer_s, sub = stem.split(".", 1)  # "{i}", "attn"|"mlp"
                    layer_prefix = f"model.layers.{int(layer_s)}"
                hc_mod = "attn_hyper_connection" if sub == "attn" else "mlp_hyper_connection"
                base = f"{layer_prefix}.{hc_mod}"
                yield f"{base}.input_mix_weight_down.weight", bf16[: self._hc_lowrank]
                yield (
                    f"{base}.block_inject_weight.weight",
                    bf16[self._hc_lowrank : self._hc_lowrank + self._hc_count],
                )
                continue

            # ── HC plain tensors (dequant to BF16) ──
            if name.startswith(_P_HC_PLAIN):
                stem, kind = name[len(_P_HC_PLAIN) :].rsplit(".", 1)
                if kind == "qweight_type":
                    pending_qtype[stem] = int(weight.item())
                    continue
                qt = pending_qtype.pop(stem, None)
                yield self._hc_target_map[stem], _dequantize_to_bf16(weight, qt)
                continue

            # ── N->1 QSA indexer q_proj + k_proj -> index_qk_proj ──
            if name.startswith(_P_IDX_Q) or name.startswith(_P_IDX_K):
                is_q = name.startswith(_P_IDX_Q)
                rest = name[len(_P_IDX_Q if is_q else _P_IDX_K) :]
                if rest.startswith("mtp."):
                    scope = "mtp"
                    layer_s, kind = rest[4:].split(".", 1)
                else:
                    scope = "model"
                    layer_s, kind = rest.split(".", 1)
                i = int(layer_s)
                key = (scope, i)
                if kind == "qweight_type":
                    pending_qtype[f"idx_{scope}_{'q' if is_q else 'k'}_{i}"] = int(weight.item())
                    continue
                qt = pending_qtype.pop(f"idx_{scope}_{'q' if is_q else 'k'}_{i}", None)
                bucket = pending_idx_q if is_q else pending_idx_k
                bucket[key] = (weight, qt)
                if key in pending_idx_q and key in pending_idx_k:
                    qw, q_qt = pending_idx_q.pop(key)
                    kw, k_qt = pending_idx_k.pop(key)
                    out_prefix = f"{scope}.layers.{i}.self_attn.indexer.index_qk_proj"
                    if q_qt is None and k_qt is None:
                        yield f"{out_prefix}.weight", torch.cat([qw, kw], dim=0)
                    elif q_qt == k_qt and q_qt is not None:
                        yield f"{out_prefix}.qweight_type", torch.tensor(q_qt)
                        yield f"{out_prefix}.qweight", torch.cat([qw, kw], dim=0)
                    else:
                        yield f"{out_prefix}.weight", torch.cat(
                            [_dequantize_to_bf16(qw, q_qt), _dequantize_to_bf16(kw, k_qt)],
                            dim=0,
                        )
                continue

            # ── Standard weights + GDN/PLE/norm/MoE transforms ──
            weight = self._transform_gdn_and_norm(name, weight)

            if name.endswith("conv1d.weight") and weight.ndim == 2:
                weight = weight.unsqueeze(1)
            if name.endswith("shared_expert_gate.weight") and weight.ndim == 1:
                weight = weight.unsqueeze(0)

            if weight.ndim == 3 and ".experts.0." in name:
                for expert_id, expert_weight in enumerate(weight.unbind()):
                    yield name.replace(".experts.0.", f".experts.{expert_id}."), expert_weight
            else:
                yield name, weight

        if pending_idx_q or pending_idx_k:
            raise RuntimeError(
                f"Unpaired indexer q/k projections: q={sorted(pending_idx_q)}, k={sorted(pending_idx_k)}"
            )

        yield from self._iter_ple_sidecar_weights()
        yield from self._iter_ple_gguf_weights()

    def _iter_ple_gguf_weights(self) -> Iterable[tuple[str, torch.Tensor]]:
        spec = self._ple_gguf_spec
        if not self._ple_layer_indices or spec is None:
            return

        _install_ple_gguf_offload()
        register_active_gguf_ple(spec)
        num_rows = spec.num_rows
        parts = self._ple_split_parts
        shard_size = (num_rows + parts - 1) // parts
        sentinel_buf = torch.empty((shard_size, spec.row_dim), dtype=torch.bfloat16)

        for layer_idx in self._ple_layer_indices:
            prefix = f"model.layers.{layer_idx}.ple.ple_embedding"
            register_active_gguf_ple(spec, prefix=f"{prefix}.ngram_embedding")
            for s in range(parts):
                start = s * shard_size
                rows = max(0, min(shard_size, num_rows - start))
                if rows == 0:
                    continue
                shard_t = sentinel_buf[:rows]
                shard_t._gguf_ple_spec = spec
                yield f"{prefix}.ngram_embedding.shard_{s}.weight", shard_t

            for k, tensor in self._ple_kv_buffers.items():
                if k.startswith("model.layers."):
                    yield k, tensor
                else:
                    yield f"{prefix}.{k}", tensor
