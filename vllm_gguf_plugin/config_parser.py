# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from transformers import PretrainedConfig
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from vllm.transformers_utils.config import HFConfigParser
from vllm.transformers_utils.config_parser_base import ConfigParserBase

from .gguf_utils import (
    check_gguf_file,
    is_gguf,
    is_remote_gguf,
    maybe_patch_hf_config_from_gguf,
    split_remote_gguf,
)


class GGUFConfigParser(ConfigParserBase):
    def parse(
        self,
        model: str | Path,
        trust_remote_code: bool,
        revision: str | None = None,
        code_revision: str | None = None,
        **kwargs,
    ) -> tuple[dict, PretrainedConfig]:
        original_model = model
        resolved_model = self._resolve_config_source(model)
        config_dict, config = HFConfigParser().parse(
            resolved_model,
            trust_remote_code=trust_remote_code,
            revision=revision,
            code_revision=code_revision,
            **kwargs,
        )

        if config.model_type == "qwen3_moe" and "norm_topk_prob" not in config_dict:
            config_dict["norm_topk_prob"] = True
            config.update({"norm_topk_prob": True})

        if config.model_type not in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
            raise RuntimeError(f"Can't get gguf config for {config.model_type}.")

        model_type = MODEL_FOR_CAUSAL_LM_MAPPING_NAMES[config.model_type]
        config_dict["architectures"] = [model_type]
        config.update({"architectures": [model_type]})

        if is_gguf(original_model):
            config = maybe_patch_hf_config_from_gguf(str(original_model), config)

        text_cfg = config.get_text_config()
        if getattr(text_cfg, "model_type", None) in ("qwen4_exp_text", "qwen4_exp"):
            from .qwen4exp_config import detect_ple_sidecar_dtype

            search_dirs: list[Path] = []
            orig_p = Path(original_model)
            if orig_p.is_file():
                search_dirs.append(orig_p.parent)
            elif orig_p.is_dir():
                search_dirs.append(orig_p)
            if isinstance(resolved_model, (str, Path)) and Path(resolved_model).is_dir():
                search_dirs.append(Path(resolved_model))

            detected_dtype = detect_ple_sidecar_dtype(search_dirs)
            if detected_dtype is not None:
                cfg_dtype = None if detected_dtype == "bfloat16" else detected_dtype
                config_dict["ple_embedding_dtype"] = cfg_dtype
                config.update({"ple_embedding_dtype": cfg_dtype})
                if text_cfg is not config:
                    text_cfg.update({"ple_embedding_dtype": cfg_dtype})

        return config_dict, config

    @staticmethod
    def _resolve_config_source(model: str | Path) -> str | Path:
        if check_gguf_file(model):
            return Path(model).parent
        if is_remote_gguf(model):
            repo_id, _ = split_remote_gguf(model)
            return repo_id
        return model
