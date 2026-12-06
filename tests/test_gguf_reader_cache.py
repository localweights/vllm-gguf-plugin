# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the process-local GGUF reader cache (CPU only)."""

import gc
import os
import threading
import weakref
from pathlib import Path

import gguf
import numpy as np
import pytest

import vllm_gguf_plugin
from vllm_gguf_plugin import gguf_reader_cache as grc
from vllm_gguf_plugin import gguf_utils, qwen35_config, weight_utils

N_TOKENS = 4321


def test_imports_worktree_plugin():
    # Guard: only passes when pytest runs from this worktree (PYTHONPATH=<worktree>),
    # so the tests exercise this checkout and not an installed older plugin.
    root = Path(__file__).resolve().parents[1]
    assert Path(vllm_gguf_plugin.__file__).resolve().is_relative_to(root)


@pytest.fixture
def gguf_file(tmp_path) -> str:
    path = tmp_path / "tiny.gguf"
    w = gguf.GGUFWriter(str(path), "qwen35")
    w.add_name("tiny")
    w.add_block_count(2)
    w.add_context_length(128)
    w.add_embedding_length(64)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_array("tokenizer.ggml.tokens", [f"tok{i}" for i in range(N_TOKENS)])
    rng = np.random.default_rng(0)
    w.add_tensor("token_embd.weight", rng.standard_normal((8, 64)).astype(np.float32))
    w.add_tensor("output.weight", rng.standard_normal((8, 64)).astype(np.float16))
    w.add_tensor("blk.0.attn_output.weight", rng.standard_normal((4, 64)).astype(np.float32))
    q = gguf.quants.quantize(
        rng.standard_normal((4, 64)).astype(np.float32),
        gguf.GGMLQuantizationType.Q8_0,
    )
    w.add_tensor(
        "blk.0.attn_q.weight", q, raw_dtype=gguf.GGMLQuantizationType.Q8_0
    )
    w.add_tensor("blk.9.nextn.eh_proj.weight", rng.standard_normal((4, 64)).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    grc._reset_for_tests()
    yield str(path)
    grc._reset_for_tests()


NAME_MAP = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output.weight": "lm_head.weight",
    "blk.0.attn_q.weight": "model.layers.0.self_attn.q_proj.weight",
    "blk.0.missing.weight": "model.layers.0.missing.weight",
}


def test_same_object_for_same_file(gguf_file):
    a = grc.get_reader(gguf_file)
    b = grc.get_reader(Path(gguf_file))
    assert a is b
    assert grc.stats()["parses"] == 1 and grc.stats()["hits"] == 1


def test_symlink_shares_reader(gguf_file, tmp_path):
    link = tmp_path / "link.gguf"
    link.symlink_to(gguf_file)
    assert grc.get_reader(str(link)) is grc.get_reader(gguf_file)


def test_new_object_after_mtime_change(gguf_file):
    a = grc.get_reader(gguf_file)
    st = os.stat(gguf_file)
    os.utime(gguf_file, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    b = grc.get_reader(gguf_file)
    assert a is not b
    assert grc.stats()["parses"] >= 2


def test_memo_invalidated_after_mtime_change(gguf_file):
    assert grc.vocab_size(gguf_file) == N_TOKENS
    st = os.stat(gguf_file)
    os.utime(gguf_file, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    before = grc.stats()["parses"]
    assert grc.vocab_size(gguf_file) == N_TOKENS
    assert grc.stats()["parses"] == before + 1


def test_clear_releases(gguf_file):
    r = grc.get_reader(gguf_file)
    grc.tensor_names(gguf_file)
    ref = weakref.ref(r)
    del r
    assert ref() is not None  # still held by the cache
    grc.clear()
    gc.collect()
    assert ref() is None
    assert grc.stats()["entries"] == 0


def test_missing_file_error_unchanged(tmp_path):
    with pytest.raises(Exception) as cached:
        grc.get_reader(str(tmp_path / "nope.gguf"))
    with pytest.raises(Exception) as direct:
        gguf.GGUFReader(str(tmp_path / "nope.gguf"))
    assert type(cached.value) is type(direct.value)


def test_concurrent_get_reader_single_object(gguf_file):
    results = []
    barrier = threading.Barrier(8)

    def work():
        barrier.wait()
        results.append(grc.get_reader(gguf_file))

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 8
    assert all(r is results[0] for r in results)
    assert grc.stats()["parses"] == 1


def test_converted_functions_match_original(gguf_file):
    ref = gguf.GGUFReader(gguf_file)

    # tokenizer / lm_head helpers
    assert gguf_utils.extract_vocab_size_from_gguf(gguf_file) == len(
        ref.get_field(gguf.Keys.Tokenizer.LIST).contents()
    ) == N_TOKENS
    assert gguf_utils.extract_lm_head_from_gguf(gguf_file) is True

    # weight_utils helpers
    expected_extra = [
        NAME_MAP[k]
        for k in set(NAME_MAP) - {t.name for t in ref.tensors}
    ]
    assert sorted(
        weight_utils.get_gguf_extra_tensor_names(gguf_file, NAME_MAP)
    ) == sorted(expected_extra)
    assert weight_utils.get_gguf_weight_type_map(gguf_file, NAME_MAP) == {
        NAME_MAP[t.name]: t.tensor_type.name for t in ref.tensors if t.name in NAME_MAP
    }
    assert set(weight_utils.get_gguf_unquantized_params([gguf_file])) == {
        t.name for t in ref.tensors if t.tensor_type.name in ("F32", "BF16", "F16")
    }

    # weight iterator: identical names, types, bytes
    got = list(weight_utils.gguf_quant_weights_iterator_multi([gguf_file], NAME_MAP))
    exp = []
    for t in ref.tensors:
        if t.name not in NAME_MAP:
            continue
        name = NAME_MAP[t.name]
        if t.tensor_type.name not in ("F32", "BF16", "F16"):
            exp.append((name.replace("weight", "qweight_type"), int(t.tensor_type)))
            name = name.replace("weight", "qweight")
        exp.append((name, np.asarray(t.data)))
    assert len(got) == len(exp)
    for (gn, gt), (en, et) in zip(got, exp):
        assert gn == en
        if isinstance(et, int):
            assert int(gt) == et
        else:
            assert np.array_equal(gt.numpy(), et)

    # qwen35 metadata dict
    orig_meta = {}
    for key in ref.fields.keys():
        f = ref.get_field(key)
        orig_meta[key] = f.contents() if f is not None else None
    got_meta = qwen35_config._read_gguf_metadata(gguf_file)
    assert got_meta.keys() == orig_meta.keys()
    for k in orig_meta:
        g, o = got_meta[k], orig_meta[k]
        if isinstance(o, np.ndarray) or isinstance(g, np.ndarray):
            assert np.array_equal(np.asarray(g), np.asarray(o)), k
        elif isinstance(o, list):
            assert isinstance(g, list) and list(g) == list(o), k
        else:
            assert g == o, k
    # returned dict is a private copy
    got_meta["general.architecture"] = "mutated"
    assert qwen35_config._read_gguf_metadata(gguf_file)["general.architecture"] == "qwen35"


def test_default_adapter_partition_names_match(gguf_file):
    assert grc.tensor_names(gguf_file) == {t.name for t in gguf.GGUFReader(gguf_file).tensors}


def test_parse_counter_is_one_after_all_converted_calls(gguf_file):
    grc._reset_for_tests()
    gguf_utils.extract_vocab_size_from_gguf(gguf_file)
    gguf_utils.extract_lm_head_from_gguf(gguf_file)
    weight_utils.get_gguf_extra_tensor_names(gguf_file, NAME_MAP)
    weight_utils.get_gguf_weight_type_map(gguf_file, NAME_MAP)
    weight_utils.get_gguf_unquantized_params([gguf_file])
    list(weight_utils.gguf_quant_weights_iterator_multi([gguf_file], NAME_MAP))
    qwen35_config._read_gguf_metadata(gguf_file)
    qwen35_config._read_gguf_metadata(gguf_file)
    grc.tensor_names(gguf_file)
    assert grc.stats()["parses"] == 1


def test_derived_values_computed_once(gguf_file, monkeypatch):
    calls = {"n": 0}
    real = gguf.GGUFReader.get_field

    def counting(self, key):
        if key == gguf.Keys.Tokenizer.LIST:
            calls["n"] += 1
        return real(self, key)

    monkeypatch.setattr(gguf.GGUFReader, "get_field", counting)
    for _ in range(3):
        assert grc.vocab_size(gguf_file) == N_TOKENS
    assert calls["n"] == 1


def test_clear_logs_counters_once(gguf_file, monkeypatch):
    msgs = []
    monkeypatch.setattr(grc.logger, "info", lambda fmt, *a: msgs.append(fmt % a))
    grc.get_reader(gguf_file)
    grc.get_reader(gguf_file)
    grc.clear()
    grc.clear()  # nothing new: no second line
    assert len(msgs) == 1
    assert "parses=" in msgs[0] and "hits=1" in msgs[0]


def test_all_plugin_py_files_end_with_newline():
    # vLLM's AOT compile cache stores inspect.getsource() (adds "\n") and
    # verifies against open().read(); a missing final newline recompiles
    # every boot.
    root = Path(vllm_gguf_plugin.__file__).resolve().parent
    bad = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if p.stat().st_size and not p.read_bytes().endswith(b"\n")
    ]
    assert not bad, bad


# ------------------------------------------------ review fixes: stat/evict/copies


def test_memoize_stats_once(gguf_file, monkeypatch):
    calls = {"n": 0}
    real = grc._key_for

    def counting(path):
        calls["n"] += 1
        return real(path)

    monkeypatch.setattr(grc, "_key_for", counting)
    assert grc.vocab_size(gguf_file) == N_TOKENS
    assert calls["n"] == 1


def test_stale_entries_evicted_on_key_change(gguf_file):
    grc.vocab_size(gguf_file)
    assert grc.stats()["entries"] == 1
    st = os.stat(gguf_file)
    os.utime(gguf_file, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    grc.vocab_size(gguf_file)
    assert grc.stats()["entries"] == 1
    assert len(grc._memo) == 1
    assert len(grc._readers) == 1


def test_tensor_type_names_read_only(gguf_file):
    m = grc.tensor_type_names(gguf_file)
    with pytest.raises(TypeError):
        m["x"] = "F32"  # type: ignore[index]
    assert m["output.weight"] == "F16"


def test_metadata_container_values_are_private_copies(gguf_file):
    def compute(r):
        return {"toks": list(r.get_field(gguf.Keys.Tokenizer.LIST).contents()),
                "arr": np.arange(3)}

    a = grc.metadata(gguf_file, compute)
    a["toks"].append("x")
    a["arr"][0] = 99
    b = grc.metadata(gguf_file, compute)
    assert len(b["toks"]) == N_TOKENS
    assert b["arr"][0] == 0


# ------------------------------------------------ release hooks


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _cfg(spec):
    return _Obj(speculative_config=spec)


def test_is_last_load_no_spec():
    from vllm_gguf_plugin.loader import _is_last_load_in_process as last

    target = _Obj()
    assert last(_cfg(None), target) is True
    assert last(_Obj(), target) is True  # attribute missing entirely


def test_is_last_load_mtp_target_then_draft():
    from vllm_gguf_plugin.loader import _is_last_load_in_process as last

    target, draft = _Obj(), _Obj()
    cfg = _cfg(_Obj(draft_model_config=draft))
    assert last(cfg, target) is False  # draft still pending: keep cache
    assert last(cfg, draft) is True
    # a copied/rewrapped draft config is NOT recognised (documented fragility)
    assert last(cfg, _Obj()) is False


def test_is_last_load_ngram_and_custom_share_target_config():
    from vllm_gguf_plugin.loader import _is_last_load_in_process as last

    target = _Obj()
    # ngram / custom class set draft_model_config = target_model_config
    assert last(_cfg(_Obj(draft_model_config=target)), target) is True
    # spec config present but no draft model config
    assert last(_cfg(_Obj(draft_model_config=None)), target) is True


def _loader(monkeypatch, impl):
    from vllm_gguf_plugin.loader import GGUFModelLoader

    ldr = object.__new__(GGUFModelLoader)
    monkeypatch.setattr(GGUFModelLoader, "_load_model_impl", impl)
    cleared = []
    monkeypatch.setattr(grc, "clear", lambda: cleared.append(1))
    return ldr, cleared


def test_load_model_clears_after_last_load(monkeypatch):
    ldr, cleared = _loader(monkeypatch, lambda self, v, m, p="": "model")
    target = _Obj()
    assert ldr.load_model(_cfg(None), target) == "model"
    assert cleared == [1]


def test_load_model_keeps_cache_for_non_last_load(monkeypatch):
    ldr, cleared = _loader(monkeypatch, lambda self, v, m, p="": "model")
    target, draft = _Obj(), _Obj()
    cfg = _cfg(_Obj(draft_model_config=draft))
    ldr.load_model(cfg, target)
    assert cleared == []
    ldr.load_model(cfg, draft)
    assert cleared == [1]


def test_load_model_clears_even_if_last_load_raises(monkeypatch):
    def boom(self, v, m, p=""):
        raise RuntimeError("load failed")

    ldr, cleared = _loader(monkeypatch, boom)
    with pytest.raises(RuntimeError):
        ldr.load_model(_cfg(None), _Obj())
    assert cleared == [1]


def test_load_model_non_last_raise_does_not_clear(monkeypatch):
    def boom(self, v, m, p=""):
        raise RuntimeError("target failed")

    ldr, cleared = _loader(monkeypatch, boom)
    target, draft = _Obj(), _Obj()
    with pytest.raises(RuntimeError):
        ldr.load_model(_cfg(_Obj(draft_model_config=draft)), target)
    assert cleared == []


def test_create_engine_config_patch_clears(monkeypatch):
    from vllm.engine.arg_utils import EngineArgs

    from vllm_gguf_plugin import plugin

    calls = []

    def fake_create(self, *a, **kw):
        calls.append((a, kw))
        if kw.get("raise_"):
            raise ValueError("bad config")
        return "cfg"

    monkeypatch.setattr(EngineArgs, "create_engine_config", fake_create)
    monkeypatch.delattr(EngineArgs, "_gguf_create_engine_config_patched", raising=False)
    cleared = []
    monkeypatch.setattr(grc, "clear", lambda: cleared.append(1))

    plugin._patch_engine_config_cache_release()
    assert EngineArgs.create_engine_config(object(), 1, k=2) == "cfg"
    assert calls == [((1,), {"k": 2})] and cleared == [1]
    with pytest.raises(ValueError):
        EngineArgs.create_engine_config(object(), raise_=True)
    assert cleared == [1, 1]  # cleared even when config creation raises
    # idempotent: a second patch call does not double-wrap
    plugin._patch_engine_config_cache_release()
    EngineArgs.create_engine_config(object())
    assert cleared == [1, 1, 1]
