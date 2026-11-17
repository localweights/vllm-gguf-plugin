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
        assert np.array_equal(np.asarray(got_meta[k], dtype=object), np.asarray(orig_meta[k], dtype=object)) or got_meta[k] == orig_meta[k]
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
