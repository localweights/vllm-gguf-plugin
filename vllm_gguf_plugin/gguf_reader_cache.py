# SPDX-License-Identifier: Apache-2.0
"""Process-local cache of parsed ``gguf.GGUFReader`` objects.

``GGUFReader.__init__`` is a pure-Python metadata parse (including the
multi-hundred-thousand entry tokenizer arrays) that costs tens of seconds on
the big Qwen GGUFs.  The load path used to construct a reader for the same
file six or more times per process.  ``get_reader`` parses each file once per
process and hands out the same (read-only, mmap-backed) reader afterwards.

Also hosts per-reader memoization of the expensive *derived* values
(tokenizer-array ``contents()``, tensor name set, tensor type map, full
metadata dict), because sharing the reader alone does not avoid recomputing
those on every call.

Cache key: ``(realpath, st_ino, st_size, st_mtime_ns)`` so a replaced or
touched file is re-parsed.  ``clear()`` drops every reference (and with them
the mmaps); it is called once at the end of the process's last GGUF load.
"""

from __future__ import annotations

import copy
import gc
import os
import threading
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

import gguf
from vllm.logger import init_logger

# vLLM attaches its handler to the "vllm" logger tree only; a bare plugin module name is swallowed.
logger = init_logger("vllm.gguf_plugin." + __name__.rsplit(".", 1)[-1])

_Key = tuple[str, int, int, int]

_lock = threading.RLock()
_readers: dict[_Key, Any] = {}
# Derived-value memo per cache key.  Lives next to (not on) the reader so the
# reader object stays untouched, and is dropped together with it by clear().
_memo: dict[_Key, dict[str, Any]] = {}
_parses = 0
_hits = 0
_last_logged: tuple[int, int] = (0, 0)


def _key_for(path: Any) -> _Key | None:
    """Return the cache key for *path*, or None if it cannot be stat'ed."""
    try:
        real = os.path.realpath(os.fspath(path))
        st = os.stat(real)
    except OSError:
        return None
    return (real, st.st_ino, st.st_size, st.st_mtime_ns)


def _evict_stale_locked(key: _Key) -> None:
    """Drop readers/memos for the same realpath under an older key (lock held)."""
    for old in [k for k in _readers if k[0] == key[0] and k != key]:
        del _readers[old]
    for old in [k for k in _memo if k[0] == key[0] and k != key]:
        del _memo[old]


def _reader_for_key(key: _Key, path: Any) -> "gguf.GGUFReader":
    """Shared reader for an already-computed *key* (lock must be held)."""
    global _parses, _hits
    reader = _readers.get(key)
    if reader is not None:
        _hits += 1
        return reader
    _evict_stale_locked(key)
    reader = gguf.GGUFReader(path)
    _readers[key] = reader
    _parses += 1
    return reader


def get_reader(path: Any) -> "gguf.GGUFReader":
    """Return the shared ``GGUFReader`` for *path*, parsing it at most once.

    A path that cannot be stat'ed is passed straight to ``gguf.GGUFReader`` so
    the caller sees exactly the error it saw before the cache existed.
    """
    key = _key_for(path)
    if key is None:
        return gguf.GGUFReader(path)
    with _lock:
        return _reader_for_key(key, path)


def memoize(path: Any, name: str, fn: Callable[["gguf.GGUFReader"], Any]) -> Any:
    """Compute ``fn(reader)`` once per cached reader and remember the result.

    The path is stat'ed exactly once; the same key selects both the reader and
    the memo slot, so a file replaced mid-call can never store a new reader's
    value under the old key.  Uncacheable paths (stat fails) are computed every
    time and never stored.  The returned object is shared: callers must treat
    it as read-only.
    """
    key = _key_for(path)
    if key is None:
        return fn(gguf.GGUFReader(path))
    with _lock:
        slot = _memo.get(key)
        if slot is not None and name in slot:
            return slot[name]
        value = fn(_reader_for_key(key, path))
        _memo.setdefault(key, {})[name] = value
        return value


def stats() -> dict[str, int]:
    with _lock:
        return {"parses": _parses, "hits": _hits, "entries": len(_readers)}


def _reset_for_tests() -> None:
    """Drop everything including the counters (test isolation only)."""
    global _parses, _hits, _last_logged
    with _lock:
        _readers.clear()
        _memo.clear()
        _parses = _hits = 0
        _last_logged = (0, 0)
    gc.collect()


def clear() -> None:
    """Drop every cached reader and memoized value; log counters once."""
    global _last_logged
    with _lock:
        had = bool(_readers) or (_parses, _hits) != _last_logged
        n = len(_readers)
        _readers.clear()
        _memo.clear()
        if had:
            _last_logged = (_parses, _hits)
            logger.info(
                "gguf reader cache: parses=%d hits=%d (released %d reader%s)",
                _parses,
                _hits,
                n,
                "" if n == 1 else "s",
            )
    gc.collect()


# --------------------------------------------------------------- derived values


def tensor_names(path: Any) -> frozenset[str]:
    """All tensor names in the file."""
    return memoize(
        path, "tensor_names", lambda r: frozenset(t.name for t in r.tensors)
    )


def tensor_type_names(path: Any) -> Mapping[str, str]:
    """``{tensor name: quant type name}`` for every tensor (read-only view)."""
    return memoize(
        path,
        "tensor_type_names",
        lambda r: MappingProxyType({t.name: t.tensor_type.name for t in r.tensors}),
    )


def vocab_size(path: Any) -> int | None:
    """Length of the tokenizer token list, or None when the field is absent."""

    def _compute(reader):
        field = reader.get_field(gguf.Keys.Tokenizer.LIST)
        if field is None:
            return None
        return len(field.contents())

    return memoize(path, "vocab_size", _compute)


def has_output_weight(path: Any) -> bool:
    """True when the file contains an exact ``output.weight`` tensor."""
    return memoize(
        path,
        "has_output_weight",
        lambda r: any(t.name == "output.weight" for t in r.tensors),
    )


def metadata(path: Any, compute: Callable[["gguf.GGUFReader"], dict]) -> dict:
    """Full KV metadata dict built by *compute*.

    Returns a private copy: the dict and one level of container values
    (lists / arrays) are copied so callers cannot corrupt the memo.
    """
    shared = memoize(path, "metadata", compute)
    return {
        k: copy.copy(v) if isinstance(v, (list, dict, set)) or hasattr(v, "copy") else v
        for k, v in shared.items()
    }
