"""Autotune cache scoping tests.

A tuning result may only be reused on the exact device and software stack that
produced it. These tests exercise the fingerprint/schema rules without touching
a real GPU.
"""

from __future__ import annotations

import json

from fable.optimizer import cache


def _key(**overrides):
    dims = {"M": 8, "K": 512, "H": 1024, "N": 512}
    return cache.make_key(
        overrides.get("kernel", "fused_mlp"),
        overrides.get("dims", dims),
        overrides.get("dtype", "float32"),
        overrides.get("activation", "gelu"),
        overrides.get("gated", False),
    )


def test_cache_key_changes_with_device_and_library_versions(monkeypatch):
    monkeypatch.setattr(cache, "device_fingerprint", lambda: {"device_id": "cuda:0", "triton_version": "3.9.0"})
    first = _key()
    monkeypatch.setattr(cache, "device_fingerprint", lambda: {"device_id": "cuda:1", "triton_version": "3.9.0"})
    second = _key()
    monkeypatch.setattr(cache, "device_fingerprint", lambda: {"device_id": "cuda:1", "triton_version": "3.10.0"})
    third = _key()
    assert first != second != third
    assert first != third


def test_cache_key_changes_with_workload(monkeypatch):
    monkeypatch.setattr(cache, "device_fingerprint", lambda: {"device_id": "cuda:0"})
    assert _key() != _key(dims={"M": 16, "K": 512, "H": 1024, "N": 512})
    assert _key() != _key(dtype="float16")
    assert _key() != _key(gated=True)


def test_store_records_fingerprint_and_rejects_old_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_CACHE_FILE", tmp_path / "autotune.json")
    monkeypatch.setattr(cache, "device_fingerprint", lambda: {"device_id": "cuda:0"})
    key = _key()
    cache.store(key, {"best_config": {"BLOCK_M": 16}})

    entry = cache.lookup(key)
    assert entry is not None
    assert entry["schema"] == cache.CACHE_SCHEMA
    assert entry["fingerprint"] == {"device_id": "cuda:0"}

    data = json.loads((tmp_path / "autotune.json").read_text(encoding="utf-8"))
    data[key]["schema"] = cache.CACHE_SCHEMA - 1
    (tmp_path / "autotune.json").write_text(json.dumps(data), encoding="utf-8")
    assert cache.lookup(key) is None


def test_invalidate_stale_drops_other_environments(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_CACHE_FILE", tmp_path / "autotune.json")
    monkeypatch.setattr(cache, "device_fingerprint", lambda: {"device_id": "cuda:0", "triton_version": "3.9.0"})
    key = _key()
    cache.store(key, {"best_config": {"BLOCK_M": 16}})

    monkeypatch.setattr(cache, "device_fingerprint", lambda: {"device_id": "cuda:0", "triton_version": "3.10.0"})
    removed = cache.invalidate_stale()
    assert removed == 1
    assert cache.all_entries() == {}
