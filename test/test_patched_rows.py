"""Immutable snapshot patches retain one base and only the latest edit per ID."""

import random
import weakref

import pytest

from core.inference.rows import PatchedRows, lookup


def test_delete_reinsert_and_single_base_after_many_patches(monkeypatch):
    monkeypatch.setattr(PatchedRows, "_FLAT_LIMIT", 8)
    monkeypatch.setattr(PatchedRows, "_COUNT", 4)
    rng = random.Random(123)
    keys = [str(i) for i in range(50)]
    base = {key: int(key) for key in keys[:25]}
    rows = base
    expected = base.copy()
    retired = []
    for turn in range(120):
        changed = set(rng.sample(keys, 6))
        updates = {key: turn for key in changed if rng.randrange(2)}
        for key in changed:
            expected.pop(key, None)
        expected.update(updates)
        rows = PatchedRows(rows, changed, updates)
        assert rows.base is base
        assert len(rows) == len(expected)
        assert dict(rows) == expected
        assert lookup(rows, keys) == list(map(expected.get, keys))
        assert rows.get("missing", -1) == -1
        with pytest.raises(KeyError):
            rows["missing"]
        if not turn % 10:
            retired.append((rows, expected.copy()))
    for old, reference in retired:
        assert dict(old) == reference
    previous = weakref.ref(rows)
    rows = PatchedRows(rows, {"0"}, {})
    assert previous() is None
    assert base["0"] == 0


def test_deletion_keeps_no_tombstone_for_a_transient_insert(monkeypatch):
    monkeypatch.setattr(PatchedRows, "_FLAT_LIMIT", 1)
    first = PatchedRows({"a": 3}, {"a", "b"}, {"b": 0})
    second = PatchedRows(first, {"b"}, {})
    assert not second and first["b"] == 0
    assert all("b" not in bucket for bucket in second._buckets)
    assert sum(x is not y for x, y in zip(first._buckets, second._buckets)) == 1
    assert lookup(second, ["a", "b", "a"]) == [None] * 3
    third = PatchedRows(second, {"a"}, {"a": 7})
    assert lookup(third, ["a", "b", "a"]) == [7, None, 7]
