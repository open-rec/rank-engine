"""Incremental publication, snapshot consistency and bounded stream recovery."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from core.server import main as server
from helpers import install_model
from core.inference.batch import prepare_batch
from core.server.proto import UserItems
from core.service import feature_delta
from test_inference import serving_model


class Journal:
    def __init__(self):
        self.entries = []
        self.values = {}
        self.reads = []

    def append(self, key):
        identity = f"1-{len(self.entries)}".encode()
        self.entries.append((identity, {b"key": key.encode()}))
        return identity

    def xrange(self, stream, min, count):
        assert stream == feature_delta.STREAM
        return [row for row in self.entries if row[0] >= min][:count]

    def mget(self, keys):
        self.reads.extend(keys)
        return [json.dumps(self.values[k]).encode() if k in self.values else None for k in keys]


@pytest.fixture
def journal(monkeypatch):
    log = Journal()
    monkeypatch.setattr(server.Config.MODEL, "FEATURE_DELTA_SECONDS", 1)
    monkeypatch.setattr(server.Config.MODEL, "FEATURE_REFRESH_SECONDS", 300)
    monkeypatch.setattr(server.Config.SERVER, "REPLAY_EPOCH_SECONDS", 0)
    monkeypatch.setattr("core.service.feature_refresh.get_redis_client", lambda: Mock(client=log))
    return log


def model(log, kind="lr"):
    active = serving_model(kind)
    snapshot = active.feature_snapshot
    snapshot.update(change_cursor=log.append("user:{u}"), loaded_at=10.)
    return install_model(active, projected=True)


@pytest.mark.parametrize("kind", ["lr", "fm"])
def test_deduplicated_updates_and_deletes_match_fresh_executor(journal, kind):
    old = model(journal, kind)
    journal.append("item:{b}")
    journal.append("item:{c}")
    journal.append("user:{u}")
    journal.append("feature:item:{b}")
    journal.append("feature:session:{s}")
    journal.values = {
        "user:{u}": {"id": "u", "age": 39},
        "item:{c}": {"id": "c", "weight": 2},
        "feature:item:{b}": {"entityId": "b", "features": {"event_count": 7}},
        "feature:session:{s}": {"entityId": "s", "features": {"event_count": 1, "count": 4}},
    }
    assert server.model_service.refresh_delta("item") == "published"
    new = server.model_service.current("item")
    assert new is not old
    assert old.snapshot["items"].keys() == {"a", "b"}
    assert new.snapshot["items"].keys() == {"a", "c"}
    assert new.snapshot["items"]["a"] is old.snapshot["items"]["a"]
    assert new.snapshot["loaded_at"] == old.snapshot["loaded_at"]
    assert server.model_service.feature_stats()["item"]["delta_age_seconds"] >= 0
    assert journal.reads.count("item:{b}") == 1
    assert "item:{a}" not in journal.reads
    request = UserItems(user_id="u", session_id="s", candidate_ids=["c", "a"])
    batch = prepare_batch(request, new)
    reference = new.definition.prepare(new.loaded, new.snapshot)
    np.testing.assert_allclose(new.executor.score(batch), reference.score(batch), atol=1e-6)
    assert server.model_service.refresh_delta("item") == "idle"
    assert server.model_service.current("item") is new


def test_bad_payload_keeps_old_snapshot_and_retries_same_entry(journal):
    old = model(journal)
    cursor = journal.append("item:{c}")
    journal.values["item:{c}"] = {"id": "wrong"}
    with pytest.raises(ValueError, match="ID mismatch"):
        server.model_service.refresh_delta("item")
    assert server.model_service.current("item") is old
    journal.values["item:{c}"] = {"id": "c", "weight": 1}
    assert server.model_service.refresh_delta("item") == "published"
    assert server.model_service.current("item").snapshot["change_cursor"] == cursor


def test_trimmed_cursor_forces_reconciliation_and_never_advances_on_failure(journal, monkeypatch):
    old = model(journal)
    journal.entries.clear()
    refresh = Mock(side_effect=ConnectionError)
    monkeypatch.setattr(server.model_service, "refresh_features", refresh)
    with pytest.raises(ConnectionError):
        server.model_service.refresh_delta("item")
    refresh.assert_called_once_with("item", force=True)
    assert server.model_service.current("item") is old
    refresh.side_effect = None
    refresh.return_value = True
    assert server.model_service.refresh_delta("item") == "recovered"


def test_replay_and_manual_only_refresh_never_consume_live_events(journal, monkeypatch):
    model(journal)
    journal.append("user:{v}")
    monkeypatch.setattr(server.Config.SERVER, "REPLAY_EPOCH_SECONDS", 42)
    assert server.model_service.refresh_delta("item") == "disabled"
    monkeypatch.setattr(server.Config.SERVER, "REPLAY_EPOCH_SECONDS", 0)
    monkeypatch.setattr(server.Config.MODEL, "FEATURE_REFRESH_SECONDS", 0)
    assert server.model_service.refresh_delta("item") == "disabled"
    assert not journal.reads


def test_unload_during_refresh_prevents_stale_publication(journal, monkeypatch):
    model(journal)
    journal.append("item:{a}")
    read = journal.mget

    def remove(keys):
        install_model(None)
        return read(keys)

    monkeypatch.setattr(journal, "mget", remove)
    assert server.model_service.refresh_delta("item") == "skipped"
    assert server.model_service.current("item") is None


@pytest.mark.parametrize("kind", ["lr", "fm"])
def test_projected_update_and_append_do_not_mutate_serving_rows(journal, kind):
    old = model(journal, kind)
    old_ids, values = old.executor.projected.blocks["items"]
    original = values.copy()
    for key in ("a", "new"):
        journal.append("item:{" + key + "}")
        journal.values["item:{" + key + "}"] = {"id": key, "weight": 2}
        assert server.model_service.refresh_delta("item") == "published"
        new = server.model_service.current("item")
        ids, matrix = new.executor.projected.blocks["items"]
        assert ids.base is old_ids
        assert matrix is values
        assert key in ids
        batch = prepare_batch(UserItems(user_id="u", candidate_ids=[key, "b"]),
                              new)
        fresh = new.definition.prepare(new.loaded, new.snapshot)
        np.testing.assert_allclose(new.executor.score(batch), fresh.score(batch), atol=1e-6)
        np.testing.assert_array_equal(values, original)
        assert "new" not in old_ids


def test_delta_interval_and_monitor_lifecycle(journal, monkeypatch):
    import asyncio
    import gc
    import threading
    from core.server import config

    monkeypatch.setenv("FEATURE_DELTA_SECONDS", ".25")
    assert config.delta_interval() == .25
    for value in ("-1", "nan", "inf"):
        monkeypatch.setenv("FEATURE_DELTA_SECONDS", value)
        with pytest.raises(ValueError):
            config.delta_interval()
    monkeypatch.setattr(server.Config.SERVER, "GC_THRESHOLD", 7000)
    monkeypatch.setattr(server.model_service, "startup", lambda: None)
    targets = ("item", "user")
    running = {t: threading.Event() for t in targets}
    stopped = {t: threading.Event() for t in targets}

    def poll(models, target, stop):
        assert models is server.model_service
        running[target].set()
        if stop.wait(3):
            stopped[target].set()

    monkeypatch.setattr(server.feature_refresh, "poll_deltas", poll)

    async def check():
        initial = gc.get_threshold()
        listeners = list(gc.callbacks)
        async with server.lifespan(server.app):
            for target in targets:
                assert await asyncio.to_thread(running[target].wait, 1)
            assert len(gc.callbacks) == len(listeners) + 1
            assert gc.get_threshold()[0] == 7000
        assert all(event.is_set() for event in stopped.values())
        assert gc.callbacks == listeners
        assert gc.get_threshold() == initial

    asyncio.run(check())


def test_fetch_inclusive_anchor_and_recover_empty_start_overflow(journal, monkeypatch):
    cursor = journal.append("user:{u}")
    next_cursor = journal.append("user:{v}")
    monkeypatch.setattr(feature_delta, "LIMIT", 1)
    assert feature_delta.changes(journal, cursor) == (next_cursor, {"user": {"v"}})
    with pytest.raises(feature_delta.StreamGap):
        feature_delta.changes(journal, b"0-0")


def test_full_refresh_backoff_survives_delta_publication(journal, monkeypatch):
    active = model(journal)
    active.snapshot["loaded_at"] = server.time.monotonic() - 600
    refresh = Mock(side_effect=ConnectionError)
    monkeypatch.setattr(server.model_service, "refresh_features", refresh)
    for _ in range(2):
        server.model_service.schedule_feature_refresh("item")
        with server.model_service.refresh.lock:
            worker = server.model_service.refresh.workers.get("item")
        if worker:
            worker.join(3)
        journal.append("item:{b}")
        assert server.model_service.refresh_delta("item") == "published"
    refresh.assert_called_once_with("item")


def test_changed_user_is_also_reencoded_as_user_candidate(journal):
    active = serving_model("lr")
    snapshot = active.feature_snapshot
    space = snapshot["space"]
    space.target_type = "user"
    space.item_columns = space.user_columns
    snapshot.update(change_cursor=journal.append("user:{u}"), target_type="user",
                    items=snapshot["users"].copy())
    install_model(active, target="user")
    journal.append("user:{v}")
    journal.append("item:{ignored}")
    journal.values["user:{v}"] = {"id": "v", "age": 20}
    assert server.model_service.refresh_delta("user") == "published"
    current = server.model_service.current("user").snapshot
    np.testing.assert_array_equal(current["users"]["v"], current["items"]["v"])
    assert "item:{ignored}" not in journal.reads
    journal.append("user:{v}")
    journal.values.clear()
    server.model_service.refresh_delta("user")
    current = server.model_service.current("user").snapshot
    assert "v" not in current["users"] and "v" not in current["items"]


@pytest.mark.parametrize("kind", ["lr", "fm"])
def test_repeated_projected_updates_match_dense_and_rebuilt_batches(journal, kind, monkeypatch):
    from core.inference.rows import PatchedRows

    monkeypatch.setattr(PatchedRows, "_FLAT_LIMIT", 2)
    monkeypatch.setattr(PatchedRows, "_COUNT", 4)
    original = model(journal, kind)
    request = UserItems(user_id="u", session_id="s", candidate_ids=["a", "c", "b", "a", "absent"])
    retired = prepare_batch(request, original)
    initial = original.executor.score(retired)
    for step, (identity, weight) in enumerate([("c", 2), ("a", None), ("a", 3), ("c", None)]):
        key = "item:{" + identity + "}"
        if weight is None:
            journal.values.pop(key, None)
        else:
            journal.values[key] = dict(id=identity, weight=weight)
        journal.append(key)
        journal.append("user:{u}")
        journal.values["user:{u}"] = dict(id="u", age=21 + step)
        server.model_service.refresh_delta("item")
        active = server.model_service.current("item")
        batch = prepare_batch(request, active)
        scores = active.executor.score(batch)
        assert len(scores) == len(batch.candidate_ids)
        assert set(batch.missing_scores) == set(request.candidate_ids) - set(active.snapshot["items"])
        reference = active.definition.prepare(active.loaded, active.snapshot)
        np.testing.assert_allclose(scores, reference.score(batch), atol=1e-6)
        np.testing.assert_allclose(scores, active.loaded.predictor.predict(batch.matrix()), atol=1e-6)
        assert original.executor.score(retired) == initial


def test_projected_insert_into_empty_base_never_reads_offset_zero(journal):
    active = serving_model("fm")
    active.feature_snapshot.update(items={}, change_cursor=journal.append("user:{u}"))
    install_model(active, projected=True)
    journal.append("item:{new}")
    journal.values["item:{new}"] = {"id": "new", "weight": 2}
    server.model_service.refresh_delta("item")
    runtime = server.model_service.current("item")
    batch = prepare_batch(UserItems(user_id="u", candidate_ids=["new", "new"]), runtime)
    np.testing.assert_allclose(runtime.executor.score(batch),
                               runtime.loaded.predictor.predict(batch.matrix()), atol=1e-6)


def test_truncated_encoding_cannot_publish_an_accidental_deletion(journal, monkeypatch):
    previous = model(journal)
    for key in ("a", "b"):
        journal.append("item:{" + key + "}")
        journal.values["item:{" + key + "}"] = {"id": key, "weight": 2}
    monkeypatch.setattr(previous.snapshot["space"], "transform_items", lambda _: np.ones((1, 1)))
    with pytest.raises(ValueError):
        server.model_service.refresh_delta("item")
    assert server.model_service.current("item") is previous
    assert set(previous.snapshot["items"]) == {"a", "b"}
