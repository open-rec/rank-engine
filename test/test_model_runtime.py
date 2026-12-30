"""Check optional publication storage using independent model service instances."""

import sqlite3
from pathlib import Path

import pytest

from core.server import main as server
from helpers import set_default
from core.service.model_service import ModelService
from core.service.runtime_store import RuntimeConflict, RuntimeUnavailable
from test_recovery_health import checkpoint


def managed(monkeypatch, path, namespace="example"):
    monkeypatch.setenv("RANK_RUNTIME_URL", f"sqlite://{path}")
    monkeypatch.setenv("RANK_RUNTIME_NAMESPACE", namespace)
    return ModelService(server.feature_service)


def default_model(tmp_path, monkeypatch):
    info = checkpoint(tmp_path, monkeypatch, name="default")
    set_default(monkeypatch, "item", info.model, info.feature)
    return info


def test_matching_release_keeps_verified_default_in_memory(tmp_path, monkeypatch):
    default = default_model(tmp_path, monkeypatch)
    path = tmp_path / "runtime.db"
    follower = managed(monkeypatch, path)
    follower.startup()
    original = follower.current("item")
    writer = managed(monkeypatch, path)
    writer.load(default)
    follower.synchronize("item")
    assert follower.current("item") is original
    assert follower.applied == writer.applied
    assert follower.runtime_status()["source"]["item"] == "runtime"


def test_publication_changed_during_preparation_is_retried(tmp_path, monkeypatch):
    path = tmp_path / "runtime.db"
    writer = managed(monkeypatch, path)
    reader = managed(monkeypatch, path)
    writer.load(checkpoint(tmp_path, monkeypatch))
    newer = checkpoint(tmp_path, monkeypatch, name="newer")
    prepare = reader._prepare_runtime

    def publish_while_preparing(*args):
        runtime = prepare(*args)
        writer.load(newer)
        return runtime

    monkeypatch.setattr(reader, "_prepare_runtime", publish_while_preparing)
    with pytest.raises(ValueError, match="publication changed"):
        reader.restore("item")
    assert reader.current("item") is None
    assert reader.stale == {"item"}
    reader.synchronize("item")
    assert reader.current("item").info["path"] == newer.model
    assert not reader.stale


@pytest.mark.parametrize("target", ["item", "user"])
def test_replicas_on_independent_volumes_follow_publication_and_rollback(tmp_path, monkeypatch, target):
    path = tmp_path / "runtime.db"
    writer = managed(monkeypatch, path)
    first = checkpoint(tmp_path, monkeypatch, target)
    writer.load(first)
    writer.load(first)
    assert writer.installed == {target: 1}
    assert not writer.state_path(target).exists()
    monkeypatch.setattr(server.Config.MODEL, "STATE_DIR", str(tmp_path / "empty"))
    follower = managed(monkeypatch, path)
    follower.restore(target)
    original = follower.current(target)
    follower.synchronize(target)
    assert original is follower.current(target)
    assert follower.applied == writer.applied
    second = checkpoint(tmp_path, monkeypatch, target, name="new")
    writer.load(second)
    with pytest.raises(RuntimeConflict):
        follower.load(first)
    assert follower.current(target) is original
    follower.synchronize(target)
    assert follower.installed == {target: 2}
    assert follower.current(target).info["path"] == second.model
    writer.load(first)
    follower.synchronize(target)
    assert follower.installed == {target: 3}
    assert follower.current(target).info["path"] == first.model
    isolated = managed(monkeypatch, path, "other")
    isolated.restore(target)
    assert isolated.current(target) is None


def test_cold_start_without_storage_then_rejoin_and_survive_disconnect(tmp_path, monkeypatch):
    path = tmp_path / "disconnected" / "runtime.db"
    default = default_model(tmp_path, monkeypatch)
    follower = managed(monkeypatch, path)
    follower.startup()
    assert follower.current("item").info["path"] == default.model
    assert not follower.stale
    assert follower.runtime_status()["unavailable_targets"] == ["item", "user"]
    monkeypatch.setattr(server, "model_service", follower)
    metric = b'openrec_rank_runtime_unavailable{target_type="item"}'
    assert metric + b" 1.0" in server.metrics().body
    active = follower.current("item")
    release = checkpoint(tmp_path, monkeypatch)
    with pytest.raises(RuntimeUnavailable):
        follower.load(release)
    assert follower.current("item") is active
    assert not follower.state_path("item").exists()
    path.parent.mkdir()
    writer = managed(monkeypatch, path)
    writer.startup()
    assert writer.store.read("item").version == 0
    writer.load(release)
    follower.synchronize("item")
    follower.synchronize("user")
    assert follower.runtime_status()["unavailable_targets"] == []
    assert metric + b" 0.0" in server.metrics().body
    assert follower.current("item").info["path"] == release.model
    path.parent.rename(tmp_path / "gone")
    follower.synchronize("item")
    assert follower.current("item").info["path"] == release.model
    assert not follower.stale
    follower.clean()
    with pytest.raises(RuntimeUnavailable):
        follower.restore("item")
    assert follower.current("item") is None


@pytest.mark.parametrize("broken", ["artifact", "snapshot"])
def test_bad_publication_never_authorizes_default(tmp_path, monkeypatch, broken):
    path = tmp_path / "runtime.db"
    default_model(tmp_path, monkeypatch)
    published = checkpoint(tmp_path, monkeypatch)
    writer = managed(monkeypatch, path)
    writer.load(published)
    if broken == "artifact":
        Path(published.model).write_bytes(b"wrong bytes")
    else:
        with sqlite3.connect(path) as db:
            db.execute("UPDATE openrec_rank_runtime SET snapshot = 'corrupt'")
    follower = managed(monkeypatch, path)
    with pytest.raises(ValueError, match="digest"):
        follower.restore("item")
    assert follower.current("item") is None
    assert "item" in follower.stale


def test_failed_legacy_import_retries_without_silently_loading_defaults(tmp_path, monkeypatch):
    default_model(tmp_path, monkeypatch)
    release = checkpoint(tmp_path, monkeypatch)
    server.model_service.load(release)
    db = tmp_path / "online" / "runtime.db"
    db.parent.mkdir()
    service = managed(monkeypatch, db, "")
    checkpoint_path = Path(release.model)
    original = checkpoint_path.read_bytes()
    checkpoint_path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="digest"):
        service.restore("item")
    assert service.store.read("item").version == 0
    disconnected = tmp_path / "offline"
    db.parent.rename(disconnected)
    with pytest.raises(RuntimeUnavailable):
        service.restore("item")
    assert service.current("item") is None
    disconnected.rename(db.parent)
    checkpoint_path.write_bytes(original)
    service.restore("item")
    assert service.current("item").info["path"] == release.model
    assert service.installed == {"item": 1}


def test_migrate_verified_file_once_and_reject_revision_regression(tmp_path, monkeypatch):
    first = checkpoint(tmp_path, monkeypatch)
    server.model_service.load(first)
    path = tmp_path / "runtime.db"
    service = managed(monkeypatch, path, "")
    service.restore("item")
    assert service.current("item").info["path"] == first.model
    assert service.installed == {"item": 1}
    second = checkpoint(tmp_path, monkeypatch, name="new")
    service.load(second)
    reader = managed(monkeypatch, path, "")
    reader.restore("item")
    assert reader.current("item").info["path"] == second.model
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM openrec_rank_runtime WHERE revision = 2")
    with pytest.raises(ValueError, match="regressed"):
        reader.synchronize("item")
    assert reader.current("item").info["path"] == second.model
    assert reader.stale == {"item"}


@pytest.mark.parametrize("target", ["item", "user"])
def test_reset_database_cannot_reimport_a_retired_release(tmp_path, monkeypatch, target):
    first = checkpoint(tmp_path, monkeypatch, target, name="A")
    server.model_service.load(first)
    path = tmp_path / "runtime.db"
    writer = managed(monkeypatch, path, "")
    legacy = writer.state_path(target)
    original = legacy.read_bytes()
    writer.restore(target)
    assert not legacy.exists()
    assert legacy.with_suffix(".migrated.json").read_bytes() == original
    second = checkpoint(tmp_path, monkeypatch, target, name="B")
    writer.load(second)
    # A replacement volume may contain both the archive and a restored copy.
    legacy.write_bytes(original)
    path.rename(tmp_path / "backup.db")
    cold = managed(monkeypatch, path, "")
    fallback = checkpoint(tmp_path, monkeypatch, target, name="configured")
    set_default(monkeypatch, target, fallback.model, fallback.feature)
    cold.restore(target)
    assert cold.current(target).info["path"] == fallback.model
    assert cold.store.read(target).version == 0
    with pytest.raises(ValueError, match="regressed"):
        writer.synchronize(target)
    assert writer.current(target).info["path"] == second.model


def test_following_a_publication_retires_other_volumes_legacy_state(tmp_path, monkeypatch):
    server.model_service.load(checkpoint(tmp_path, monkeypatch, name="A"))
    path = tmp_path / "shared.db"
    reader = managed(monkeypatch, path, "")
    writer = managed(monkeypatch, path, server.Config.MODEL.STATE_DIR)
    second = checkpoint(tmp_path, monkeypatch, name="B")
    writer.load(second)
    assert reader.state_path("item").is_file()
    reader.restore("item")
    assert reader.current("item").info["path"] == second.model
    assert not reader.state_path("item").exists()
    assert reader.state_path("item").with_suffix(".migrated.json").is_file()


@pytest.mark.parametrize("readback", [True, False])
def test_commit_acknowledgement_loss_is_not_a_rejection(tmp_path, monkeypatch, readback):
    from core.server.error_code import ErrorCode, ReException

    db = tmp_path / "runtime.db"
    svc = managed(monkeypatch, db)
    monkeypatch.setattr(server, "model_service", svc)
    first = checkpoint(tmp_path, monkeypatch, name="A")
    new = checkpoint(tmp_path, monkeypatch, name="B")
    svc.load(first)
    connect = sqlite3.connect

    class LostAck(sqlite3.Connection):
        def __exit__(self, *args):
            super().__exit__(*args)
            raise sqlite3.OperationalError("lost commit response")

    calls = []

    def lose_ack(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            return connect(*args, **kwargs, factory=LostAck)
        if not readback:
            raise sqlite3.OperationalError("unreachable")
        return connect(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", lose_ack)
        if readback:
            assert server.load_model(new)["data"]["runtime_revision"] == 2
        else:
            with pytest.raises(ReException) as error:
                server.load_model(new)
            assert error.value.error_code == ErrorCode.PUBLICATION_UNKNOWN
            assert svc.current("item").info["path"] == first.model
    if not readback:
        with pytest.raises(ReException) as error:
            server.current_model("item")
        assert error.value.error_code == ErrorCode.PUBLICATION_UNKNOWN
        svc.synchronize("item")
    confirmed = server.current_model("item")["data"]
    assert confirmed["runtime_revision"] == 2
    assert confirmed["path"] == new.model
    assert server.load_model(new)["data"] == confirmed
    assert svc.store.read("item").version == 2


def test_unavailable_conflict_and_invalid_artifact_have_distinct_codes(tmp_path, monkeypatch):
    from core.server.error_code import ErrorCode, ReException

    path = tmp_path / "runtime.db"
    svc = managed(monkeypatch, path)
    monkeypatch.setattr(server, "model_service", svc)
    release = checkpoint(tmp_path, monkeypatch)
    competing = checkpoint(tmp_path, monkeypatch, name="other")
    managed(monkeypatch, path).load(competing)
    with pytest.raises(ReException) as error:
        server.load_model(release)
    assert error.value.error_code == ErrorCode.RUNTIME_CONFLICT
    invalid = release.model_dump()
    invalid["expected_digests"] = {"model": "0" * 64, "feature": "0" * 64}
    with pytest.raises(ReException) as error:
        server.load_model(server.Model(**invalid))
    assert error.value.error_code == ErrorCode.LOAD_MODEL_FAILED
    offline = managed(monkeypatch, tmp_path / "gone" / "runtime.db")
    monkeypatch.setattr(server, "model_service", offline)
    with pytest.raises(ReException) as error:
        server.load_model(release)
    assert error.value.error_code == ErrorCode.RUNTIME_UNAVAILABLE


def test_item_refresh_does_not_block_user_lifecycle(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    svc = managed(monkeypatch, tmp_path / "runtime.db")
    svc.load(checkpoint(tmp_path, monkeypatch))
    started, finish = Event(), Event()

    def delay(*args):
        started.set()
        assert finish.wait(5)
        return None

    monkeypatch.setattr(svc.refresh, "full", delay)
    with ThreadPoolExecutor(max_workers=2) as pool:
        item = pool.submit(svc.refresh_features, "item", True)
        try:
            assert started.wait(2)
            request = checkpoint(tmp_path, monkeypatch, "user", name="user")
            assert pool.submit(svc.load, request).result(timeout=2)["target_type"] == "user"
            pool.submit(svc.synchronize, "user").result(timeout=2)
            assert pool.submit(svc.confirmed, "user").result(timeout=2)["runtime_revision"] == 1
            assert not item.done()
        finally:
            finish.set()
        assert not item.result()


def test_two_starting_replicas_share_one_import(tmp_path, monkeypatch):
    first = checkpoint(tmp_path, monkeypatch)
    server.model_service.load(first)
    db = tmp_path / "shared.db"
    peer = managed(monkeypatch, db, "")
    reader = managed(monkeypatch, db, "")
    prepare = reader._prepare_runtime

    def prepare_while_peer_migrates(*args):
        runtime = prepare(*args)
        peer.restore("item")
        return runtime

    monkeypatch.setattr(reader, "_prepare_runtime", prepare_while_peer_migrates)
    reader.restore("item")
    assert peer.applied == reader.applied
    assert reader.confirmed("item")["runtime_revision"] == 1
    assert not reader.stale
