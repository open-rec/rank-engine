import threading
from types import SimpleNamespace

import numpy as np

from helpers import install_model
from core.service.feature_refresh import refresh_interval
from core.server import main as server
from algorithm.rank.lr import LRModel
from core.server.proto import UserItems


def test_slow_refresh_does_not_block_scoring_or_duplicate_workers(monkeypatch):
    active = LRModel(2)
    active.feature_snapshot = {
        'users': {'u': np.array([1.0])},
        'items': {'i': np.array([2.0])},
        'feature_file': 'features.json', 'loaded_at': 0,
    }
    install_model(active, target="item")
    monkeypatch.setattr(server.Config.MODEL, 'FEATURE_REFRESH_SECONDS', 10)
    started, release, scored = threading.Event(), threading.Event(), threading.Event()
    calls, results = [], []

    def refresh(target):
        calls.append(target)
        started.set()
        assert release.wait(5)

    monkeypatch.setattr(server.model_service, 'refresh_features', refresh)

    def score():
        results.append(server.score(UserItems(user_id='u', item_ids=['i'])))
        scored.set()

    request = threading.Thread(target=score)
    request.start()
    worker = None
    try:
        assert started.wait(2)
        with server.model_service.refresh.lock:
            worker = server.model_service.refresh.workers['item']
        assert scored.wait(2), 'inference waited for feature refresh'
        for _ in range(10):
            server.model_service.schedule_feature_refresh('item')
        assert calls == ['item']
        assert results[0]['code'] == 0
    finally:
        release.set()
        request.join(5)
        if worker:
            worker.join(5)


def test_failed_refresh_keeps_snapshot_and_throttles_retries(monkeypatch):
    snapshot = {'feature_file': 'features.json', 'loaded_at': 0}
    active = SimpleNamespace(feature_snapshot=snapshot)
    install_model(active, target="item")
    monkeypatch.setattr(server.Config.MODEL, 'FEATURE_REFRESH_SECONDS', 60)
    calls = []

    def fail(target):
        calls.append(target)
        raise ConnectionError('offline')

    monkeypatch.setattr(server.model_service, 'refresh_features', fail)
    server.model_service.schedule_feature_refresh('item')
    with server.model_service.refresh.lock:
        worker = server.model_service.refresh.workers.get('item')
    if worker:
        worker.join(5)
    server.model_service.schedule_feature_refresh('item')
    assert calls == ['item']
    assert server.model_service.current("item").snapshot is snapshot


def test_clean_during_refresh_does_not_reactivate_removed_model(monkeypatch):
    active = SimpleNamespace(dim=2, feature_snapshot={'feature_file': 'features.json'})
    install_model(active, target="item")

    def prepare(path, space):
        server.model_service.clean()
        return {'dim': 2}

    monkeypatch.setattr(server.feature_service, 'build_snapshot', prepare)
    server.model_service.refresh_features('item', force=True)
    assert server.model_service.current("item") is None


def test_full_refresh_only_rebuilds_stale_target(monkeypatch):
    import time
    from unittest.mock import Mock

    svc = server.model_service
    previous = {"feature_file": "user.json", "target_type": "user", "dim": 2,
                "loaded_at": time.monotonic(), "users": {}, "items": {}}
    runtime = install_model(LRModel(2), target="user", snapshot=previous)
    build = Mock(return_value=dict(previous))
    monkeypatch.setattr(server.feature_service, "build_snapshot", build)
    monkeypatch.setattr(server.Config.MODEL, "FEATURE_REFRESH_SECONDS", 60)
    assert not svc.refresh_features("user")
    monkeypatch.setattr("core.service.feature_refresh.time.monotonic", lambda: previous["loaded_at"] + 61)
    assert svc.refresh_features("user")
    assert svc.current("user") is not runtime
    assert svc.current("item") is None
    monkeypatch.setattr(server.Config.MODEL, "FEATURE_REFRESH_SECONDS", 0)
    assert not svc.refresh_features("user")
    build.assert_called_once_with("user.json", None)


def test_item_misses_coalesce_and_respect_replay_and_disabled_refresh(monkeypatch):
    import time
    active = LRModel(2)
    active.feature_snapshot = {
        'users': {'u': np.array([1.0])}, 'items': {},
        'feature_file': 'features.json', 'loaded_at': time.monotonic() - 20,
    }
    install_model(active, target="item")
    monkeypatch.setattr(server.Config.MODEL, 'FEATURE_REFRESH_SECONDS', 300)
    monkeypatch.setattr(server.Config.MODEL, 'FEATURE_MISS_REFRESH_SECONDS', 10)
    monkeypatch.setattr(server.Config.SERVER, 'REPLAY_EPOCH_SECONDS', 1000)
    calls = []
    def refresh(target, *, missing=False):
        calls.append((target, missing))
        return True
    monkeypatch.setattr(server.model_service, 'refresh_features', refresh)
    assert refresh_interval('item', True) == 300
    monkeypatch.setattr(server.Config.SERVER, 'REPLAY_EPOCH_SECONDS', 0)
    assert refresh_interval('user', True) == 300
    assert refresh_interval('item', False) == 300
    assert refresh_interval('item', True) == 10
    for _ in range(10):
        result = server.score(UserItems(user_id='u', item_ids=['new']))
        assert result['data'] == {'new': 0.0}
    with server.model_service.refresh.lock:
        worker = server.model_service.refresh.workers.get('item')
    if worker:
        worker.join(5)
    assert calls == [('item', True)]
    monkeypatch.setattr(server.Config.MODEL, 'FEATURE_REFRESH_SECONDS', 0)
    assert refresh_interval('item', True) == 0
