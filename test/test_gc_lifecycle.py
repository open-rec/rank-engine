"""Test the worker lifecycle without freezing pytest's own interpreter."""

import asyncio
import sys
from unittest.mock import Mock, call

import pytest

from core.server import main as server
from core.server.config import thread_switch_ms


@pytest.mark.parametrize("value", ["-1", "0.5", "6"])
def test_invalid_switch_interval(monkeypatch, value):
    monkeypatch.setenv("RANK_THREAD_SWITCH_MS", value)
    with pytest.raises(ValueError):
        thread_switch_ms()


@pytest.mark.parametrize("milliseconds", [0, 1])
@pytest.mark.parametrize("failed_start", [False, True])
def test_switch_interval_is_scoped_to_worker_lifetime(monkeypatch, milliseconds, failed_start):
    original = sys.getswitchinterval()
    monkeypatch.setattr(server.Config.SERVER, "THREAD_SWITCH_MS", milliseconds)
    monkeypatch.setattr(server.Config.SERVER, "GC_FREEZE_STARTUP", False)
    monkeypatch.setattr(server.feature_delta, "enabled", lambda: False)

    def startup():
        assert sys.getswitchinterval() == pytest.approx(milliseconds / 1000 or original)
        if failed_start:
            raise RuntimeError("load failed")

    monkeypatch.setattr(server, "startup", startup)

    async def check():
        async with server.lifespan(server.app):
            assert sys.getswitchinterval() == pytest.approx(milliseconds / 1000 or original)

    if failed_start:
        with pytest.raises(RuntimeError, match="load failed"):
            asyncio.run(check())
    else:
        asyncio.run(check())
    assert sys.getswitchinterval() == pytest.approx(original)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("failed_start", [False, True])
def test_startup_freeze_precedes_models_and_runs_only_once(monkeypatch, enabled, failed_start):
    collector = Mock()
    collector.get_freeze_count.return_value = 375
    collector.get_threshold.return_value = (700, 10, 10)
    monkeypatch.setattr(server, "gc", collector)
    monkeypatch.setattr(server.Config.SERVER, "GC_FREEZE_STARTUP", enabled)
    monkeypatch.setattr(server.Config.SERVER, "GC_THRESHOLD", 7000)
    monkeypatch.setattr(server.feature_delta, "enabled", lambda: False)

    def startup():
        assert collector.freeze.call_count == int(enabled)
        if failed_start:
            raise RuntimeError("load failed")

    monkeypatch.setattr(server, "startup", startup)

    async def check():
        async with server.lifespan(server.app):
            pass

    server.freeze_startup_objects.cache_clear()
    try:
        for _ in range(2):
            if failed_start:
                with pytest.raises(RuntimeError, match="load failed"):
                    asyncio.run(check())
            else:
                asyncio.run(check())
        assert collector.collect.call_count == collector.freeze.call_count == int(enabled)
        if enabled:
            collector.assert_has_calls([call.collect(), call.freeze()])
        collector.unfreeze.assert_not_called()
        assert collector.set_threshold.call_args_list == [call(7000, 10, 10), call(700, 10, 10)] * 2
    finally:
        server.freeze_startup_objects.cache_clear()
