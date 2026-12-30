import os
from importlib import import_module

import pytest
import torch

from core.server import main as server
from core.models.bootstrap import load_defaults


def pytest_configure(config):
    """A GPU run must exercise both serving backends, even with a cached image."""
    if os.getenv("RANK_TEST_DEVICE") != "cuda":
        return
    if not torch.cuda.is_available():
        raise pytest.UsageError("CUDA was requested but PyTorch cannot see a GPU in the container")
    for backend in ("cupy", "nvforest"):
        try:
            import_module(backend)
        except (ImportError, OSError) as error:
            raise pytest.UsageError(
                f"Cannot load {backend}. Rebuild with ./test.sh --build using requirements/cuda.txt"
            ) from error
    print(f"CUDA device 0: {torch.cuda.get_device_name(0)} (Torch {torch.__version__})")


@pytest.fixture(autouse=True)
def reset_rank_engine_state(monkeypatch, tmp_path):
    """Isolate serving state and configuration between tests."""
    server.model_service.runtimes.clear()
    server.model_service.applied.clear()
    server.model_service.sources.clear()
    server.model_service.stale.clear()
    server.model_service.published_targets.clear()
    server.model_service.refresh.attempts.clear()
    monkeypatch.setattr(server.Config.MODEL, "DEFAULTS", load_defaults({}))
    monkeypatch.setattr(server.Config.MODEL, "ROOT", str(tmp_path))
    monkeypatch.setattr(
        server.Config.MODEL, "STATE_DIR", str(tmp_path / "active")
    )
    monkeypatch.setattr(server.Config.MODEL, "REQUIRED", False)
    monkeypatch.setattr(server.Config.MODEL, "DEVICE", "cpu")
    yield
    server.model_service.runtimes.clear()
