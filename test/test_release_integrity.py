"""Exercise real fitted encoders and checkpoints with isolated Redis rows."""

import pandas as pd
import pytest
import torch
from algorithm.feature.feature_space import FeatureSpace
from algorithm.rank.lr import LRModel

from core.server.proto import Model, UserItems
from core.server import main as server


def fit_sidecar(path, users, scale):
    space = FeatureSpace.for_model(
        "lr", selection={"user": ["user.age"], "candidate": ["item.weight"]}
    ).fit(pd.DataFrame(users), pd.DataFrame([
        {"id": "a", "weight": scale}, {"id": "b", "weight": scale * 2},
    ]))
    space.save(path)
    return space.dim


@pytest.mark.parametrize("sync", [0, 2])
def test_refresh_pins_encoder_but_reads_live_rows(tmp_path, monkeypatch, sync):
    svc = server.model_service
    monkeypatch.setattr(svc, "sync_interval", sync)
    users = [{"id": "u", "age": 22}, {"id": "v", "age": 42}]
    items = [{"id": "a", "weight": 1}, {"id": "b", "weight": 2}]
    rows = {"user:*": users, "item:*": items}
    monkeypatch.setattr(server.feature_service.source, "batch_load",
                        lambda pattern, batch_size: dict(enumerate(rows.get(pattern, []))))
    path = tmp_path / "lr.pth"
    sidecar = tmp_path / "lr.features.json"
    dim = fit_sidecar(sidecar, users, 1)
    model = LRModel(dim)
    with torch.no_grad():
        model.linear.weight.fill_(1)
        model.linear.bias.zero_()
    torch.save(model.state_dict(), path)
    release = Model(type="lr", model=str(path), feature=str(sidecar))
    svc.load(release)
    record = svc.state_path("item").read_bytes()
    original = svc.current("item")
    request = UserItems(user_id="u", candidate_ids=["a", "b"])
    before = server.score(request)["data"]
    assert fit_sidecar(sidecar, users, 10) == dim
    assert svc.refresh_features("item", force=True)
    assert server.score(request)["data"] == before
    assert svc.current("item").snapshot["space"] is original.snapshot["space"]
    items[1]["weight"] = 1
    assert svc.refresh_features("item", force=True)
    assert server.score(request)["data"]["b"] == pytest.approx(before["a"])
    assert svc.state_path("item").read_bytes() == record

    # Restart must not silently pair old weights with the modified encoder either.
    svc.clean()
    with pytest.raises(ValueError, match="digest|artifact"):
        svc.restore("item")
    assert svc.current("item") is None
    assert svc.state_path("item").read_bytes() == record
    svc.load(release)
    assert server.score(request)["data"]["a"] != before["a"]
