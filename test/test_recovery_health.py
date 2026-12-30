import gc
import json
import socket
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
import torch
import uvicorn

from algorithm.rank.fm import FMModel
from algorithm.rank.lr import LRModel
from core.server.proto import Model, UserItems
from helpers import active_model, active_info, install_model, set_default
from core.server import main as server


@pytest.fixture
def client():
    """Exercise HTTP with Uvicorn and a standard-library client."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    runtime = uvicorn.Server(
        uvicorn.Config(server.app, lifespan="off", log_level="critical")
    )
    thread = threading.Thread(
        target=runtime.run, kwargs={"sockets": [sock]}, daemon=True
    )
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not runtime.started:
            assert thread.is_alive() and time.monotonic() < deadline, (
                "HTTP server failed to start"
            )
            time.sleep(0.01)

        def request(path, body=None):
            data = json.dumps(body).encode() if body is not None else None
            req = Request(
                "http://127.0.0.1:%s%s" % (sock.getsockname()[1], path),
                data=data,
                headers={"Content-Type": "application/json"},
            )
            try:
                response = urlopen(req, timeout=5)
            except HTTPError as error:
                response = error
            with response:
                text = response.read().decode()
                return SimpleNamespace(
                    status_code=response.status,
                    url=response.geturl(),
                    text=text,
                    json=lambda: json.loads(text),
                )

        yield SimpleNamespace(
            get=request, post=lambda path, json: request(path, json)
        )
    finally:
        runtime.should_exit = True
        thread.join(timeout=10)
        sock.close()


def test_root_opens_docs_on_the_current_server(client):
    # The fixture uses an ephemeral port, so a hard-coded documentation URL fails.
    response = client.get("/")
    assert response.status_code == 200
    assert response.url.endswith("/docs")
    assert "/openapi.json" in response.text
    routes = client.get("/openapi.json").json()["paths"]
    assert "/" not in routes
    assert "/model/score" in routes


def checkpoint(
    tmp_path, monkeypatch, target="item", kind="lr", name="published"
):
    path = tmp_path / (name + ".pth")
    sidecar = tmp_path / f"{target}.features.json"
    sidecar.write_text(json.dumps({"target_type": target}))
    model = FMModel(4, factor_dim=3) if kind == "fm" else LRModel(4)
    torch.save(model.state_dict(), path)
    monkeypatch.setattr(
        server.feature_service,
        "prepare_all_features",
        lambda _: {
            "target_type": target,
            "model_type": kind,
            "dim": 4,
            "users": {"u": np.ones(2)},
            "items": {"c": np.ones(2)},
            "feature_file": str(sidecar),
        },
    )
    monkeypatch.setattr(server.feature_service, "build_snapshot",
                        lambda path, space: server.feature_service.prepare_all_features(path))
    return Model(
        model=str(path), type=kind, feature=str(sidecar)
    )


@pytest.mark.parametrize("target", ["item", "user"])
@pytest.mark.parametrize("kind", ["lr", "fm"])
def test_restart_restores_last_publication_and_rollback(
    tmp_path, monkeypatch, target, kind
):
    info = checkpoint(tmp_path, monkeypatch, target, kind)
    server.load_model(info)
    set_default(monkeypatch, target, "/missing/bootstrap.pth")
    server.clean()
    server.startup()
    active = active_info("user") if target == "user" else active_info()
    assert active["path"] == info.model
    assert active["type"] == kind
    rolled_back = checkpoint(tmp_path, monkeypatch, target, kind, "rollback")
    server.load_model(rolled_back)
    server.clean()
    server.startup()
    active = active_info("user") if target == "user" else active_info()
    assert active["path"] == rolled_back.model


def test_failed_load_preserves_persisted_release(tmp_path, monkeypatch):
    info = checkpoint(tmp_path, monkeypatch)
    server.load_model(info)
    previous = server.model_service.state_path("item").read_bytes()
    with pytest.raises(Exception):
        server.load_model(Model(model="missing.pth", feature=info.feature))
    assert server.model_service.state_path("item").read_bytes() == previous
    assert active_info()["path"] == info.model


def test_failed_state_write_keeps_old_model(tmp_path, monkeypatch):
    info = checkpoint(tmp_path, monkeypatch)
    server.load_model(info)
    previous = active_model()

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr("core.service.publication.persist", fail)
    with pytest.raises(Exception):
        server.load_model(info)
    assert active_model() is previous


@pytest.mark.parametrize("sync", [0, 2])
def test_recovery_rechecks_record_after_preparation(tmp_path, monkeypatch, sync):
    svc = server.model_service
    monkeypatch.setattr(svc, "sync_interval", sync)
    svc.load(checkpoint(tmp_path, monkeypatch))
    record = svc.state_path("item")
    old = record.read_bytes()
    newer = checkpoint(tmp_path, monkeypatch, name="newer")
    svc.load(newer)
    latest = record.read_bytes()
    svc.clean()
    record.write_bytes(old)
    prepare = server.feature_service.prepare_all_features

    def concurrent_publish(path):
        record.write_bytes(latest)
        return prepare(path)

    monkeypatch.setattr(server.feature_service, "prepare_all_features", concurrent_publish)
    with pytest.raises(ValueError, match="publication changed"):
        svc.restore("item")
    assert active_model() is None
    assert record.read_bytes() == latest
    svc.restore("item")
    assert active_info()["path"] == newer.model


def test_artifact_change_during_load_does_not_replace_runtime(tmp_path, monkeypatch):
    svc = server.model_service
    svc.load(checkpoint(tmp_path, monkeypatch))
    previous = svc.current("item")
    record = svc.state_path("item").read_bytes()
    replacement = checkpoint(tmp_path, monkeypatch, name="next")
    prepare = server.feature_service.prepare_all_features

    def change_encoder(path):
        prepared = prepare(path)
        Path(path).write_text("changed during preparation")
        return prepared

    monkeypatch.setattr(server.feature_service, "prepare_all_features", change_encoder)
    with pytest.raises(ValueError, match="artifacts changed"):
        svc.load(replacement)
    assert svc.current("item") is previous
    assert svc.state_path("item").read_bytes() == record


@pytest.mark.parametrize("sync", [0, 2])
def test_corrupt_state_blocks_bootstrap_until_explicit_publication(tmp_path, monkeypatch, sync):
    monkeypatch.setattr(server.model_service, "sync_interval", sync)
    info = checkpoint(tmp_path, monkeypatch)
    set_default(monkeypatch, "item", info.model, info.feature)
    path = server.model_service.state_path("item")
    path.parent.mkdir()
    path.write_text("broken json")
    server.startup()
    assert active_model() is None
    assert path.read_text() == "broken json"
    server.load_model(info)
    assert active_info()["path"] == info.model
    assert json.loads(path.read_text())["load"]["model"] == info.model


@pytest.mark.parametrize("sync", [0, 2])
def test_transient_restore_failure_never_replaces_release(tmp_path, monkeypatch, sync):
    svc = server.model_service
    monkeypatch.setattr(svc, "sync_interval", sync)
    release = checkpoint(tmp_path, monkeypatch)
    bootstrap = checkpoint(tmp_path, monkeypatch, name="bootstrap")
    set_default(monkeypatch, "item", bootstrap.model, bootstrap.feature)
    svc.load(release)
    record = svc.state_path("item")
    saved = record.read_bytes()
    svc.clean()
    prepare = server.feature_service.prepare_all_features
    calls = []

    def fail_once(path):
        calls.append(path)
        if len(calls) == 1:
            raise ConnectionError("temporary Redis outage")
        return prepare(path)

    monkeypatch.setattr(server.feature_service, "prepare_all_features", fail_once)
    server.startup()
    assert record.read_bytes() == saved
    assert active_model() is None
    assert calls == [release.feature]
    assert server.score(UserItems(user_id="u", item_ids=["c"]))["code"] == 0
    assert active_info()["path"] == release.model
    assert record.read_bytes() == saved


def test_legacy_record_without_digests_restores_without_rewrite(tmp_path, monkeypatch):
    info = checkpoint(tmp_path, monkeypatch)
    path = server.model_service.state_path("item")
    path.parent.mkdir()
    record = json.dumps({"schema_version": 1, "target_type": "item", "load": info.model_dump()})
    path.write_text(record)
    server.startup()
    assert active_info()["path"] == info.model
    assert path.read_text() == record


@pytest.mark.parametrize("sync", [0, 2])
def test_removed_release_does_not_reenable_bootstrap(tmp_path, monkeypatch, sync):
    svc = server.model_service
    monkeypatch.setattr(svc, "sync_interval", sync)
    info = checkpoint(tmp_path, monkeypatch)
    svc.load(info)
    svc.clean()
    record = svc.state_path("item")
    record.unlink()
    set_default(monkeypatch, "item", info.model, info.feature)
    with pytest.raises(FileNotFoundError, match="disappeared"):
        svc.restore("item")
    assert svc.current("item") is None
    assert not record.exists()


def test_clean_retires_both_snapshots_and_leaves_inflight_requests_usable(
    tmp_path, monkeypatch, client
):
    svc = server.model_service
    monkeypatch.setattr(svc, "sync_interval", 2)
    monkeypatch.setattr(server, "get_redis_client", lambda: SimpleNamespace(ping=lambda: True))
    targets = ("item", "user")
    for target in targets:
        svc.load(checkpoint(tmp_path, monkeypatch, target, name=target))
    records = {t: svc.state_path(t).read_bytes() for t in targets}
    held = svc.current("item")
    item_row = weakref.ref(held.snapshot["items"]["c"])
    user_row = weakref.ref(svc.current("user").snapshot["items"]["c"])
    assert client.get("/health").json()["data"]["ready"]
    assert client.post("/clean", json={}).json()["code"] == 0
    response = client.get("/health")
    assert response.status_code == 503
    health = response.json()["data"]
    assert health["model_revisions"] == {}
    assert health["pending_targets"] == []
    for target in targets:
        assert svc.state_path(target).read_bytes() == records[target]
        assert health["features"][target] == {
            "snapshot_age_seconds": None, "users": 0, "candidates": 0,
            "dim": 0, "feature_file": None,
        }
    assert item_row() is held.snapshot["items"]["c"]
    del held
    gc.collect()
    assert user_row() is None and item_row() is None
    svc.restore("user")
    assert svc.current("user") is not None
    assert svc.current("item") is None


def test_lazy_user_load_works_without_item_configuration(
    tmp_path, monkeypatch
):
    info = checkpoint(tmp_path, monkeypatch, "user")
    set_default(monkeypatch, "user", info.model, info.feature)
    result = server.score(
        UserItems(user_id="u", candidate_ids=["c"], target_type="user")
    )
    assert result["status"] == "success"
    assert 0 < result["data"]["c"] < 1
    assert active_model() is None
    assert active_info("user")["target_type"] == "user"


def test_startup_item_failure_does_not_skip_user(tmp_path, monkeypatch):
    info = checkpoint(tmp_path, monkeypatch, "user")
    set_default(monkeypatch, "item", "missing.pth")
    set_default(monkeypatch, "user", info.model, info.feature)
    server.startup()
    assert active_model() is None
    assert active_model("user") is not None


def test_lazy_restore_retries_published_model_after_transient_failure(
    tmp_path, monkeypatch
):
    info = checkpoint(tmp_path, monkeypatch)
    server.load_model(info)
    server.clean()
    original = server.feature_service.prepare_all_features

    def fail(_):
        raise ConnectionError("redis unavailable")

    monkeypatch.setattr(server.feature_service, "prepare_all_features", fail)
    server.startup()
    assert active_model() is None
    monkeypatch.setattr(
        server.feature_service, "prepare_all_features", original
    )
    assert (
        server.score(UserItems(user_id="u", item_ids=["c"]))["status"]
        == "success"
    )
    assert active_info()["path"] == info.model


def test_compact_request_rechecks_runtime_on_activation(client):
    from test_inference import serving_model

    body = {"user_id": "u", "candidate_ids": ["a", "missing", "b"]}
    install_model(serving_model("lr", dynamic=False), projected=True)
    full = client.post("/model/score", json={**body, "candidate_contexts": {"a": {"device": "phone"}}})
    assert full.json()["code"] == 0
    assert client.post("/model/score/static", json=body).json() == full.json()
    install_model(serving_model("lr", dynamic=True), projected=True)
    assert client.post("/model/score/static", json=body).status_code == 409
    assert client.post("/model/score", json={**body, "candidate_contexts": {"a": {"device": "phone"}}}).json()["code"] == 0


def test_batch_score_wire_format(client, monkeypatch):
    scores = {f"item_{i}": i / 1000 for i in range(1000)}
    monkeypatch.setattr(server.inference_service, "score", lambda request: scores)
    result = client.post("/model/score", json={"user_id": "u", "candidate_ids": list(scores)})
    assert result.status_code == 200
    assert result.json() == {"code": 0, "status": "success", "message": "", "data": scores}


@pytest.mark.parametrize("route", ["/model/score", "/model/score/static"])
def test_user_ids_select_user_runtime_even_when_item_id_matches(client, route):
    for target, weight in (("item", -1.0), ("user", 1.0)):
        model = LRModel(2)
        with torch.no_grad():
            model.linear.weight.fill_(weight)
            model.linear.bias.zero_()
        install_model(model, target=target, snapshot={
            "users": {"source": np.array([1.])}, "items": {"same": np.array([2.])},
        })
    body = {"user_id": "source", "user_ids": ["same", "missing"]}
    user = client.post(route, json=body).json()
    assert user["data"] == {"same": pytest.approx(torch.sigmoid(torch.tensor(3.)).item()),
                            "missing": 0.0}
    assert client.post(route, json={**body, "target_type": "user"}).json() == user
    generic = {"user_id": "source", "target_type": "user", "candidate_ids": body["user_ids"]}
    assert client.post(route, json=generic).json() == user
    assert client.post(route, json={**generic, "user_ids": ["ignored"]}).json() == user
    assert client.post(route, json={**body, "target_type": "item"}).status_code == 422
    assert client.post(route, json={**body, "item_ids": ["same"]}).status_code == 422
    item = client.post(route, json={"user_id": "source", "item_ids": ["same"]}).json()
    assert item["data"]["same"] < .5


def test_user_ids_deliver_candidate_contexts_to_user_ranker(client):
    from test_inference import serving_model

    install_model(serving_model("fm", dynamic=True), target="user", projected=True)
    body = {"user_id": "u", "user_ids": ["missing", "b", "a"], "session_id": "s",
            "candidate_contexts": {"a": {"device": "phone"}, "b": {"clicks": 3}}}
    expected = client.post("/model/score", json={
        **body, "user_ids": [], "target_type": "user", "candidate_ids": body["user_ids"],
    }).json()
    assert expected["code"] == 0 and set(expected["data"]) == set(body["user_ids"])
    assert client.post("/model/score", json=body).json() == expected
    assert client.post("/model/score/static", json=body).status_code == 409


def test_health_readiness_and_both_targets(tmp_path, monkeypatch, client):
    monkeypatch.setattr(
        server, "get_redis_client", lambda: SimpleNamespace(ping=lambda: True)
    )
    assert client.get("/health").status_code == 503
    server.load_model(checkpoint(tmp_path, monkeypatch))
    assert client.get("/health").status_code == 200
    set_default(monkeypatch, "user", "user.pth")
    assert client.get("/health").status_code == 503
    server.load_model(checkpoint(tmp_path, monkeypatch, "user", name="user"))
    assert client.get("/health").status_code == 200
    server.model_service.current("user").snapshot["items"] = {}
    assert client.get("/health").status_code == 503
    monkeypatch.setattr(
        server, "get_redis_client", lambda: SimpleNamespace(ping=lambda: False)
    )
    assert client.get("/health").json()["data"]["ready"] is False


def test_http_200_business_failures_are_counted(monkeypatch, client):
    counter = server.business_errors.labels("POST", "/model/score", "1002")
    before = counter._value.get()
    result = client.post(
        "/model/score", json={"user_id": "u", "item_ids": ["c"]}
    )
    assert result.status_code == 200
    assert result.json()["code"] == 1002
    assert counter._value.get() == before + 1
    # Unexpected failures also retain the envelope and have a distinct business
    # code.
    monkeypatch.setattr(server.model_service, "feature_stats", lambda: 1 / 0)
    counter = server.business_errors.labels("GET", "/health", "1000")
    before = counter._value.get()
    result = client.get("/health")
    assert result.json()["code"] == 1000
    assert counter._value.get() == before + 1
    assert client.get("/health").status_code == 503


def test_metrics_report_each_target(client):
    install_model(LRModel(4), target="user")
    body = client.get("/metrics").text
    assert "openrec_rank_gc_frozen_objects " in body
    assert 'openrec_rank_models_loaded{target_type="user"} 1.0' in body
    assert 'openrec_rank_models_loaded{target_type="item"} 0.0' in body


def test_online_service_does_not_expose_training(client):
    assert client.post("/model/train", json={}).status_code == 404
    assert client.get("/features").status_code == 404
    assert client.post("/features/validate", json={}).status_code == 404


@pytest.mark.parametrize("target", ["item", "user"])
@pytest.mark.parametrize("kind", ["lr", "fm", "lightgbm"])
def test_http_load_score_refresh_clean_contract(tmp_path, monkeypatch, client, target, kind):
    info = checkpoint(tmp_path, monkeypatch, target, kind)
    if kind == "lightgbm":
        from algorithm.rank.lightgbm import LightGBMBinaryModel
        tree = LightGBMBinaryModel(n_estimators=2, min_child_samples=1).fit(
            np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.float32), np.array([0, 1])
        )
        info.model = str(tmp_path / "tree.txt")
        tree.save(info.model)
    loaded = client.post("/model/load", json=info.model_dump())
    assert loaded.status_code == 200
    envelope = loaded.json()
    assert set(envelope) == {"code", "status", "data", "message"}
    assert envelope["code"] == 0 and envelope["status"] == "success"
    expected_keys = {"feature_selection", "type", "path", "feature", "dim", "device",
                     "feature_set", "catalog_version", "catalog_sha256", "target_type"}
    if kind == "fm":
        expected_keys.add("factor_dim")
    assert set(envelope["data"]) == expected_keys
    assert envelope["data"]["target_type"] == target
    assert client.get("/model/current/" + target).json()["data"] == envelope["data"]
    assert client.get("/model/current/unknown").status_code == 422
    body = {"user_id": "u", "item_ids": ["c", "missing"], "target_type": target}
    legacy = client.post("/model/score", json=body)
    assert legacy.status_code == 200
    assert legacy.json()["code"] == 0
    assert legacy.json()["data"]["missing"] == 0.0
    assert isinstance(legacy.json()["data"]["c"], float)
    assert 0 <= legacy.json()["data"]["c"] <= 1
    alias = client.post("/model/score", json={**body, "item_ids": ["ignored"],
                                             "candidate_ids": ["c", "missing"]})
    assert alias.json() == legacy.json()
    if target == "user":
        typed = client.post("/model/score", json={"user_id": "u", "user_ids": ["c", "missing"]})
        assert typed.json() == legacy.json()
    refreshed = client.post("/model/refresh-features", json={})
    assert refreshed.status_code == 200 and refreshed.json()["code"] == 0
    assert client.post("/model/score", json=body).json() == legacy.json()
    assert client.post("/model/score", json={"target_type": "invalid"}).status_code == 422
    unloaded = client.post("/clean", json={})
    assert unloaded.status_code == 200
    assert unloaded.json() == {"code": 0, "status": "success", "data": None,
                               "message": "model unloaded"}


def test_replica_synchronization_rejects_corruption(tmp_path, monkeypatch):
    from core.service.model_service import ModelService

    monkeypatch.setenv("MODEL_SYNC_SECONDS", "1")
    writer = ModelService(server.feature_service)
    replica = ModelService(server.feature_service)
    first = checkpoint(tmp_path, monkeypatch)
    Path(first.feature).write_text("{}")
    writer.load(first)
    replica.synchronize("item")
    assert writer.applied == replica.applied
    previous = replica.current("item")
    second = checkpoint(tmp_path, monkeypatch, name="second")
    writer.load(second)
    original = Path(second.model).read_bytes()
    Path(second.model).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="digest"):
        replica.synchronize("item")
    assert replica.current("item") is previous
    assert "item" in replica.stale
    Path(second.model).write_bytes(original)
    replica.synchronize("item")
    assert replica.current("item").info["path"] == second.model
    assert not replica.stale
    writer.load(first)
    replica.synchronize("item")
    assert replica.current("item").info["path"] == first.model
