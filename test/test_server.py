import numpy as np
import pytest
import torch

from algorithm.rank.fm import FMModel
from algorithm.rank.lr import LRModel
from algorithm.rank.lightgbm import LightGBMBinaryModel, LightGBMRankModel
from core.server.error_code import ErrorCode, ReException
from core.server.proto import Model, UserItems
from helpers import active_model, active_info, install_model, set_info
from core.server import main as server


@pytest.mark.parametrize("payload, expected", [({}, ""), ({"session_id": None}, ""),
                                              ({"session_id": "s1"}, "s1")])
def test_optional_session_wire_compatibility(payload, expected):
    request = UserItems.model_validate({"user_id": "u1", "item_ids": ["i1"], **payload})
    assert request.session_id == expected


def test_user_ids_do_not_require_an_item_runtime():
    install_scoring_model(LRModel(4), np.ones(2), {"u2": np.ones(2)}, target="user")
    assert server.score(UserItems(user_id="u1", user_ids=[]))["data"] == {}
    request = UserItems(user_id="u1", user_ids=["u2"], candidate_ids=[])
    assert request.target_type == "user"
    assert request.candidate_ids == ["u2"]
    assert set(server.score(request)["data"]) == {"u2"}
    assert UserItems(user_id="u1", candidate_ids=["i1"], user_ids=[]).target_type == "item"
    assert UserItems(item_ids=[], user_ids=[]).target_type == "item"


def snapshot(dim):
    return {
        "users": {"u1": np.array([1.0, 2.0], dtype=np.float32)},
        "items": {"i1": np.array([3.0, 4.0], dtype=np.float32)},
        "dim": dim,
        "feature_file": "features.json",
        "feature_set": "ranking-test-v1",
        "catalog_version": 1,
        "model_type": None,
    }


def stub_feature_snapshot(monkeypatch, value):
    monkeypatch.setattr(
        server.feature_service,
        "prepare_all_features",
        lambda feature_file: value,
    )


@pytest.mark.parametrize(
    "model_type, checkpoint",
    [
        ("lr", LRModel(dim=4)),
        ("fm", FMModel(dim=4, factor_dim=6)),
    ],
)
def test_load_model_activates_lr_and_fm_atomically(
    tmp_path, monkeypatch, model_type, checkpoint
):
    model_file = tmp_path / (model_type + ".pth")
    (tmp_path / "features.json").write_text("{}")
    torch.save(checkpoint.state_dict(), model_file)
    prepared = snapshot(4)
    stub_feature_snapshot(monkeypatch, prepared)

    result = server.model_service.load(
        Model(type=model_type, model=str(model_file), feature=str(tmp_path / "features.json"))
    )

    assert result["type"] == model_type
    assert result["dim"] == 4
    assert result["device"] == "cpu"
    assert result["feature_set"] == "ranking-test-v1"
    assert result["catalog_version"] == 1
    assert server.model_service.current("item").snapshot is prepared
    assert active_model() is not checkpoint
    assert not active_model().training
    if model_type == "fm":
        assert result["factor_dim"] == 6
        assert active_model().factor_dim == 6


def test_failed_fm_load_keeps_previous_model_and_feature_snapshot(
    tmp_path, monkeypatch
):
    previous = LRModel(dim=4)
    original = snapshot(4)
    install_model(previous, target="item", snapshot=original)
    set_info({"type": "lr", "dim": 4}, target="item")
    invalid = FMModel(dim=5, factor_dim=3)
    model_file = tmp_path / "fm.pth"
    (tmp_path / "features.json").write_text("{}")
    torch.save(invalid.state_dict(), model_file)
    stub_feature_snapshot(monkeypatch, snapshot(4))

    with pytest.raises(ValueError, match="factors do not match"):
        server.model_service.load(
            Model(type="fm", model=str(model_file), feature=str(tmp_path / "features.json"))
        )

    assert active_model() is previous
    assert active_info() == {"type": "lr", "dim": 4, "target_type": "item"}
    assert server.model_service.current("item").snapshot is original


def test_load_rejects_feature_space_for_another_model(tmp_path, monkeypatch):
    checkpoint = LRModel(dim=4)
    model_file = tmp_path / "lr.pth"
    (tmp_path / "features.json").write_text("{}")
    torch.save(checkpoint.state_dict(), model_file)
    prepared = snapshot(4)
    prepared["model_type"] = "fm"
    stub_feature_snapshot(monkeypatch, prepared)

    with pytest.raises(ValueError, match="belongs to fm"):
        server.model_service.load(
            Model(type="lr", model=str(model_file), feature=str(tmp_path / "features.json"))
        )

    assert active_model() is None


def test_load_model_rejects_explicit_wrong_fm_factor_dim(
    tmp_path, monkeypatch
):
    checkpoint = FMModel(dim=4, factor_dim=6)
    model_file = tmp_path / "fm.pth"
    (tmp_path / "features.json").write_text("{}")
    torch.save(checkpoint.state_dict(), model_file)
    stub_feature_snapshot(monkeypatch, snapshot(4))

    with pytest.raises(RuntimeError, match="size mismatch"):
        server.model_service.load(
            Model(
                type="fm",
                model=str(model_file),
                feature=str(tmp_path / "features.json"),
                factor_dim=2,
            )
        )

    assert active_model() is None


def test_load_endpoint_rejects_unknown_model_type():
    with pytest.raises(ReException) as error:
        server.load_model(Model(type="deepfm", model="unused.pth"))
    assert error.value.error_code is ErrorCode.INVALID_MODEL


@pytest.mark.parametrize("model_class", [LightGBMBinaryModel, LightGBMRankModel])
def test_load_and_score_lightgbm(tmp_path, monkeypatch, model_class):
    pytest.importorskip("lightgbm")
    path = tmp_path / "lightgbm.txt"
    checkpoint = model_class(
        n_estimators=5, min_child_samples=1
    ).fit(
        np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.float32),
        np.array([0, 1]), np.array([1, 1]),
    )
    (tmp_path / "features.json").write_text("{}")
    checkpoint.save(path)
    prepared = snapshot(4)
    prepared["model_type"] = "lightgbm"
    stub_feature_snapshot(monkeypatch, prepared)

    loaded = server.model_service.load(
        Model(type="lightgbm", model=str(path), feature=str(tmp_path / "features.json"))
    )
    result = server.score(UserItems(user_id="u1", item_ids=["i1"]))

    assert loaded["type"] == "lightgbm"
    assert loaded["device"] == "cpu"
    if model_class is LightGBMRankModel:
        assert loaded["objective"] == "lambdarank"
    expected = checkpoint.predict_proba(np.array([[1, 2, 3, 4]], dtype=np.float32))
    assert result["data"]["i1"] == pytest.approx(expected[0])


def test_load_endpoint_maps_missing_checkpoint_to_model_not_found(tmp_path, monkeypatch):
    stub_feature_snapshot(monkeypatch, snapshot(4))
    with pytest.raises(ReException) as error:
        server.load_model(
            Model(type="lr", model="missing.pth", feature=str(tmp_path / "features.json"))
        )
    assert error.value.error_code is ErrorCode.MODEL_NOT_FOUND


def install_scoring_model(model, user, items, target="item"):
    snapshot = {"users": {"u1": user} if user is not None else {}, "items": items}
    install_model(model, target=target, snapshot=snapshot)


def test_score_batches_known_items_and_degrades_missing_item():
    scoring_model = LRModel(dim=4)
    with torch.no_grad():
        scoring_model.linear.weight.fill_(0.1)
        scoring_model.linear.bias.zero_()
    scoring_model.eval()
    install_scoring_model(
        scoring_model,
        np.array([1.0, 2.0], dtype=np.float32),
        {"i1": np.array([3.0, 4.0], dtype=np.float32)},
    )

    result = server.score(UserItems(user_id="u1", item_ids=["i1", "missing"]))

    assert result["status"] == "success"
    assert result["data"]["i1"] == pytest.approx(
        torch.sigmoid(torch.tensor(1.0)).item()
    )
    assert result["data"]["missing"] == 0.0


def test_score_unknown_user_uses_zero_user_vector():
    scoring_model = LRModel(dim=4)
    with torch.no_grad():
        scoring_model.linear.weight.copy_(
            torch.tensor([[10.0, 10.0, 1.0, 1.0]])
        )
        scoring_model.linear.bias.zero_()
    install_scoring_model(
        scoring_model, None, {"i1": np.array([1.0, 2.0], dtype=np.float32)}
    )

    result = server.score(UserItems(user_id="unknown", item_ids=["i1"]))

    assert result["data"]["i1"] == pytest.approx(
        torch.sigmoid(torch.tensor(3.0)).item()
    )


def test_score_dimension_mismatch_is_reported_as_inference_failure():
    install_scoring_model(
        LRModel(dim=4),
        np.array([1.0], dtype=np.float32),
        {"i1": np.array([2.0], dtype=np.float32)},
    )

    with pytest.raises(ReException) as error:
        server.score(UserItems(user_id="u1", item_ids=["i1"]))

    assert error.value.error_code is ErrorCode.INFERENCE_FAILED


def test_score_without_loaded_model_is_rejected():
    with pytest.raises(ReException) as error:
        server.score(UserItems(user_id="u1", item_ids=["i1"]))
    assert error.value.error_code is ErrorCode.MODEL_NOT_LOAD_YET


def test_empty_item_list_does_not_touch_feature_store(monkeypatch):
    install_model(LRModel(dim=4), target="item")
    monkeypatch.setattr(
        server.model_service,
        "schedule_feature_refresh",
        lambda *args, **kwargs: pytest.fail(
            "feature store should not be touched"
        ),
    )
    assert server.score(UserItems(user_id="u1", item_ids=[]))["data"] == {}


def test_user_target_scores_candidate_user_features(monkeypatch):
    scoring_model = LRModel(dim=4)
    scoring_model.eval()
    install_scoring_model(
        scoring_model, np.array([1.0, 2.0], dtype=np.float32),
        {"u2": np.array([3.0, 4.0], dtype=np.float32)}, target="user",
    )
    namespaces = []
    monkeypatch.setattr(
        server.model_service,
        "schedule_feature_refresh",
        lambda namespace: namespaces.append(namespace),
    )
    result = server.score(
        UserItems(user_id="u1", candidate_ids=["u2"], target_type="user")
    )
    with torch.no_grad():
        expected = scoring_model(torch.tensor([[1., 2., 3., 4.]])).item()
    assert result["data"] == {"u2": pytest.approx(expected)}
    assert namespaces == ["user"]
