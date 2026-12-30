"""Model defaults, per-target overrides and isolated replay settings."""

from pathlib import Path

import pytest

from core.server.config import Config
from core.models.bootstrap import load_defaults
from core.service.publication import bootstrap


def config_file(tmp_path, text):
    path = tmp_path / "models.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_plain_python_and_existing_single_target_launch():
    bare = load_defaults({})
    assert bare.item.model is None and bare.user.model is None
    legacy = load_defaults({"MODEL_TYPE": "fm", "MODEL_PATH": "/work/fm.pth",
                            "MODEL_FEATURE_PATH": "/work/fm.features.json"})
    assert legacy.item.type == "fm"
    assert legacy.item.model == "/work/fm.pth"
    assert legacy.item.feature == "/work/fm.features.json"
    assert legacy.user.model is None


def test_registered_family_controls_configuration_and_bundle_suffix(monkeypatch):
    from types import SimpleNamespace
    from core.models.registry import MODEL_REGISTRY

    monkeypatch.setitem(MODEL_REGISTRY, "custom", SimpleNamespace(extension="bin"))
    defaults = load_defaults({"RANK_BOOTSTRAP_ROOT": "/bundle", "ITEM_MODEL_TYPE": "custom"})
    assert defaults.item.model == "/bundle/rank/item/custom/custom.bin"
    assert defaults.user.type == "lr"


def test_shipped_bundle_defaults_and_mixed_targets(tmp_path, monkeypatch):
    env = {"RANK_BOOTSTRAP_ROOT": "/bootstrap-models"}
    defaults = load_defaults(env)
    assert defaults.item.model == "/bootstrap-models/rank/item/lr/lr.pth"
    assert defaults.user.model == "/bootstrap-models/rank/user/lr/lr.pth"
    env["RANK_MODEL_CONFIG"] = config_file(tmp_path, "item: {type: lightgbm}\nuser: {type: fm}")
    monkeypatch.setattr(Config.MODEL, "DEFAULTS", load_defaults(env))
    item, user = bootstrap("item"), bootstrap("user")
    assert item.type == "lightgbm" and user.type == "fm"
    assert item.model == "/bootstrap-models/rank/item/lightgbm/lightgbm.txt"
    assert item.feature == "/bootstrap-models/rank/item/lightgbm/lightgbm.features.json"
    assert user.model == "/bootstrap-models/rank/user/fm/fm.pth"
    assert user.feature == "/bootstrap-models/rank/user/fm/fm.features.json"


def test_custom_artifacts_and_environment_precedence(tmp_path):
    config = config_file(tmp_path, """
item:
  type: fm
  model: features and models/a.pth
  feature: encoders/a.json
user:
  type: lr
  model: /opt/b.pth
""")
    env = {"RANK_MODEL_CONFIG": config}
    defaults = load_defaults(env)
    assert Path(defaults.item.model) == tmp_path / "features and models/a.pth"
    assert Path(defaults.item.feature) == tmp_path / "encoders/a.json"
    assert defaults.user.model == "/opt/b.pth" and defaults.user.feature is None
    replaced = load_defaults({**env, "MODEL_PATH": "/new/release.pth"})
    assert replaced.item.feature is None  # Infer beside the new checkpoint, never reuse a.json.
    assert replaced.user == defaults.user
    override = load_defaults({**env, "MODEL_TYPE": "lr", "USER_MODEL_TYPE": "fm",
                              "RANK_BOOTSTRAP_ROOT": "/bundle"})
    assert override.item.model == "/bundle/rank/item/lr/lr.pth"
    assert override.item.feature == "/bundle/rank/item/lr/lr.features.json"
    assert override.user.model == "/bundle/rank/user/fm/fm.pth"
    separate = load_defaults({**env, "MODEL_TYPE": "lr", "ITEM_MODEL_TYPE": "fm",
                              "USER_MODEL_PATH": "/new/b.pth", "USER_MODEL_FEATURE_PATH": "/new/b.json"})
    assert separate.item == defaults.item
    assert separate.user.model == "/new/b.pth" and separate.user.feature == "/new/b.json"


@pytest.mark.parametrize("family,suffix", [("lr", "pth"), ("fm", "pth"), ("lightgbm", "txt")])
def test_replay_uses_the_selected_bundle_for_both_targets(family, suffix):
    env = {"RANK_BOOTSTRAP_ROOT": "/replay", "OPENREC_REPLAY_RANK_MODEL": family,
           "MODEL_PATH": "/live/item.pth", "USER_MODEL_TYPE": "fm", "USER_MODEL_FEATURE_PATH": "/live/user.json"}
    with pytest.raises(ValueError, match="OPENREC_REPLAY_EPOCH_SECONDS"):
        load_defaults(env)
    defaults = load_defaults({**env, "OPENREC_REPLAY_EPOCH_SECONDS": "1651680000"})
    for name, target in (("item", defaults.item), ("user", defaults.user)):
        assert target.type == family
        assert target.model == f"/replay/rank/{name}/{family}/{family}.{suffix}"
        assert target.feature == f"/replay/rank/{name}/{family}/{family}.features.json"


@pytest.mark.parametrize("text", [
    "item: {type: lr}",
    "item: {type: lr, features: wrong.json}\nuser: {type: fm}",
    "item: {type: unknown}\nuser: {type: lr}",
    "item: {type: lr}\nuser: {type: fm, model: '  '}",
    "item: [",
])
def test_invalid_defaults_report_the_configuration_path(tmp_path, text):
    config = config_file(tmp_path, text)
    with pytest.raises(ValueError, match="models.yaml"):
        load_defaults({"RANK_MODEL_CONFIG": config})
