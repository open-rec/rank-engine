"""Resolve local item and user defaults once, independently of live publications."""

from collections.abc import Mapping
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.models.registry import MODEL_REGISTRY


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "conf" / "models.yaml"


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    type: str
    model: str | None = Field(default=None, min_length=1)
    feature: str | None = Field(default=None, min_length=1)

    @field_validator("type")
    @classmethod
    def known_family(cls, value):
        if value not in MODEL_REGISTRY:
            raise ValueError(f"unsupported model type {value}")
        return value


class Defaults(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    item: Target
    user: Target


def _resolve(target: str, configured: Target, root: Path | None, env: Mapping[str, str]) -> Target:
    replay = env.get("OPENREC_REPLAY_RANK_MODEL")
    prefix = "USER_" if target == "user" else ""
    family = (replay or env.get(f"{target.upper()}_MODEL_TYPE")
              or env.get("MODEL_TYPE") or configured.type).strip().lower()
    # A replay explicitly selects both checkpoints from the evaluation bundle.
    model = None if replay else env.get(prefix + "MODEL_PATH")
    feature = None if replay else env.get(prefix + "MODEL_FEATURE_PATH")
    if model or root is None:
        # Existing direct launches can provide just one checkpoint. A missing
        # feature path is inferred beside that checkpoint by the model loader.
        return Target(type=family, model=model or None, feature=feature or None)

    if not replay and family == configured.type:
        if configured.feature and not feature:
            feature = str(root / configured.feature)
        if configured.model:
            return Target(type=family, model=str(root / configured.model), feature=feature or None)

    definition = MODEL_REGISTRY.get(family)
    if definition is None:
        raise ValueError(f"unsupported model type {family}")
    directory = root / "rank" / target / family
    return Target(type=family, model=str(directory / f"{family}.{definition.extension}"),
                  feature=feature or str(directory / f"{family}.features.json"))


def load_defaults(env: Mapping[str, str]) -> Defaults:
    if env.get("OPENREC_REPLAY_RANK_MODEL") and not env.get("OPENREC_REPLAY_EPOCH_SECONDS"):
        raise ValueError("OPENREC_REPLAY_RANK_MODEL requires OPENREC_REPLAY_EPOCH_SECONDS")
    custom = env.get("RANK_MODEL_CONFIG")
    path = Path(custom).resolve() if custom else DEFAULT_CONFIG
    try:
        config = Defaults.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid rank model configuration {path}: {exc}") from exc
    root = Path(env["RANK_BOOTSTRAP_ROOT"]) if env.get("RANK_BOOTSTRAP_ROOT") else None
    if custom and root is None:
        root = path.parent
    return Defaults(item=_resolve("item", config.item, root, env),
                    user=_resolve("user", config.user, root, env))
