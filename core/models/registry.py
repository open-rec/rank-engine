"""Explicit supported-model registry; no model branching in the services."""

from core.models.fm.model import FMDefinition
from core.models.lightgbm.model import LightGBMDefinition
from core.models.lr.model import LRDefinition


MODEL_REGISTRY = {
    model.family: model for model in (LRDefinition(), FMDefinition(), LightGBMDefinition())
}
