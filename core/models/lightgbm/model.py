from algorithm.rank.lightgbm import load_lightgbm_scorer

from core.models.lightgbm.predictor import LightGBMPredictor, LightGBMGPUModel
from core.inference.runtime import BatchExecutor
from core.models.base import LoadedModel


class LightGBMDefinition:
    family = "lightgbm"
    extension = "txt"

    def load(self, info, dim, device):
        model = load_lightgbm_scorer(info.model)
        objective = model.objective
        if model.booster.num_feature() != dim:
            raise ValueError("LightGBM model features do not match the feature dimension")
        model.dim = dim
        if device.type == "cuda":
            model = LightGBMGPUModel(model, info.model, device)
        metadata = {} if objective == "binary" else {"objective": objective}
        return LoadedModel(model, LightGBMPredictor(model), metadata)

    def prepare(self, loaded, snapshot):
        return BatchExecutor(loaded.predictor)
