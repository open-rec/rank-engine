from algorithm.rank.lr import LRModel

from core.backends.torch_backend import TorchBackend, load_state, restore_model
from core.models.base import LoadedModel
from core.models.common.projection import prepare_torch
from core.models.lr.forward import forward


class LRDefinition:
    family = "lr"
    extension = "pth"

    def load(self, info, dim, device):
        model = restore_model(LRModel(dim), load_state(info.model, device), device)
        return LoadedModel(model, TorchBackend(model, forward), {})

    def prepare(self, loaded, snapshot):
        return prepare_torch(loaded, snapshot, LRModel)
