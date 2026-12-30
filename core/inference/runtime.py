"""A published model, feature snapshot and executor form one serving version."""

from dataclasses import dataclass
from typing import Any

from core.models.base import LoadedModel, ModelDefinition


class BatchExecutor:
    def __init__(self, predictor, projected=None):
        self.predictor = predictor
        self.projected = projected

    def updated(self, snapshot, touched):
        if self.projected is None or not touched:
            return self
        return BatchExecutor(self.predictor, self.projected.updated(snapshot, touched))

    def score(self, batch):
        if self.projected is not None:
            return self.projected.score(
                batch.request.user_id, batch.candidate_ids,
                batch.request.session_id, batch.dynamic_parts,
                batch.candidate_features if batch.projection is self.projected else None,
            )
        return self.predictor.predict(batch.matrix())


@dataclass(frozen=True)
class ModelRuntime:
    loaded: LoadedModel
    definition: ModelDefinition
    snapshot: Any
    executor: Any
    info: dict

    @property
    def model(self):
        return self.loaded.model

    @property
    def dim(self):
        return self.info["dim"]


def runtime_stats(runtime, now):
    """Report the same feature rows and timestamps used by live scoring."""
    snapshot = runtime.snapshot if runtime is not None and runtime.snapshot is not None else {}
    loaded_at = snapshot.get("loaded_at")
    stats = {
        "snapshot_age_seconds": max(0.0, now - loaded_at) if loaded_at else None,
        "users": len(snapshot.get("users", {})),
        "candidates": len(snapshot.get("items", {})),
        "dim": snapshot.get("dim", 0),
        "feature_file": snapshot.get("feature_file"),
    }
    if "change_cursor" in snapshot:
        stats["delta_age_seconds"] = (
            max(0.0, now - snapshot["delta_at"]) if "delta_at" in snapshot else None
        )
    return stats
