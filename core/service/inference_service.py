"""Coordinate scoring against one fixed runtime for the entire request."""

import logging

from core.server.error_code import ErrorCode, ReException
from core.inference.batch import prepare_batch, uses_candidate_context
from core.inference.metrics import metrics_for


class CandidateContextRequired(Exception):
    """The selected runtime requires the complete per-candidate request."""


class InferenceService:
    def __init__(self, model_service):
        self.model_service = model_service

    def score(self, request, *, static_only=False):
        runtime = self.model_service.current(request.target_type)
        if runtime is None:
            try:
                self.model_service.restore(request.target_type)
                runtime = self.model_service.current(request.target_type)
            except Exception:
                logging.exception("lazy model load failed")
        if runtime is None:
            raise ReException(ErrorCode.MODEL_NOT_LOAD_YET)
        target = runtime.info.get("target_type", "item")
        if request.target_type != target:
            raise ReException(ErrorCode.INVALID_MODEL)
        # Check the same runtime we score against. A concurrent activation cannot
        # switch a compact request to a model requiring per-candidate features.
        if static_only and uses_candidate_context(runtime.snapshot.get("space")):
            raise CandidateContextRequired
        if not request.candidate_ids:
            return {}
        try:
            batch = prepare_batch(request, runtime)
            metrics = metrics_for(target, runtime.info["type"])
            metrics.observe(batch)
            try:
                if batch.missing_scores and target == "item":
                    self.model_service.schedule_feature_refresh(target, missing=True)
                else:
                    self.model_service.schedule_feature_refresh(target)
            except Exception:
                logging.exception("feature refresh failed; retaining last usable snapshot")
            scores = batch.missing_scores
            if batch.candidate_ids:
                with metrics.prediction.time():
                    predictions = runtime.executor.score(batch)
                if len(predictions) != len(batch.candidate_ids):
                    raise ValueError("prediction count does not match candidate count")
                scores.update(zip(batch.candidate_ids, predictions))
            return scores
        except Exception:
            logging.exception("inference failed")
            raise ReException(ErrorCode.INFERENCE_FAILED)
