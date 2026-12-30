"""Measure real feature lookups before zero filling, independently of prediction values."""

from functools import cache

from prometheus_client import Counter, Histogram


LABELS = ("target_type", "model_type")
candidate_hits = Counter("openrec_rank_candidate_feature_hits", "Candidate positions found", LABELS)
source_hits = Counter("openrec_rank_source_user_feature_hits", "Source users found", LABELS)
all_missing = Counter("openrec_rank_all_candidates_missing", "Nonempty requests with no hits", LABELS)
batch_size = Histogram(
    "openrec_rank_batch_size", "Requested candidates per nonempty batch", LABELS,
    buckets=(1, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000),
)
prediction = Histogram(
    "openrec_rank_prediction_seconds", "Time inside the batch executor", LABELS,
    buckets=(.00005, .0001, .00025, .0005, .001, .0025, .005, .01, .025, .05, .1, .25, .5, 1),
)


class BatchMetrics:
    def __init__(self, target, family):
        self.candidates = candidate_hits.labels(target, family)
        self.sources = source_hits.labels(target, family)
        self.missing = all_missing.labels(target, family)
        self.size = batch_size.labels(target, family)
        self.prediction = prediction.labels(target, family)

    def observe(self, batch):
        # The histogram sum and count are the denominators for the two hit rates.
        self.size.observe(len(batch.request.candidate_ids))
        if batch.user_features is not None:
            self.sources.inc()
        if batch.candidate_ids:
            self.candidates.inc(len(batch.candidate_ids))
        else:
            self.missing.inc()


# Only the model registry and the two serving targets supply label values.
metrics_for = cache(BatchMetrics)
