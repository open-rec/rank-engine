"""Build replacement snapshots and schedule background refresh outside request threads."""

import logging
import threading
import time
from dataclasses import replace

from prometheus_client import Counter, Histogram

from core.server.config import Config
from core.service import feature_delta
from core.util.redis_util import get_redis_client


refresh_results = Counter(
    "openrec_rank_background_refresh", "Background feature refresh attempts",
    ["target_type", "result"],
)
refresh_duration = Histogram(
    "openrec_rank_background_refresh_seconds", "Time spent refreshing a feature snapshot",
    ["target_type"],
)


delta_outcomes = Counter(
    "openrec_rank_delta_batches", "Redis change stream polls", ["target_type", "result"]
)
delta_duration = Histogram(
    "openrec_rank_delta_seconds", "Incremental feature publication time", ["target_type"]
)
delta_keys = Counter(
    "openrec_rank_delta_entities", "Distinct changed IDs published per batch", ["target_type"]
)


def refresh_interval(target, missing):
    interval = Config.MODEL.FEATURE_REFRESH_SECONDS
    early = Config.MODEL.FEATURE_MISS_REFRESH_SECONDS
    if missing and target == "item" and early > 0 and not Config.SERVER.REPLAY_EPOCH_SECONDS:
        return min(interval, early)
    return interval


def poll_deltas(models, target, stop):
    """Poll one target independently of other refreshes and request threads."""
    while not stop.wait(Config.MODEL.FEATURE_DELTA_SECONDS):
        try:
            with delta_duration.labels(target).time():
                result = models.refresh_delta(target)
        except Exception:
            logging.exception("incremental feature refresh failed for %s", target)
            result = "error"
        delta_outcomes.labels(target, result).inc()


class FeatureRefresh:
    def __init__(self, feature_service):
        self.feature_service = feature_service
        self.lock = threading.Lock()
        self.workers = {}
        self.attempts = {}

    def prepare_snapshot(self, feature_file, previous=None):
        cursor = feature_delta.position() if feature_file and feature_delta.enabled() else None
        if previous is None:
            prepared = self.feature_service.prepare_all_features(feature_file)
        else:
            prepared = self.feature_service.build_snapshot(feature_file, previous.get("space"))
        if cursor is not None:
            prepared["change_cursor"] = cursor
        return prepared

    def full(self, target, active, force, missing):
        snapshot = active.snapshot
        if not snapshot or not snapshot.get("feature_file"):
            return None
        seconds = refresh_interval(target, missing)
        if not force and (seconds <= 0 or time.monotonic() - snapshot.get("loaded_at", 0) < seconds):
            return None
        prepared = self.prepare_snapshot(snapshot["feature_file"], previous=snapshot)
        if (prepared.get("space") is not snapshot.get("space")
                or prepared.get("target_type", "item") != target):
            raise ValueError("refresh cannot change the active feature space")
        if prepared["dim"] != active.dim:
            raise ValueError("refreshed features do not match model dimension")
        executor = active.definition.prepare(active.loaded, prepared)
        prepared["loaded_at"] = time.monotonic()
        return replace(active, snapshot=prepared, executor=executor)

    @staticmethod
    def delta(active):
        client = get_redis_client().client
        snapshot = active.snapshot
        cursor, changed = feature_delta.changes(client, snapshot["change_cursor"])
        if not changed:
            return None, 0
        prepared, touched = feature_delta.prepare(snapshot, client, changed, cursor)
        update = getattr(active.executor, "updated", None)
        executor = (update(prepared, touched) if update else
                    active.definition.prepare(active.loaded, prepared))
        return replace(active, snapshot=prepared, executor=executor), sum(map(len, changed.values()))

    def reset(self):
        # Running workers still own their entries until they exit.
        with self.lock:
            self.attempts.clear()

    def schedule(self, target, active, refresh_features, *, missing=False):
        snapshot = active.snapshot if active is not None else None
        seconds = refresh_interval(target, missing)
        now = time.monotonic()
        if (not snapshot or not snapshot.get("feature_file") or seconds <= 0
                or now - snapshot.get("loaded_at", 0) < seconds):
            return
        with self.lock:
            if target in self.workers:
                return
            previous, attempted_at = self.attempts.get(target, (None, 0))
            # Delta publications share the loaded model and full-refresh timestamp.
            # A busy stream must not defeat backoff or pin a superseded snapshot.
            generation = (id(active.loaded), snapshot.get("loaded_at", 0))
            if previous == generation and now - attempted_at < seconds:
                return
            self.attempts[target] = (generation, now)

            def refresh():
                try:
                    with refresh_duration.labels(target).time():
                        if missing:
                            updated = refresh_features(target, missing=True)
                        else:
                            updated = refresh_features(target)
                    refresh_results.labels(target, "success" if updated else "skipped").inc()
                except Exception:
                    refresh_results.labels(target, "error").inc()
                    logging.exception("feature refresh failed; retaining last usable snapshot")
                finally:
                    with self.lock:
                        self.workers.pop(target, None)

            worker = threading.Thread(target=refresh, name=f"feature-refresh-{target}", daemon=True)
            self.workers[target] = worker
            try:
                worker.start()
            except Exception:
                self.workers.pop(target, None)
                raise
