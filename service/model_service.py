"""Model lifecycle and atomic publication of complete serving runtimes."""

import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path

import torch

from algorithm.utils.file_util import resolve_feature_file
from backends.torch_backend import select_device
from prometheus_client import Counter, Histogram

from config import Config
from error_code import ErrorCode, ReException
from inference.runtime import ModelRuntime
from models.registry import MODEL_REGISTRY
from proto import Model
from service import feature_delta, publication
from util.redis_util import get_redis_client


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


class ModelService:
    def __init__(self, feature_service, registry=None):
        self.feature_service = feature_service
        self.registry = MODEL_REGISTRY if registry is None else registry
        self.runtimes = {}
        self.model_lock = threading.RLock()
        self.load_lock = threading.RLock()
        self.refresh_lock = threading.Lock()
        self.refresh_workers = {}
        self.sync_interval = int(os.getenv("MODEL_SYNC_SECONDS", "0"))
        self.applied = {}
        self.stale = set()
        self.refresh_attempts = {}

    def current(self, target):
        with self.model_lock:
            return self.runtimes.get(target)

    def select_device(self, model_type):
        return select_device(model_type)

    def startup(self):
        for directory in (
            Path(Config.MODEL.ROOT) / "training",
            Path(Config.MODEL.ROOT) / "releases",
        ):
            directory.mkdir(parents=True, exist_ok=True)
            directory.chmod(0o777 if directory.name == "training" else 0o755)
        failures = []
        for target_type in ("item", "user"):
            try:
                self.restore(target_type)
            except Exception as error:
                logging.exception("automatic %s model load failed", target_type)
                failures.append(error)
        if failures and Config.MODEL.REQUIRED:
            raise failures[0]

    def state_path(self, target_type):
        return Path(Config.MODEL.STATE_DIR) / (target_type + ".json")

    def _bootstrap_model_info(self, target_type):
        model_path = (
            Config.MODEL.USER_PATH if target_type == "user" else Config.MODEL.PATH
        )
        if not model_path:
            return None
        feature = (
            Config.MODEL.USER_FEATURE_PATH
            if target_type == "user"
            else Config.MODEL.FEATURE_PATH
        )
        return Model(
            type=Config.MODEL.TYPE,
            model=model_path,
            feature=feature,
            dim=Config.MODEL.DIM,
        )

    def _persist_model(self, info, loaded_info):
        target_type = loaded_info["target_type"]
        path = self.state_path(target_type)
        path.parent.mkdir(parents=True, exist_ok=True)
        load = {
            "type": loaded_info["type"],
            "model": str(Path(info.model).resolve()),
            "feature": (
                str(Path(loaded_info["feature"]).resolve())
                if loaded_info["feature"]
                else None
            ),
            "dim": loaded_info["dim"],
            "factor_dim": loaded_info.get("factor_dim"),
        }
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", dir=path.parent, delete=False
            ) as stream:
                temporary = Path(stream.name)
                json.dump(
                    {
                        "schema_version": 1,
                        "target_type": target_type,
                        "load": load,
                        **({"digests": loaded_info["digests"]} if "digests" in loaded_info else {}),
                    },
                    stream,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            parent = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def synchronize(self, target):
        with self.load_lock:
            path = self.state_path(target)
            try:
                revision = publication.revision(path)
                if revision == self.applied.get(target) and self.current(target) is not None:
                    self.stale.discard(target)
                    return
                if revision is None and target not in self.applied:
                    return self.restore(target)
                self.stale.add(target)
                saved = json.loads(path.read_text())
                publication.validate(saved, target)
                self.load(Model(**saved["load"]), persist=False, expected_target=target,
                          expected_revision=revision, expected_digests=saved.get("digests"))
            except Exception:
                self.stale.add(target)
                raise

    def watch_models(self, stop):
        while not stop.wait(self.sync_interval):
            for target in ("item", "user"):
                try:
                    self.synchronize(target)
                except Exception:
                    logging.exception("cannot synchronize %s model", target)

    def restore(self, target_type):
        # Serialize recovery with publication and recheck after waiting for another
        # load.
        with self.load_lock:
            with self.model_lock:
                current = self.runtimes.get(target_type)
                if current is not None:
                    return
            path = self.state_path(target_type)
            if self.sync_interval and path.exists():
                return self.synchronize(target_type)
            if path.exists():
                try:
                    saved = json.loads(path.read_text())
                    if (
                        saved["schema_version"] != 1
                        or saved["target_type"] != target_type
                    ):
                        raise ValueError("invalid persisted model state")
                    info = Model(**saved["load"])
                    return self.load(
                        info, persist=False, expected_target=target_type
                    )
                except Exception:
                    logging.exception(
                        "persisted %s model is unusable; falling back to bootstrap",
                        target_type,
                    )
                    info = self._bootstrap_model_info(target_type)
                    if info is None:
                        raise
                    # Replace the stale state only after the bootstrap model has
                    # loaded successfully. A transient failure keeps the published
                    # state available for a later retry.
                    return self.load(
                        info, persist=True, expected_target=target_type
                    )
            info = self._bootstrap_model_info(target_type)
            if info is not None:
                return self.load(info, persist=False, expected_target=target_type)

    def load(self, info, persist=True, expected_target=None, expected_revision=None, expected_digests=None):
        model_type = info.type.strip().lower()
        if model_type not in self.registry:
            raise ReException(ErrorCode.INVALID_MODEL)
        with self.load_lock:
            feature_file = info.feature or resolve_feature_file(info.model)
            digests = publication.artifacts(info.model, feature_file) if self.sync_interval else None
            if expected_digests is not None and digests != expected_digests:
                raise ValueError("published artifacts changed before preparation")
            snapshot = self._prepare_snapshot(str(feature_file) if feature_file else None)
            target = snapshot.get("target_type", "item")
            if target not in ("item", "user") or (expected_target and target != expected_target):
                raise ValueError("feature space target does not match requested model")
            declared = snapshot.get("model_type")
            if declared and declared != model_type:
                raise ValueError("feature space belongs to %s, not %s" % (declared, model_type))
            dim = snapshot["dim"] if feature_file else info.dim
            device = self.select_device(model_type)
            definition = self.registry[model_type]
            loaded = definition.load(info, dim, device)
            executor = definition.prepare(loaded, snapshot)
            snapshot["loaded_at"] = time.monotonic()
            metadata = {
                **loaded.metadata,
                "feature_selection": snapshot.get("feature_selection"),
                "type": model_type, "path": info.model,
                "feature": str(feature_file) if feature_file else None,
                "dim": dim, "device": str(device),
                "feature_set": snapshot.get("feature_set"),
                "catalog_version": snapshot.get("catalog_version"),
                "catalog_sha256": snapshot.get("catalog_sha256"),
                "target_type": target,
            }
            if Config.SERVER.REPLAY_EPOCH_SECONDS:
                for name, path in (("model_sha256", info.model), ("feature_sha256", feature_file)):
                    with Path(path).open("rb") as stream:
                        metadata[name] = hashlib.file_digest(stream, "sha256").hexdigest()
            runtime = ModelRuntime(loaded, definition, snapshot, executor, metadata)
            if self.sync_interval:
                publication.probe(runtime, self.feature_service)
                metadata["digests"] = digests
                with publication.exclusive(self.state_path(target)):
                    if publication.artifacts(info.model, feature_file) != digests:
                        raise ValueError("model artifacts changed during preparation")
                    if not persist and publication.revision(self.state_path(target)) != expected_revision:
                        raise ValueError("publication changed during preparation")
                    if persist:
                        self._persist_model(info, metadata)
                    revision = publication.revision(self.state_path(target))
                    with self.model_lock:
                        self.feature_service.activate(snapshot)
                        self.runtimes[target] = runtime
                        if revision:
                            self.applied[target] = revision
                        self.stale.discard(target)
            else:
                with self.model_lock:
                    if persist:
                        self._persist_model(info, metadata)
                    self.feature_service.activate(snapshot)
                    self.runtimes[target] = runtime
            return metadata

    def _prepare_snapshot(self, feature_file):
        cursor = feature_delta.position() if feature_file and feature_delta.enabled() else None
        prepared = self.feature_service.prepare_all_features(feature_file)
        if cursor is not None:
            prepared["change_cursor"] = cursor
        return prepared

    def refresh_delta(self, target):
        """The cursor and all affected feature blocks become visible in one publication."""
        if not feature_delta.enabled():
            return "disabled"
        with self.load_lock:
            active = self.current(target)
            snapshot = active.snapshot if active is not None else None
            if not snapshot or "change_cursor" not in snapshot:
                return "disabled"
            client = get_redis_client().client
            try:
                cursor, changed = feature_delta.changes(client, snapshot["change_cursor"])
            except feature_delta.StreamGap:
                # A backlog exceeding the retention window requires a full reconciliation.
                return "recovered" if self.refresh_features(target, force=True) else "skipped"
            if not changed:
                return "idle"
            prepared, touched = feature_delta.prepare(self.feature_service, snapshot, client, changed, cursor)
            update = getattr(active.executor, "updated", None)
            executor = (update(prepared, touched) if update else
                        active.definition.prepare(active.loaded, prepared))
            replacement = ModelRuntime(active.loaded, active.definition, prepared, executor, active.info)
            with self.model_lock:
                if self.runtimes.get(target) is not active:
                    return "skipped"
                self.feature_service.activate(prepared)
                self.runtimes[target] = replacement
            delta_keys.labels(target).inc(sum(len(ids) for ids in changed.values()))
            return "published"

    def poll_deltas(self, stop):
        """One background thread per process, independent of the request and asyncio pools."""
        while not stop.wait(Config.MODEL.FEATURE_DELTA_SECONDS):
            for target in self.feature_service.NAMESPACES:
                if stop.is_set():
                    return
                try:
                    with delta_duration.labels(target).time():
                        result = self.refresh_delta(target)
                except Exception:
                    logging.exception("incremental feature refresh failed for %s", target)
                    result = "error"
                delta_outcomes.labels(target, result).inc()

    @staticmethod
    def _refresh_interval(target, missing):
        interval = Config.MODEL.FEATURE_REFRESH_SECONDS
        early = Config.MODEL.FEATURE_MISS_REFRESH_SECONDS
        if missing and target == "item" and early > 0 and not Config.SERVER.REPLAY_EPOCH_SECONDS:
            return min(interval, early)
        return interval

    def refresh_features(self, target, force=False, *, missing=False):
        with self.load_lock:
            active = self.current(target)
            snapshot = active.snapshot if active is not None else None
            if snapshot is None or not snapshot.get("feature_file"):
                return
            seconds = self._refresh_interval(target, missing)
            if not force and (seconds <= 0 or time.monotonic() - snapshot.get("loaded_at", 0) < seconds):
                return
            prepared = self._prepare_snapshot(snapshot["feature_file"])
            if prepared["dim"] != active.dim:
                raise ValueError("refreshed features do not match model dimension")
            executor = active.definition.prepare(active.loaded, prepared)
            prepared["loaded_at"] = time.monotonic()
            replacement = ModelRuntime(active.loaded, active.definition, prepared, executor, active.info)
            with self.model_lock:
                if self.runtimes.get(target) is not active:
                    return
                self.feature_service.activate(prepared)
                self.runtimes[target] = replacement
            return True

    def schedule_feature_refresh(self, target, *, missing=False):
        active = self.current(target)
        snapshot = active.snapshot if active is not None else None
        seconds = self._refresh_interval(target, missing)
        now = time.monotonic()
        if (not snapshot or not snapshot.get("feature_file") or seconds <= 0
                or now - snapshot.get("loaded_at", 0) < seconds):
            return
        with self.refresh_lock:
            if target in self.refresh_workers:
                return
            previous, attempted_at = self.refresh_attempts.get(target, (None, 0))
            # Delta publications share the loaded model and full-refresh timestamp.
            # A busy stream must not defeat backoff or pin a superseded snapshot.
            generation = (id(active.loaded), snapshot.get("loaded_at", 0))
            if previous == generation and now - attempted_at < seconds:
                return
            self.refresh_attempts[target] = (generation, now)

            def refresh():
                try:
                    with refresh_duration.labels(target).time():
                        if missing:
                            updated = self.refresh_features(target, missing=True)
                        else:
                            updated = self.refresh_features(target)
                    refresh_results.labels(target, "success" if updated else "skipped").inc()
                except Exception:
                    refresh_results.labels(target, "error").inc()
                    logging.exception("feature refresh failed; retaining last usable snapshot")
                finally:
                    with self.refresh_lock:
                        self.refresh_workers.pop(target, None)

            worker = threading.Thread(target=refresh, name=f"feature-refresh-{target}", daemon=True)
            self.refresh_workers[target] = worker
            try:
                worker.start()
            except Exception:
                self.refresh_workers.pop(target, None)
                raise

    def clean(self):
        with self.model_lock:
            self.runtimes.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
