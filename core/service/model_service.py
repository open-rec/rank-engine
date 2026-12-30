"""Model lifecycle and atomic publication of complete serving runtimes."""

import logging
import os
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from algorithm.utils.file_util import resolve_feature_file
from core.backends.torch_backend import select_device
from core.server.config import Config
from core.server.error_code import ErrorCode, ReException
from core.inference.runtime import ModelRuntime, runtime_stats
from core.models.registry import MODEL_REGISTRY
from core.service import feature_delta, publication
from core.service.feature_refresh import FeatureRefresh, delta_keys
from core.service.runtime_store import PublicationUnknown, RuntimeStore, RuntimeUnavailable, Snapshot


log = logging.getLogger("uvicorn.error")


class ModelService:
    def __init__(self, feature_service, registry=None):
        self.feature_service = feature_service
        self.registry = MODEL_REGISTRY if registry is None else registry
        self.runtimes = {}
        self.model_lock = threading.RLock()
        self.lifecycle = {target: threading.RLock() for target in feature_service.NAMESPACES}
        self.gpu_load_lock = threading.Lock()
        self.refresh = FeatureRefresh(feature_service)
        url = os.getenv("RANK_RUNTIME_URL", "").strip()
        namespace = os.getenv("RANK_RUNTIME_NAMESPACE", "").strip()
        self.store = RuntimeStore(url, namespace or Config.MODEL.STATE_DIR) if url else None
        self.import_local = self.store is not None and not namespace
        self.sync_interval = int(os.getenv("MODEL_SYNC_SECONDS", "2" if self.store else "0"))
        self.desired = {}
        self.installed = {}
        self.sources = {}
        self.unavailable = set()
        self.last_sync = {}
        self.applied = {}
        self.stale = set()
        self.published_targets = set()

    def current(self, target):
        with self.model_lock:
            return self.runtimes.get(target)

    def select_device(self, model_type):
        return select_device(Config.MODEL.DEVICE)

    def startup(self):
        if not self.store:
            log.info("Shared runtime disabled, using local publications or configured default models")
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

    def runtime_status(self):
        with self.model_lock:
            return {
                "managed": self.store is not None,
                "current": dict(self.installed),
                "desired": dict(self.desired),
                "unavailable_targets": sorted(self.unavailable),
                "last_sync": dict(self.last_sync),
                "source": dict(self.sources),
            }

    def _observe(self, target, snapshot):
        with self.model_lock:
            if snapshot.version < self.desired.get(target, 0):
                raise ValueError("model runtime revision regressed")
            if snapshot.raw is not None:
                self.published_targets.add(target)
                snapshot.verify()
            if target in self.unavailable:
                log.info("%s model runtime storage recovered", target)
            self.unavailable.discard(target)
            self.desired[target] = snapshot.version
            self.last_sync[target] = int(time.time())

    def _read(self, target):
        if not self.store:
            return Snapshot(0, *publication.read(self.state_path(target)))
        snapshot = self.store.read(target)
        self._observe(target, snapshot)
        return snapshot

    def _default(self, target, offline=False):
        if self.current(target) is None:
            info = publication.bootstrap(target)
            if info is not None:
                log.info("Loading default %s model type=%s path=%s", target, info.type, info.model)
                return self.load(info, persist=False, expected_target=target,
                                 expected=None if offline else Snapshot())
        with self.model_lock:
            self.stale.discard(target)

    def restore(self, target):
        # A score may have waited for another thread to finish loading this target.
        with self.lifecycle[target]:
            if self.current(target) is None:
                return self.synchronize(target)

    def synchronize(self, target):
        with self.lifecycle[target]:
            try:
                return self._synchronize(target)
            except Exception:
                if self.sync_interval or self.store:
                    with self.model_lock:
                        self.stale.add(target)
                raise

    def _synchronize(self, target):
        try:
            snapshot = self._read(target)
        except RuntimeUnavailable:
            with self.model_lock:
                if target not in self.unavailable:
                    log.warning("%s runtime unavailable, retaining active model or using defaults", target)
                self.unavailable.add(target)
                if target in self.runtimes:
                    return
                if target in self.published_targets:
                    raise
            return self._default(target, offline=True)

        path = self.state_path(target)
        if snapshot.raw is None:
            if self.import_local and not publication.legacy_path(path).exists():
                revision, raw = publication.read(path)
                if raw is not None:
                    with self.model_lock:
                        self.published_targets.add(target)
                    info, digests = publication.decode(raw, target)
                    if not digests:
                        raise ValueError("missing legacy artifact digests")
                    return self.load(info, expected_target=target, expected_digests=digests,
                                     legacy_revision=revision)
            if target in self.published_targets:
                raise FileNotFoundError("published model record disappeared")
            return self._default(target)

        # Also retire old files on other replica volumes and after an interrupted migration.
        if self.import_local and path.exists() and not publication.legacy_path(path).exists():
            with publication.exclusive(path):
                publication.archive_legacy(path)

        with self.model_lock:
            self.published_targets.add(target)
            active = self.runtimes.get(target)
            if active and self._matches(target, active, snapshot):
                self._activated(target, snapshot)
                return
            if self.sync_interval or self.store:
                self.stale.add(target)
        info, digests = publication.decode(snapshot.raw, target)
        if self.store and not digests:
            raise ValueError("missing published artifact digests")
        if active is None:
            default = publication.bootstrap(target)
            if default and (info.type, info.model, info.feature) == (default.type, default.model, default.feature):
                log.info("Published %s model matches default paths, verifying before startup", target)
        return self.load(info, persist=False, expected_target=target,
                         expected=snapshot, expected_digests=digests)

    def _matches(self, target, active, snapshot):
        if self.applied.get(target) == snapshot.digest:
            return True
        if self.store and self.sources.get(target) == "default":
            raw = publication.encode(active.info, active.info["digests"])
            if snapshot.raw == raw:
                log.info("%s runtime matches the verified default model", target)
                return True
        return False

    def _activated(self, target, snapshot):
        """Record only the version actually serving, while holding model_lock."""
        if self.store:
            self.installed[target] = snapshot.version
        if snapshot.digest is not None:
            self.published_targets.add(target)
            self.applied[target] = snapshot.digest
            self.sources[target] = "runtime" if self.store else "file"
        else:
            self.sources[target] = "default"
        self.stale.discard(target)

    def watch_models(self, target, stop):
        while not stop.wait(self.sync_interval):
            try:
                self.synchronize(target)
            except Exception:
                logging.exception("cannot synchronize %s model", target)

    def _prepare_runtime(self, info, model_type, feature_file, digests, expected_target):
        snapshot = self.refresh.prepare_snapshot(str(feature_file) if feature_file else None)
        target = snapshot.get("target_type", "item")
        if target not in self.feature_service.NAMESPACES or (expected_target and target != expected_target):
            raise ValueError("feature space target does not match requested model")
        declared = snapshot.get("model_type")
        if declared and declared != model_type:
            raise ValueError("feature space belongs to %s, not %s" % (declared, model_type))
        dim = snapshot["dim"] if feature_file else info.dim
        device = self.select_device(model_type)
        definition = self.registry[model_type]
        with self.gpu_load_lock if device.type == "cuda" else nullcontext():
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
            metadata.update(model_sha256=digests["model"], feature_sha256=digests["feature"])
        if self.sync_interval or self.store:
            metadata["digests"] = digests
        return ModelRuntime(loaded, definition, snapshot, executor, metadata)

    def load(self, info, persist=True, expected_target=None, expected=None, expected_digests=None,
             legacy_revision=None):
        model_type = info.type.strip().lower()
        if model_type not in self.registry:
            raise ReException(ErrorCode.INVALID_MODEL)
        feature_file = info.feature or resolve_feature_file(info.model)
        target = expected_target or info.target_type or publication.feature_target(feature_file)
        if target not in self.lifecycle:
            raise ValueError("unknown ranking target")
        if expected_digests is None and info.expected_digests:
            expected_digests = info.expected_digests.model_dump()
        with self.lifecycle[target]:
            digests = publication.artifacts(info.model, feature_file)
            if expected_digests is not None and digests != expected_digests:
                raise ValueError("published artifact digest mismatch")
            runtime = self._prepare_runtime(info, model_type, feature_file, digests, target)
            if self.sync_interval or self.store:
                publication.probe(runtime)
            path = self.state_path(target)
            retire = persist and self.import_local and path.exists()
            lock_file = retire or legacy_revision is not None or (self.sync_interval and not self.store)
            with publication.exclusive(path) if lock_file else nullcontext():
                if publication.artifacts(info.model, feature_file) != digests:
                    raise ValueError("model artifacts changed during preparation")
                if legacy_revision is not None and publication.legacy_path(path).exists():
                    # A peer sharing the volume completed the import while we were preparing.
                    # Only join the exact publication. Never append from the retired file.
                    snapshot = self._read(target)
                    if snapshot.raw != publication.encode(runtime.info, digests):
                        raise ValueError("shared publication changed during migration")
                else:
                    if legacy_revision is not None and publication.revision(path) != legacy_revision:
                        raise ValueError("local publication changed during migration")
                    snapshot = self._commit(target, path, runtime, digests, persist, expected)
                with self.model_lock:
                    self.runtimes[target] = runtime
                    self._activated(target, snapshot)
                if retire:
                    try:
                        publication.archive_legacy(path)
                    except OSError:
                        log.exception("Cannot archive %s publication, retrying on sync", target)
                if self.store and snapshot.version:
                    log.info("Activated %s model runtime revision %s", target, snapshot.version)
            return self._info(runtime, snapshot.version)

    def _info(self, runtime, revision):
        if self.store:
            return dict(runtime.info, runtime_revision=revision)
        return runtime.info

    def confirmed(self, target):
        """Reconcile only a serving version that still matches shared storage."""
        with self.lifecycle[target]:
            if self.store:
                snapshot = self.store.read(target)
                if snapshot.raw is not None:
                    snapshot.verify()
                if (snapshot.version != self.installed.get(target, 0)
                        or snapshot.digest != self.applied.get(target)):
                    raise PublicationUnknown("runtime not yet confirmed")
            with self.model_lock:
                active = self.runtimes.get(target)
                return self._info(active, self.installed.get(target, 0)) if active else None

    def _commit(self, target, path, runtime, digests, persist, expected):
        if not persist:
            if expected is not None and expected != self._read(target):
                raise ValueError("publication changed during preparation")
            return expected or Snapshot()
        if not self.store:
            return Snapshot(digest=publication.persist(path, runtime.info, digests))
        raw = publication.encode(runtime.info, digests)
        try:
            snapshot = self.store.publish(target, self.desired.get(target, 0), raw)
        except PublicationUnknown as error:
            # Never retry the write here. A lost commit response can hide a successful write.
            try:
                snapshot = self.store.read(target)
                snapshot.verify()
            except (RuntimeUnavailable, ValueError):
                raise error from None
            if snapshot.raw != raw:
                raise
        self._observe(target, snapshot)
        return snapshot

    def _replace(self, target, active, replacement):
        """Install the snapshot and executor together unless /clean retired the model."""
        with self.model_lock:
            if self.runtimes.get(target) is not active:
                return False
            self.runtimes[target] = replacement
            return True

    def refresh_features(self, target, force=False, *, missing=False):
        with self.lifecycle[target]:
            active = self.current(target)
            if active is None:
                return False
            replacement = self.refresh.full(target, active, force, missing)
            return replacement is not None and self._replace(target, active, replacement)

    def refresh_delta(self, target):
        if not feature_delta.enabled():
            return "disabled"
        with self.lifecycle[target]:
            active = self.current(target)
            if active is None or not active.snapshot or "change_cursor" not in active.snapshot:
                return "disabled"
            try:
                replacement, count = self.refresh.delta(active)
            except feature_delta.StreamGap:
                return "recovered" if self.refresh_features(target, force=True) else "skipped"
            if replacement is None:
                return "idle"
            if not self._replace(target, active, replacement):
                return "skipped"
            delta_keys.labels(target).inc(count)
            return "published"

    def schedule_feature_refresh(self, target, *, missing=False):
        self.refresh.schedule(target, self.current(target), self.refresh_features, missing=missing)

    def feature_stats(self):
        with self.model_lock:
            now = time.monotonic()
            return {
                target: runtime_stats(self.runtimes.get(target), now)
                for target in self.feature_service.NAMESPACES
            }

    def clean(self):
        with self.model_lock:
            self.runtimes.clear()
            self.applied.clear()
            self.installed.clear()
            self.sources.clear()
            self.stale.clear()
        self.refresh.reset()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
