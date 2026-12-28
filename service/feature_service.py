import json
import logging
import threading
import time
import re

import numpy as np
import pandas as pd
from algorithm.feature.content_feature import epoch_seconds
from algorithm.feature.item_feature import ItemFeature
from algorithm.feature.user_feature import UserFeature
from algorithm.feature.feature_space import FeatureSpace
from algorithm.feature.feature_catalog import FRESHNESS_FEATURES, FeatureCatalog

from config import Config
from sugar import singleton
from util.redis_util import get_redis_client


@singleton
class FeatureService(object):
    NAMESPACES = ("item", "user")

    def __init__(self):
        self.namespaces = {
            name: self._empty_snapshot(name) for name in self.NAMESPACES
        }
        self.lock = threading.RLock()

    @staticmethod
    def _empty_snapshot(namespace):
        return {
            "users": {},
            "items": {},
            "sessions": {},
            "space": None,
            "dim": 0,
            "feature_file": None,
            "feature_set": None,
            "catalog_version": None,
            "catalog_sha256": None,
            "model_type": None,
            "target_type": namespace,
            "loaded_at": 0,
        }

    def load_all_features(self, feature_file=None, namespace=None):
        if feature_file:
            snapshot = self.prepare_all_features(feature_file)
            self.activate(snapshot)
            return
        namespaces = [namespace] if namespace else list(self.NAMESPACES)
        for name in namespaces:
            with self.lock:
                active_file = self.namespaces[name]["feature_file"]
            if active_file:
                self.activate(self.prepare_all_features(active_file))

    def prepare_all_features(self, feature_file=None):
        """Build a feature snapshot without changing the live scorer."""
        space = FeatureSpace.load(feature_file) if feature_file else None
        # A pinned subset was checked against the installed definitions above.
        # Its original producer catalog is also compatible with that subset.
        accepted_catalog = (
            (space.catalog_version, space.catalog_sha256)
            if space and space.feature_definitions is not None
            else None
        )
        target_type = space.target_type if space else "item"
        user_feature = self.load_user_feature(accepted_catalog)
        # User-to-user ranking takes both sides from the same user snapshot.
        item_feature = self.load_item_feature(accepted_catalog) if target_type == "item" else None
        session_rows = (self._load_session_features(accepted_catalog)
                        if space and space.session_columns else pd.DataFrame())
        if user_feature.users.empty or (
            target_type == "item" and item_feature.items.empty
        ):
            return {
                "users": {},
                "items": {},
                "sessions": {},
                "space": space,
                "dim": 0,
                "feature_file": feature_file,
                "feature_set": None,
                "catalog_version": None,
                "catalog_sha256": None,
                "model_type": None,
                "target_type": target_type,
            }

        if space:
            candidates = (
                item_feature.items
                if target_type == "item"
                else user_feature.users
            )
            if space.feature_definitions is not None:
                candidate_feature = (
                    item_feature if target_type == "item" else user_feature
                )
                for owner, frame, columns in (
                    (user_feature, user_feature.users, space.user_columns),
                    (candidate_feature, candidates, space.item_columns),
                ):
                    for column in columns:
                        available = getattr(
                            owner, "materialized_columns", set(frame.columns)
                        )
                        if (
                            column.name not in available
                            or not frame[column.name].notna().any()
                        ):
                            raise ValueError(
                                "online feature has no materialized values: %s"
                                % column.feature_id
                            )
            user_map, item_map = space.build_maps(
                user_feature.users, candidates
            )
            session_map = {}
            if not session_rows.empty and space.session_columns:
                session_map = space._build_map(
                    session_rows, space.transform_sessions(session_rows))
            publication_times = {}
            if set(space.selection.get("context", ())).intersection(FRESHNESS_FEATURES):
                publication_times = dict(zip(candidates["id"].astype(str), epoch_seconds(candidates["pub_time"])))
            return {
                "publication_times": publication_times,
                "users": user_map,
                "items": item_map,
                "sessions": session_map,
                "space": space,
                "dim": space.dim,
                "feature_selection": space.selection,
                "feature_file": feature_file,
                "feature_set": space.feature_set,
                "catalog_version": space.catalog_version,
                "catalog_sha256": space.catalog_sha256,
                "model_type": space.model_type,
                "target_type": target_type,
            }

        user_features = np.hstack(
            [
                user_feature.country,
                user_feature.city,
                user_feature.gender,
                user_feature.age,
                user_feature.tags,
            ]
        )

        item_features = np.hstack(
            [
                item_feature.category,
                item_feature.scene,
                item_feature.weight,
            ]
        )

        user_map = {
            user_id: user_features[i]
            for i, user_id in enumerate(user_feature.raw_id)
        }

        item_map = {
            item_id: item_features[i]
            for i, item_id in enumerate(item_feature.raw_id)
        }
        return {
            "users": user_map,
            "items": item_map,
            "sessions": {},
            "space": None,
            "dim": user_features.shape[1] + item_features.shape[1],
            "feature_file": feature_file,
            "feature_set": None,
            "catalog_version": None,
            "model_type": None,
            "target_type": "item",
        }

    def _load_session_features(self, accepted_catalog=None):
        snapshots = self._batch_load("feature:session:*", batch_size=500)
        identities = [{"id": snapshot["entityId"]} for snapshot in snapshots.values()
                      if snapshot.get("entityId") and isinstance(snapshot.get("features"), dict)]
        if not identities:
            return pd.DataFrame()
        # Sessions use the same catalog and refresh-time semantics as entities.
        rows = self._merge_event_features(
            pd.DataFrame(identities).drop_duplicates("id"), snapshots, accepted_catalog)
        return rows if "event_count" in rows else pd.DataFrame()

    def activate(self, snapshot):
        namespace = snapshot.get("target_type", "item")
        if namespace not in self.NAMESPACES:
            raise ValueError("unsupported feature namespace: %s" % namespace)
        with self.lock:
            activated = dict(snapshot)
            # A patch leaves the full-refresh clock unchanged so stale time windows still age out.
            if not activated.get("loaded_at"):
                activated["loaded_at"] = time.monotonic()
            self.namespaces[namespace] = activated

    @staticmethod
    def _batch_load(key_pattern="*", batch_size=500):
        redis_client = get_redis_client()
        key_values = {}
        batch_keys = []

        def update_key_values(keys):
            values = redis_client.mget_values(keys)
            if None in values:
                # MGET also returns nil for non-string keys. Preserve GET's
                # wrong-type failure so a corrupt snapshot cannot go live.
                values = redis_client.batch_get_values(keys)
            for key, value in zip(keys, values):
                try:
                    key_values[key] = json.loads(value.decode("utf-8"))
                except Exception as e:
                    logging.warning(f"load key:{key}, value:{value} failed")
                    continue

        for key in redis_client.scan_iter(key_pattern, count=batch_size):
            batch_keys.append(key.decode("utf-8"))
            if len(batch_keys) >= batch_size:
                update_key_values(batch_keys)
                batch_keys = []
        if batch_keys:
            update_key_values(batch_keys)

        filter_values = {
            key: value for key, value in key_values.items() if value
        }
        return {i: value for i, value in enumerate(filter_values.values())}

    def load_user_feature(self, accepted_catalog=None):
        user_data = self._batch_load("user:*", batch_size=500)
        users = pd.DataFrame.from_dict(user_data, orient="index")
        users = self._merge_event_features(
            users,
            self._batch_load("feature:user:*", batch_size=500),
            accepted_catalog,
        )
        user_feature = UserFeature(users=users)
        user_feature.materialized_columns = set(users.columns)
        return user_feature

    def load_item_feature(self, accepted_catalog=None):
        item_data = self._batch_load("item:*", batch_size=500)
        items = pd.DataFrame.from_dict(item_data, orient="index")
        items = self._merge_event_features(
            items,
            self._batch_load("feature:item:*", batch_size=500),
            accepted_catalog,
        )
        item_feature = ItemFeature(items=items, as_of_time=Config.SERVER.REPLAY_EPOCH_SECONDS or None)
        # ItemFeature applies the shared content materializer (including
        # camelCase aliases and content_age_hours) used by offline training.
        item_feature.materialized_columns = set(item_feature.items.columns)
        return item_feature

    @classmethod
    def _merge_event_features(cls, entities, snapshots, accepted_catalog=None):
        """Overlay data-processor snapshots onto raw entity rows by entity id.

        A snapshot is stored as ``{entityId, features: {...}}`` rather than as
        a flat entity.
        Keep the raw profile as the left-hand side: deleted/stale snapshot keys
        must not recreate
        an entity that is absent from the serving entity table.
        """
        if entities.empty or not snapshots:
            return entities
        rows = []
        catalog = FeatureCatalog.load()
        entity_ids = set(entities["id"].dropna().astype(str))
        incompatible = 0
        for snapshot in snapshots.values():
            entity_id = snapshot.get("entityId")
            features = snapshot.get("features")
            string_features = snapshot.get("stringFeatures") or {}
            # Streaming tombstones and E2E fixtures may leave an old feature
            # key behind after the corresponding serving entity disappears.
            # Such an orphan cannot participate in scoring and must not make a
            # newer catalog unusable for every live entity.
            if str(entity_id) not in entity_ids or not isinstance(features, dict):
                continue
            snapshot_sha = snapshot.get("catalogSha256")
            snapshot_version = snapshot.get("catalogVersion")
            epoch = Config.SERVER.REPLAY_EPOCH_SECONDS
            if epoch:
                as_of = int(snapshot.get("asOfTime") or 0)
                if Config.SERVER.REPLAY_STREAM_SNAPSHOTS:
                    # Bootstrap emits a zero vector even for never-exposed items.
                    if (0 < as_of <= epoch and features.get("event_last_time") == 0
                            and not any(features.values()) and not string_features
                            and not snapshot.get("recentEventStats")
                            and not snapshot.get("recentEventTimeCounts")):
                        rows.append(dict(features, id=entity_id))
                        continue
                    # Stream snapshots are emitted at the last event. A later
                    # request can age the retained buckets, never undo events.
                    buckets = (snapshot.get("recentEventStats"), snapshot.get("recentEventTimeCounts"))
                    if (not 0 < as_of < epoch
                            or features.get("event_last_time") != as_of
                            or snapshot.get("sourceWatermark") != as_of
                            or any(not isinstance(hist, dict) or not hist
                                   or any(not 0 < int(stamp) <= as_of for stamp in hist)
                                   for hist in buckets)):
                        raise ValueError("invalid event-time snapshot at replay cutoff")
                elif as_of != epoch:
                    raise ValueError("feature snapshot does not match replay cutoff")
            if snapshot_sha and (int(snapshot_version), snapshot_sha) not in (
                (catalog.version, catalog.sha256),
                accepted_catalog,
            ):
                incompatible += 1
                continue
            # Window and recency values are time-dependent. Re-materialize them
            # when rank-engine
            # refreshes its serving snapshot instead of freezing them at the
            # last arriving event.
            features = dict(features)
            features.update(string_features)
            now = epoch or int(time.time())
            last_time = int(features.get("event_last_time", 0) or 0)
            if "event_recency_seconds" in features:
                features["event_recency_seconds"] = (
                    max(0, now - last_time) if last_time else 0
                )
            histogram = snapshot.get("recentEventTimeCounts") or {}
            if histogram:
                for name in features:
                    match = re.match(r"^event_count_(\d+)d$", name)
                    if not match:
                        continue
                    boundary = now - int(match.group(1)) * 86400
                    features[name] = sum(
                        int(count)
                        for event_time, count in histogram.items()
                        if boundary <= int(event_time) <= now
                    )
            if isinstance(snapshot.get("recentEventStats"), dict):
                cls._refresh_window_stats(features, snapshot["recentEventStats"], now)
            rows.append(dict(features, id=entity_id))
        if incompatible:
            logging.warning(
                "ignored %d realtime feature snapshots from an incompatible catalog",
                incompatible,
            )
        if not rows:
            return entities
        feature_frame = pd.DataFrame(rows).drop_duplicates("id", keep="last")
        feature_columns = [
            name for name in feature_frame.columns if name != "id"
        ]
        # A refreshed realtime snapshot is authoritative for behavioural
        # columns.
        entities = entities.drop(
            columns=[c for c in feature_columns if c in entities.columns]
        )
        return entities.merge(feature_frame, how="left", on="id")

    @staticmethod
    def _refresh_window_stats(features, histogram, now):
        """Refresh bounded windows from mutation-resolved producer time buckets."""
        buckets = [(int(stamp), values) for stamp, values in histogram.items()]

        window_totals = {}

        def total(key, seconds):
            if seconds not in window_totals:
                sums = {}
                for stamp, values in buckets:
                    if now - seconds <= stamp <= now:
                        for field, value in values.items():
                            sums[field] = sums.get(field, 0.0) + float(value)
                window_totals[seconds] = sums
            return window_totals[seconds].get(key, 0.0)

        def ratio(numerator, denominator):
            return numerator / denominator if denominator > 0 else 0.0

        rates = {"ctr": ("click", "expose"),
                 "collect_per_click": ("collect", "click"),
                 "buy_per_click": ("buy", "click"),
                 "buy_per_collect": ("buy", "collect")}
        for name in list(features):
            match = re.fullmatch(r"event_(count|expose_count|value_sum)_(\d+)([mhd])", name)
            if match:
                operation, amount, unit = match.groups()
                seconds = int(amount) * {"m": 60, "h": 3600, "d": 86400}[unit]
                key = {"count": "count", "expose_count": "count:expose",
                       "value_sum": "value_sum"}[operation]
                features[name] = total(key, seconds)
                continue
            match = re.fullmatch(r"event_(ctr|collect_per_click|buy_per_click|buy_per_collect)_(\d+)d", name)
            if match:
                numerator, denominator = rates[match.group(1)]
                seconds = int(match.group(2)) * 86400
                features[name] = ratio(total("count:" + numerator, seconds),
                                       total("count:" + denominator, seconds))
                continue
            match = re.fullmatch(r"event_(click|buy)_price_mean_(\d+)d", name)
            if match:
                event_type, days = match.groups()
                seconds = int(days) * 86400
                features[name] = ratio(total("price_sum:" + event_type, seconds),
                                       total("price_count:" + event_type, seconds))
        if "event_recent_to_long_click_price_ratio" in features:
            features["event_recent_to_long_click_price_ratio"] = ratio(
                features.get("event_click_price_mean_1d", 0),
                features.get("event_click_price_mean_30d", 0))

    def get_item_feature_by_id(self, id=""):
        with self.lock:
            return self.namespaces["item"]["items"].get(id)

    def get_user_feature_by_id(self, id="", namespace="item"):
        with self.lock:
            return self.namespaces[namespace]["users"].get(id)

    def get_candidate_user_feature_by_id(self, id=""):
        with self.lock:
            return self.namespaces["user"]["items"].get(id)

    def refresh_if_stale(self, seconds, namespace="item"):
        with self.lock:
            loaded_at = self.namespaces[namespace]["loaded_at"]
        if (
            seconds > 0
            and loaded_at
            and time.monotonic() - loaded_at >= seconds
        ):
            self.load_all_features(namespace=namespace)

    def stats(self):
        with self.lock:
            now = time.monotonic()
            return {
                name: {
                    **({"delta_age_seconds": (
                        max(0.0, now - snapshot["delta_at"]) if "delta_at" in snapshot else None
                    )} if "change_cursor" in snapshot else {}),
                    "snapshot_age_seconds": (
                        max(0.0, now - snapshot["loaded_at"]) if snapshot.get("loaded_at") else None
                    ),
                    "users": len(snapshot["users"]),
                    "candidates": len(snapshot["items"]),
                    "dim": snapshot["dim"],
                    "feature_file": snapshot["feature_file"],
                }
                for name, snapshot in self.namespaces.items()
            }
