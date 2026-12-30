"""Merge online event snapshots and age their windows for both full and delta reads."""

import logging
import re
import time

import pandas as pd
from algorithm.feature.feature_catalog import FeatureCatalog

from core.server.config import Config


def merge_event_features(entities, snapshots, accepted_catalog=None):
    """Overlay data-processor snapshots onto raw entity rows by entity id.

    Each snapshot stores event values under ``features``. Join to existing
    profiles so stale snapshot keys cannot bring back deleted entities.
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
        # Recompute recency and window values at refresh time.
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
            refresh_window_stats(features, snapshot["recentEventStats"], now)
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


def refresh_window_stats(features, histogram, now):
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
