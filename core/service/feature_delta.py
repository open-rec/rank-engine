"""Refresh changed Redis entities without rescanning the catalog or mutating a serving snapshot."""

import json
import re
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from algorithm.feature.content_feature import epoch_seconds
from algorithm.feature.feature_catalog import FRESHNESS_FEATURES
from algorithm.feature.item_feature import ItemFeature
from algorithm.feature.user_feature import UserFeature

from core.server.config import Config
from core.inference.rows import PatchedRows
from core.service.event_features import merge_event_features
from core.util.redis_util import get_redis_client

STREAM = "openrec:feature-changes"
KEY = re.compile(r"(?:feature:)?(item|user|session):\{(.+)\}", re.DOTALL)
LIMIT = 4096


class StreamGap(Exception):
    """The last published stream position was trimmed or reset."""


def enabled():
    return (Config.MODEL.FEATURE_DELTA_SECONDS > 0
            and Config.MODEL.FEATURE_REFRESH_SECONDS > 0
            and not Config.SERVER.REPLAY_EPOCH_SECONDS)


def position():
    # Capture before SCAN so changes during a full load are fetched again.
    rows = get_redis_client().client.xrevrange(STREAM, count=1)
    return rows[0][0] if rows else b"0-0"


def changes(client, cursor):
    # Read the anchor and the batch in one operation. An empty response for a
    # real cursor indicates a reset, even when no new entries have arrived.
    rows = client.xrange(STREAM, min=cursor, count=LIMIT + 1)
    if cursor != b"0-0":
        if not rows or rows[0][0] != cursor:
            raise StreamGap
        rows = rows[1:]
    elif len(rows) > LIMIT:
        raise StreamGap
    keys = defaultdict(set)
    for _, fields in rows:
        match = KEY.fullmatch(fields[b"key"].decode())
        if not match:
            raise ValueError("invalid feature change key")
        kind, identity = match.groups()
        keys[kind].add(identity)
    return (rows[-1][0] if rows else cursor), keys


def read_rows(client, kind, identities):
    entities, features = [], {}
    session = kind == "session"
    identities = sorted(identities)
    for start in range(0, len(identities), 128):
        ids = identities[start:start + 128]
        raw = [kind + ":{" + identity + "}" for identity in ids]
        keys = ([] if session else raw) + ["feature:" + key for key in raw]
        values = client.mget(keys)
        for index, identity in enumerate(ids):
            encoded = values[index]
            if encoded is None:
                # A feature alone must never restore a deleted entity.
                continue
            entity = {"id": identity} if session else json.loads(encoded)
            if entity.get("id") != identity:
                raise ValueError("Redis entity ID mismatch")
            entities.append(entity)
            value = values[index if session else index + len(ids)]
            if value is not None:
                row = json.loads(value)
                if row.get("entityId") != identity or not isinstance(row.get("features"), dict):
                    raise ValueError("Redis feature ID or schema mismatch")
                features[identity] = row
    return pd.DataFrame(entities), features


def prepare(snapshot, client, changed, cursor):
    """Use the deployed encoders for just the touched IDs. Return a new snapshot."""
    space = snapshot["space"]
    target = space.target_type
    accepted = ((space.catalog_version, space.catalog_sha256)
                if space.feature_definitions is not None else None)
    result = dict(snapshot, change_cursor=cursor, delta_at=time.monotonic())
    touched = {}
    for kind, identities in changed.items():
        if (kind == "item" and target == "user") or (kind == "session" and not space.session_columns):
            continue
        entities, features = read_rows(client, kind, identities)
        rows = merge_event_features(entities, features, accepted)
        if kind == "item":
            rows = ItemFeature(items=rows).items if not rows.empty else rows
            if set(space.selection.get("context", ())).intersection(FRESHNESS_FEATURES):
                times = {} if rows.empty else dict(zip(rows["id"], epoch_seconds(rows["pub_time"])))
                result["publication_times"] = PatchedRows(snapshot["publication_times"], identities, times)
            blocks = ("items",)
        elif kind == "user":
            rows = UserFeature(users=rows).users if not rows.empty else rows
            blocks = ("users", "items") if target == "user" else ("users",)
        else:
            if "event_count" not in rows:
                rows = pd.DataFrame()
            blocks = ("sessions",)
        for block in blocks:
            updates = {}
            if not rows.empty:
                matrix = getattr(space, "transform_" + block)(rows)
                if not np.isfinite(matrix).all():
                    raise ValueError("non-finite incremental feature values")
                # A single long-lived ID must not retain the whole update matrix.
                updates = {key: vector.copy() for key, vector in zip(rows["id"], matrix, strict=True)}
            if updates or any(key in snapshot[block] for key in identities):
                result[block] = PatchedRows(snapshot[block], identities, updates)
                touched[block] = identities
    return result, touched
