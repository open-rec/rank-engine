"""Read Redis entities and materialize the frames consumed by fitted encoders."""

import json
import logging

import pandas as pd
from algorithm.feature.item_feature import ItemFeature
from algorithm.feature.user_feature import UserFeature

from core.server.config import Config
from core.service.event_features import merge_event_features
from core.util.redis_util import get_redis_client


class RedisFeatureSource:
    @staticmethod
    def batch_load(key_pattern="*", batch_size=500):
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
                if value is None:
                    continue
                try:
                    key_values[key] = json.loads(value.decode("utf-8"))
                except ValueError:
                    logging.warning("cannot decode Redis feature row %s", key)

        for key in redis_client.scan_iter(key_pattern, count=batch_size):
            batch_keys.append(key.decode("utf-8"))
            if len(batch_keys) >= batch_size:
                update_key_values(batch_keys)
                batch_keys = []
        if batch_keys:
            update_key_values(batch_keys)

        return dict(enumerate(value for value in key_values.values() if value))

    def load_user_feature(self, accepted_catalog=None):
        user_data = self.batch_load("user:*", batch_size=500)
        users = pd.DataFrame.from_dict(user_data, orient="index")
        users = merge_event_features(
            users,
            self.batch_load("feature:user:*", batch_size=500),
            accepted_catalog,
        )
        user_feature = UserFeature(users=users)
        user_feature.materialized_columns = set(users.columns)
        return user_feature

    def load_item_feature(self, accepted_catalog=None):
        item_data = self.batch_load("item:*", batch_size=500)
        items = pd.DataFrame.from_dict(item_data, orient="index")
        items = merge_event_features(
            items,
            self.batch_load("feature:item:*", batch_size=500),
            accepted_catalog,
        )
        item_feature = ItemFeature(items=items, as_of_time=Config.SERVER.REPLAY_EPOCH_SECONDS or None)
        # ItemFeature applies the shared content materializer (including
        # camelCase aliases and content_age_hours) used by offline training.
        item_feature.materialized_columns = set(item_feature.items.columns)
        return item_feature

    def load_session_features(self, accepted_catalog=None):
        snapshots = self.batch_load("feature:session:*", batch_size=500)
        identities = [{"id": snapshot["entityId"]} for snapshot in snapshots.values()
                      if snapshot.get("entityId") and isinstance(snapshot.get("features"), dict)]
        if not identities:
            return pd.DataFrame()
        # Sessions use the same catalog and refresh-time semantics as entities.
        rows = merge_event_features(
            pd.DataFrame(identities).drop_duplicates("id"), snapshots, accepted_catalog)
        return rows if "event_count" in rows else pd.DataFrame()
