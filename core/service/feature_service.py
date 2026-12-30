"""Encode Redis rows into a new snapshot for one ranking target."""

import numpy as np
import pandas as pd
from algorithm.feature.content_feature import epoch_seconds
from algorithm.feature.feature_catalog import FRESHNESS_FEATURES
from algorithm.feature.feature_space import FeatureSpace

from core.service.feature_source import RedisFeatureSource


class FeatureService:
    NAMESPACES = ("item", "user")

    def __init__(self, source=None):
        self.source = RedisFeatureSource() if source is None else source

    def prepare_all_features(self, feature_file=None):
        """Build a feature snapshot without changing the live scorer."""
        space = FeatureSpace.load(feature_file) if feature_file else None
        return self.build_snapshot(feature_file, space)

    def build_snapshot(self, feature_file, space):
        """Read live rows using the fitted encoder supplied by the model runtime."""
        # A pinned subset was checked against the installed definitions at load time.
        # Its original producer catalog is also compatible with that subset.
        accepted_catalog = (
            (space.catalog_version, space.catalog_sha256)
            if space and space.feature_definitions is not None
            else None
        )
        target_type = space.target_type if space else "item"
        user_feature = self.source.load_user_feature(accepted_catalog)
        # User-to-user ranking takes both sides from the same user snapshot.
        item_feature = self.source.load_item_feature(accepted_catalog) if target_type == "item" else None
        session_rows = (self.source.load_session_features(accepted_catalog)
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

        if space is None:
            return self._legacy_snapshot(user_feature, item_feature)

        candidates = item_feature.items if target_type == "item" else user_feature.users
        if space.feature_definitions is not None:
            self._validate_columns(user_feature, user_feature.users, space.user_columns)
            owner = item_feature if target_type == "item" else user_feature
            self._validate_columns(owner, candidates, space.item_columns)

        user_map, item_map = space.build_maps(user_feature.users, candidates)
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

    @staticmethod
    def _validate_columns(owner, frame, columns):
        available = getattr(owner, "materialized_columns", frame.columns)
        for column in columns:
            if column.name not in available or not frame[column.name].notna().any():
                raise ValueError("online feature has no materialized values: %s" % column.feature_id)

    @staticmethod
    def _legacy_snapshot(user_feature, item_feature):
        """Preserve the original column order for models trained without a sidecar."""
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
            "feature_file": None,
            "feature_set": None,
            "catalog_version": None,
            "model_type": None,
            "target_type": "item",
        }
