"""Request feature encoding and lazy dense-batch assembly."""

from dataclasses import dataclass

import numpy as np
from algorithm.feature.feature_catalog import FRESHNESS_FEATURES
from algorithm.feature.context_feature import materialize_request_context, request_freshness

from inference.rows import lookup


@dataclass
class InferenceBatch:
    request: object
    dim: int
    snapshot: object
    space: object
    user_features: object
    candidate_features: list
    candidate_ids: list
    dynamic_parts: list
    missing_scores: dict
    projection: object = None

    def matrix(self):
        items = self.candidate_features
        if self.projection is not None:
            items = lookup(self.snapshot["items"], self.candidate_ids)
        item_width = items[0].size
        user_width = (self.space.user_width if self.space is not None
                      else self.dim - item_width)
        if self.user_features is None:
            self.user_features = np.zeros(user_width, dtype=np.float32)
        parts = [self.user_features, np.asarray(items, dtype=np.float32)]
        if self.space is not None:
            session = self.snapshot.get("sessions", {}).get(self.request.session_id)
            if session is None:
                session = np.zeros(self.space.session_width, dtype=np.float32)
            parts.append(session)
            parts.extend(self.dynamic_parts)
        if sum(part.shape[-1] for part in parts) != self.dim:
            raise ValueError("feature dimension does not match loaded model")
        # Broadcast shared vectors and cast directly into one float32
        # allocation instead of concatenating and copying each row.
        matrix = np.empty((len(self.candidate_ids), self.dim), dtype=np.float32)
        offset = 0
        for part in parts:
            width = part.shape[-1]
            matrix[:, offset:offset + width] = part
            offset += width
        return matrix


def uses_candidate_context(space):
    """Does the scorer need per-candidate payloads from the caller?"""
    if space is None or not (space.context_width or space.interaction_width):
        return False
    if space.interaction_width:
        return True
    # A compact request already includes the clock and ordered candidate IDs.
    return any(column.feature_id not in FRESHNESS_FEATURES for column in space.context_columns)


def prepare_batch(request, runtime, feature_service):
    snapshot = runtime.snapshot
    candidate_ids = request.candidate_ids or request.item_ids
    target_type = runtime.info.get("target_type", "item")
    space = snapshot.get("space") if snapshot is not None else None
    user_features = (
        snapshot["users"].get(request.user_id)
        if snapshot is not None
        else feature_service.get_user_feature_by_id(
            request.user_id, namespace=target_type
        )
    )
    projection = getattr(getattr(runtime, "executor", None), "projected", None)
    if projection is not None:
        # The projection already contains the exact set of live candidates.
        # Filter on it once instead of looking up feature vectors we never use.
        candidates = projection.candidates(candidate_ids)
    elif snapshot is not None:
        candidates = lookup(snapshot["items"], candidate_ids)
    else:
        get = (feature_service.get_item_feature_by_id if target_type == "item"
               else feature_service.get_candidate_user_feature_by_id)
        candidates = list(map(get, candidate_ids))
    item_score_map = {}
    if all(row is not None for row in candidates):
        hit_items = candidate_ids
        hit_positions = slice(None)
        candidate_features = candidates
    else:
        hit_items, hit_positions, candidate_features = [], [], []
        for position, (item_id, row) in enumerate(zip(candidate_ids, candidates)):
            if row is None:
                item_score_map[item_id] = 0.0
                continue
            candidate_features.append(row)
            hit_items.append(item_id)
            hit_positions.append(position)
    dynamic_parts = []
    if hit_items and space is not None and (space.context_width or space.interaction_width):
        # Derive freshness on the full list before dropping absent candidates.
        derived = {}
        if any(column.feature_id in FRESHNESS_FEATURES for column in space.context_columns):
            publications = snapshot["publication_times"]
            derived = request_freshness(
                request.context.get("request_time"), lookup(publications, candidate_ids)
            )
        if uses_candidate_context(space):
            contexts = materialize_request_context(
                request.context, candidate_ids, request.context.get("request_time"), request.candidate_contexts
            )
            for key, values in derived.items():
                contexts[key] = values
            contexts = contexts.iloc[hit_positions]
            if space.context_width:
                dynamic_parts.append(space.transform_contexts(contexts))
            if space.interaction_width:
                dynamic_parts.append(space.transform_interactions(contexts))
        else:
            dynamic_parts.append(space.transform_dense_context(derived)[hit_positions])
    return InferenceBatch(
        request, runtime.dim, snapshot, space, user_features,
        candidate_features, hit_items, dynamic_parts, item_score_map, projection,
    )
