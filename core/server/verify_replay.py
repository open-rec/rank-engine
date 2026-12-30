"""Compare a frozen Redis feature snapshot with a fresh offline reconstruction."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from algorithm.feature.feature_space import FeatureSpace
from algorithm.feature.item_feature import ItemFeature
from algorithm.feature.user_feature import UserFeature
from tool.check_default_artifacts import valid

from core.server.config import Config
from core.service.feature_service import FeatureService


def check_vectors(expected, actual, role):
    if not expected or expected.keys() != actual.keys():
        raise ValueError(f"{role} identifiers differ or are empty")
    count = 0
    for key, vector in expected.items():
        offline = np.asarray(vector, dtype=np.float32)
        online = np.asarray(actual[key], dtype=np.float32)
        if not np.isfinite(offline).all() or not np.array_equal(offline, online):
            raise ValueError(f"{role} vector mismatch or non-finite features")
        count += offline.size
    return count


def verify(data, models):
    epoch = Config.SERVER.REPLAY_EPOCH_SECONDS
    if not epoch or not valid(data, models):
        raise ValueError("use a verified replay bundle and OPENREC_REPLAY_EPOCH_SECONDS")
    manifest = json.loads((models / "default.manifest.json").read_text())
    if epoch != manifest["training"].get("replay_epoch_seconds"):
        raise ValueError("bundle and replay clock differ")
    events = pd.read_csv(data / "event.csv")
    if not (events["time"] < epoch).all():
        raise ValueError("training events must precede replay")
    users = UserFeature(pd.read_csv(data / "user.csv"), events, epoch).users
    items = ItemFeature(pd.read_csv(data / "item.csv"), events, epoch).items
    service = FeatureService()
    results = {}
    for family in ("lr", "fm", "lightgbm"):
        path = models / "rank/item" / family / (family + ".features.json")
        space = FeatureSpace.load(path)
        if space.user_width + space.item_width != space.dim:
            raise ValueError("only entity-only item models can be verified")
        offline_users, offline_items = space.build_maps(users, items)
        online = service.prepare_all_features(path)
        results[family] = {
            "user_values": check_vectors(offline_users, online["users"], "user"),
            "item_values": check_vectors(offline_items, online["items"], "item"),
        }
    return {"epoch": epoch, "users": len(users), "items": len(items), "checked": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.data, args.model_root), sort_keys=True))
