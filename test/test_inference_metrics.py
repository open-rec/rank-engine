"""Feature coverage is measured before source padding or candidate zero scores."""
import numpy as np
import pytest
import torch
from prometheus_client import REGISTRY

from algorithm.rank.lr import LRModel
from core.server import main as server
from core.server.proto import UserItems
from helpers import install_model


@pytest.mark.parametrize("target", ["item", "user"])
def test_batch_counters_include_duplicates_and_exclude_empty_requests(target):
    model = LRModel(2)
    with torch.no_grad():
        model.linear.weight.zero_()
        model.linear.bias.fill_(-1000)  # A present candidate can also score zero.
    install_model(model, target=target, snapshot={
        "users": {"source": np.ones(1)}, "items": {"hit": np.ones(1)},
    })
    expected = {
        "candidate_feature_hits_total": 2, "source_user_feature_hits_total": 1,
        "batch_size_count": 2, "batch_size_sum": 4,
        "all_candidates_missing_total": 1, "prediction_seconds_count": 1,
    }
    labels = {"target_type": target, "model_type": "lr"}

    def read():
        return {k: REGISTRY.get_sample_value("openrec_rank_" + k, labels) or 0 for k in expected}

    before = read()
    for user, ids in [("source", []), ("source", ["hit", "miss", "hit"]), ("unknown", ["miss"])]:
        result = server.score(UserItems(user_id=user, target_type=target, candidate_ids=ids))
        assert result["data"] == {key: 0.0 for key in ids}
    after = read()
    assert {k: after[k] - before[k] for k in after} == expected
