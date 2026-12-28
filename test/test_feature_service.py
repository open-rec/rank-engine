import numpy as np
import pandas as pd
import pytest

from service.feature_service import FeatureService


def fresh_service():
    # FeatureService is decorated as a singleton; reset only the mutable fields relevant here.
    service = FeatureService()
    service.namespaces = {
        name: service._empty_snapshot(name) for name in service.NAMESPACES
    }
    return service


def test_activate_swaps_complete_snapshot():
    service = fresh_service()
    value = {"users": {"u": np.array([1.])}, "items": {"i": np.array([2.])},
             "dim": 2, "feature_file": "space.json"}
    service.activate(value)
    assert service.get_user_feature_by_id("u").tolist() == [1.]
    assert service.get_item_feature_by_id("i").tolist() == [2.]
    stats = service.stats()["item"]
    assert stats.pop("snapshot_age_seconds") >= 0
    assert service.stats()["user"]["snapshot_age_seconds"] is None
    assert stats == {
        "users": 1, "candidates": 1, "dim": 2, "feature_file": "space.json"}


def test_item_and_user_namespaces_do_not_overwrite_each_other():
    service = fresh_service()
    service.activate({"users": {"u": np.array([1.])}, "items": {"i": np.array([2.])},
                      "dim": 2, "feature_file": "item.json", "target_type": "item"})
    service.activate({"users": {"u": np.array([3., 4.])},
                      "items": {"v": np.array([5., 6.])}, "dim": 4,
                      "feature_file": "user.json", "target_type": "user"})

    assert service.get_user_feature_by_id("u", namespace="item").tolist() == [1.]
    assert service.get_item_feature_by_id("i").tolist() == [2.]
    assert service.get_user_feature_by_id("u", namespace="user").tolist() == [3., 4.]
    assert service.get_candidate_user_feature_by_id("v").tolist() == [5., 6.]
    assert service.stats()["item"]["dim"] == 2
    assert service.stats()["user"]["dim"] == 4


def test_refresh_only_reloads_when_snapshot_is_stale(monkeypatch):
    service = fresh_service()
    calls = []
    monkeypatch.setattr(service, "load_all_features",
                        lambda feature_file=None, namespace=None: calls.append(namespace))
    monkeypatch.setattr("service.feature_service.time.monotonic", lambda: 100.)

    service.namespaces["user"]["loaded_at"] = 95.
    service.refresh_if_stale(10)
    assert calls == []

    service.namespaces["user"]["loaded_at"] = 80.
    service.refresh_if_stale(10, namespace="user")
    assert calls == ["user"]

    service.refresh_if_stale(0, namespace="user")
    assert calls == ["user"]


def test_merge_event_features_overlays_snapshot_without_recreating_entities():
    entities = pd.DataFrame([{"id": "u1", "country": "CN", "event_count": 1}])
    snapshots = {
        0: {"entityId": "u1", "features": {"event_count": 7, "event_click_count": 3}},
        1: {"entityId": "deleted", "features": {"event_count": 99}},
    }

    merged = fresh_service()._merge_event_features(entities, snapshots)

    assert merged.to_dict("records") == [{
        "id": "u1", "country": "CN", "event_count": 7, "event_click_count": 3,
    }]


def test_merge_rematerializes_time_dependent_features(monkeypatch):
    monkeypatch.setattr("service.feature_service.time.time", lambda: 200000.)
    entities = pd.DataFrame([{"id": "u1"}])
    snapshots = {0: {"entityId": "u1", "features": {
        "event_last_time": 100000, "event_recency_seconds": 0,
        "event_count_1d": 2, "event_count_7d": 2,
    }, "recentEventTimeCounts": {"100000": 1, "190000": 1}}}

    merged = fresh_service()._merge_event_features(entities, snapshots).iloc[0]

    assert merged.event_recency_seconds == 100000
    assert merged.event_count_1d == 1
    assert merged.event_count_7d == 2


def test_merge_ignores_realtime_snapshot_from_another_catalog():
    entities = pd.DataFrame([{"id": "u1", "country": "CN"}])
    snapshots = {0: {"entityId": "u1", "catalogVersion": 1,
                     "catalogSha256": "different", "features": {"event_count": 1}}}

    merged = fresh_service()._merge_event_features(entities, snapshots)

    assert merged.to_dict("records") == [{"id": "u1", "country": "CN"}]


def test_merge_ignores_stale_catalog_snapshot_for_deleted_entity():
    entities = pd.DataFrame([{"id": "u1"}])
    snapshots = {
        0: {"entityId": "deleted", "catalogVersion": 1,
            "catalogSha256": "different", "features": {"event_count": 99}},
        1: {"entityId": "u1", "features": {"event_count": 4}},
    }

    merged = fresh_service()._merge_event_features(entities, snapshots)

    assert merged.to_dict("records") == [{"id": "u1", "event_count": 4}]


def test_load_user_feature_reads_realtime_snapshot(monkeypatch):
    service = fresh_service()
    values = {
        "user:*": {0: {"id": "u1", "country": "CN"}},
        "feature:user:*": {0: {
            "entityId": "u1", "features": {"event_count": 4, "event_click_count": 2},
            "stringFeatures": {"preferred_categories": "books,music"},
        }},
    }
    monkeypatch.setattr(service, "_batch_load",
                        lambda pattern, batch_size=500: values[pattern])

    users = service.load_user_feature().users.set_index("id")

    assert users.loc["u1", "event_count"] == 4
    assert users.loc["u1", "event_click_count"] == 2
    assert users.loc["u1", "preferred_categories"] == "books,music"


def test_load_item_feature_materializes_content_for_online_encoding(monkeypatch):
    service = fresh_service()
    published = int(pd.Timestamp.now(tz="UTC").timestamp()) - 7200
    values = {
        "item:*": {0: {
            "id": "i1", "title": "Cold Start News", "category": "news",
            "subcategory": "local", "tags": "breaking", "pubTime": published,
        }},
        "feature:item:*": {},
    }
    monkeypatch.setattr(
        service, "_batch_load", lambda pattern, batch_size=500: values[pattern]
    )

    item_feature = service.load_item_feature()
    row = item_feature.items.iloc[0]

    assert row.pub_time == published
    assert 1.9 <= row.content_age_hours <= 2.1
    assert "content_age_hours" in item_feature.materialized_columns


def test_sessions_validate_catalog_and_refresh_recency(monkeypatch):
    from algorithm.feature.feature_catalog import FeatureCatalog
    catalog = FeatureCatalog.load()
    service = fresh_service()
    monkeypatch.setattr("service.feature_service.time.time", lambda: 200.)
    monkeypatch.setattr(service, "_batch_load", lambda *args, **kwargs: {
        0: {"entityId": "good", "catalogVersion": catalog.version,
            "catalogSha256": catalog.sha256, "features": {
                "event_count": 2, "event_last_time": 150, "event_recency_seconds": 0}},
        1: {"entityId": "bad", "catalogVersion": 1, "catalogSha256": "bad",
            "features": {"event_count": 100}},
    })
    rows = service._load_session_features().set_index("id")
    assert rows.loc["good", "event_recency_seconds"] == 50
    assert pd.isna(rows.loc["bad", "event_count"])


def test_sessions_accept_pinned_producer_catalog(monkeypatch):
    service = fresh_service()
    monkeypatch.setattr(service, "_batch_load", lambda *args, **kwargs: {
        0: {"entityId": "s", "catalogVersion": 17, "catalogSha256": "pinned",
            "features": {"event_count": 2}},
    })
    assert service._load_session_features().empty
    assert service._load_session_features((17, "pinned")).iloc[0].event_count == 2


def test_refresh_decays_short_windows_rates_and_commerce_means(monkeypatch):
    monkeypatch.setattr("service.feature_service.time.time", lambda: 200000.)
    features = {
        "event_expose_count_5m": 1, "event_value_sum_5m": 5,
        "event_expose_count_1h": 2, "event_value_sum_1h": 7,
        "event_count_1d": 3, "event_ctr_1d": 1,
        "event_click_price_mean_1d": 100, "event_click_price_mean_30d": 100,
        "event_buy_price_mean_1d": 90, "event_recent_to_long_click_price_ratio": 1,
    }
    stats = {
        "100000": {"count": 1, "count:click": 1, "value_sum": 2,
                   "price_count:click": 1, "price_sum:click": 100},
        "199000": {"count": 1, "count:expose": 1, "value_sum": 5},
        "199999": {"count": 1, "count:click": 1, "value_sum": 3,
                   "price_count:click": 1, "price_sum:click": 20},
    }
    rows = fresh_service()._merge_event_features(pd.DataFrame([{"id": "u"}]), {
        0: {"entityId": "u", "features": features, "recentEventStats": stats}})
    row = rows.iloc[0]
    assert row.event_expose_count_5m == 0
    assert row.event_value_sum_5m == 3
    assert row.event_expose_count_1h == 1
    assert row.event_value_sum_1h == 8
    assert row.event_count_1d == 2
    assert row.event_ctr_1d == 1
    assert row.event_click_price_mean_1d == 20
    assert row.event_click_price_mean_30d == 60
    assert row.event_buy_price_mean_1d == 0
    assert row.event_recent_to_long_click_price_ratio == pytest.approx(1 / 3)
    from algorithm.feature.event_feature import enrich_entity_features
    events = pd.DataFrame([
        {"user_id": "u", "item_id": "i", "scene": "s", "type": kind,
         "time": stamp, "value": value}
        for kind, stamp, value in (("click", 100000, 2), ("expose", 199000, 5),
                                   ("click", 199999, 3))
    ])
    offline = enrich_entity_features(pd.DataFrame([{"id": "u"}]), events,
                                     "user", 200000).iloc[0]
    for name in ("event_expose_count_5m", "event_value_sum_5m",
                 "event_expose_count_1h", "event_value_sum_1h",
                 "event_count_1d", "event_ctr_1d"):
        assert row[name] == pytest.approx(offline[name])


def test_empty_window_histogram_clears_old_values():
    features = {"event_expose_count_5m": 5, "event_ctr_7d": 2,
                "event_click_price_mean_1d": 80}
    fresh_service()._refresh_window_stats(features, {}, 100)
    assert all(value == 0 for value in features.values())


def test_replay_checks_snapshot_clock_and_freezes_recency(monkeypatch):
    from config import Config, replay_epoch

    monkeypatch.setenv("OPENREC_REPLAY_EPOCH_SECONDS", "1700000000000")
    with pytest.raises(ValueError):
        replay_epoch()
    monkeypatch.setattr(Config.SERVER, "REPLAY_EPOCH_SECONDS", 100)
    users = pd.DataFrame([{"id": "u"}])
    snapshot = {"entityId": "u", "asOfTime": 99,
                "features": {"event_recency_seconds": 0, "event_last_time": 70}}
    with pytest.raises(ValueError, match="cutoff"):
        fresh_service()._merge_event_features(users, {"u": snapshot})
    snapshot["asOfTime"] = 100
    result = fresh_service()._merge_event_features(users, {"u": snapshot})
    assert result.iloc[0].event_recency_seconds == 30


@pytest.mark.parametrize("family", ["lr", "fm", "lightgbm"])
@pytest.mark.parametrize("target", ["item", "user"])
def test_training_and_redis_event_vectors_match_at_replay_cutoff(
    tmp_path, monkeypatch, family, target
):
    from algorithm.feature.event_feature import enrich_entity_features
    from algorithm.feature.feature_space import FeatureSpace

    from config import Config

    clock = 1_700_000_000
    monkeypatch.setattr(Config.SERVER, "REPLAY_EPOCH_SECONDS", clock)
    events = pd.DataFrame([
        {"user_id": "u", "item_id": "i", "time": clock - age, "type": "click"}
        for age in (300, 70, -10)
    ])
    keys = ("event_count", "event_first_time", "event_last_time", "event_recency_seconds")
    selection = {"user": ["user." + k for k in keys], "candidate": [target + "." + k for k in keys]}
    data, frames = {}, {}
    for role, key in (("user", "u"), ("item", "i")):
        records = {0: {"id": key}, 1: {"id": "cold"}}
        data[role + ":*"] = records
        frames[role] = enrich_entity_features(pd.DataFrame(records.values()), events, role, clock)
        data["feature:" + role + ":*"] = {
            0: {"entityId": key, "asOfTime": clock, "features": {
                "event_count": "2", "event_first_time": str(clock - 300),
                "event_last_time": str(clock - 70), "event_recency_seconds": 0,
            }}
        }
    space = FeatureSpace.for_model(family, target, selection, relative_time=True).fit(frames["user"], frames[target])
    path = tmp_path / "rank.features.json"
    space.save(path)
    service = fresh_service()
    monkeypatch.setattr(service, "_batch_load", lambda pattern, batch_size: data[pattern])
    actual = service.prepare_all_features(path)
    expected = space.build_maps(frames["user"], frames[target])
    for role, vectors in zip(("users", "items"), expected):
        assert actual[role].keys() == vectors.keys()
        for key, vector in vectors.items():
            np.testing.assert_array_equal(actual[role][key], vector)
        assert actual[role]["cold"][2] == 1


def test_stream_replay_ages_only_complete_past_buckets(monkeypatch):
    from config import Config

    monkeypatch.setattr(Config.SERVER, "REPLAY_EPOCH_SECONDS", 1000)
    monkeypatch.setattr(Config.SERVER, "REPLAY_STREAM_SNAPSHOTS", True)
    entities = pd.DataFrame([{"id": "u"}])
    snapshot = {"entityId": "u", "asOfTime": 500, "sourceWatermark": 500,
                "features": {"event_recency_seconds": 0, "event_last_time": 500,
                             "event_expose_count_5m": 1},
                "recentEventTimeCounts": {"500": 1},
                "recentEventStats": {"500": {"count:expose": 1}}}

    def merge(**changes):
        return fresh_service()._merge_event_features(entities, {"u": dict(snapshot, **changes)})

    assert merge().iloc[0].event_expose_count_5m == 0
    assert merge().iloc[0].event_recency_seconds == 500
    for changes in (dict(asOfTime=1000), dict(sourceWatermark=0),
                    dict(recentEventStats={}), dict(recentEventTimeCounts={"1001": 1})):
        with pytest.raises(ValueError, match="cutoff"):
            merge(**changes)


def test_freshness_batch_uses_full_request_and_ignores_supplied_fields():
    from types import SimpleNamespace

    from algorithm.feature.context_feature import candidate_freshness
    from algorithm.feature.feature_catalog import FRESHNESS_FEATURES
    from algorithm.feature.feature_space import FeatureSpace

    from inference.batch import prepare_batch
    from proto import UserItems

    users = pd.DataFrame({"id": ["u", "v"], "event_count": [1, 2]})
    items = pd.DataFrame({"id": ["a", "b"], "event_count": [5, 2]})
    selection = {"user": ["user.event_count"], "candidate": ["item.event_count"],
                 "context": list(FRESHNESS_FEATURES)}
    space = FeatureSpace.for_model("lightgbm", "item", selection)
    offline = candidate_freshness([0, 0, 0], [100000] * 3, [1, None, 99999])
    space.fit(users, items, contexts=offline)
    user_map, item_map = space.build_maps(users, items)
    runtime = SimpleNamespace(info={}, dim=space.dim, snapshot={
        "users": user_map, "items": item_map, "space": space,
        "publication_times": {"a": "1", "b": "99999"}})
    request = UserItems(user_id="u", item_ids=["a", "missing", "b"],
                        context={"request_time": 100000},
                        candidate_contexts={"a": {"freshness_rank_ratio": 99}})
    batch = prepare_batch(request, runtime, None)
    expected = space.transform_candidates(users.iloc[[0, 0]], items, contexts=offline.iloc[[0, 2]])
    np.testing.assert_array_equal(batch.matrix(), expected.astype(np.float32))
    assert batch.missing_scores == {"missing": 0.0}


def test_full_scan_reads_bounded_batches_and_checks_nil(monkeypatch):
    from unittest.mock import Mock

    redis = Mock()
    redis.scan_iter.return_value = iter([b"item:a", b"item:b", b"item:c"])
    redis.mget_values.side_effect = [[b'{"id":"a"}', b'{"id":"b"}'], [None]]
    redis.batch_get_values.return_value = [None]  # deleted between SCAN and read
    monkeypatch.setattr("service.feature_service.get_redis_client", lambda: redis)
    rows = fresh_service()._batch_load("item:*", batch_size=2)
    assert list(rows.values()) == [{"id": "a"}, {"id": "b"}]
    assert [call.args[0] for call in redis.mget_values.call_args_list] == [
        ["item:a", "item:b"], ["item:c"]]
    redis.batch_get_values.assert_called_once_with(["item:c"])


def test_full_scan_rejects_non_string_key(monkeypatch):
    from unittest.mock import Mock

    redis = Mock()
    redis.scan_iter.return_value = iter([b"item:bad"])
    redis.mget_values.return_value = [None]
    redis.batch_get_values.side_effect = RuntimeError("WRONGTYPE")
    monkeypatch.setattr("service.feature_service.get_redis_client", lambda: redis)
    with pytest.raises(RuntimeError, match="WRONGTYPE"):
        fresh_service()._batch_load("item:*")
