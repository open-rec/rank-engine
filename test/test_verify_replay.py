import numpy as np
import pytest

from core.server.verify_replay import check_vectors, verify


def test_parity_checks_ids_finiteness_and_every_float32_value():
    expected = {"a": [1.0, 2.0]}
    assert check_vectors(expected, {"a": [1.0 + 1e-10, 2.0]}, "user") == 2
    for wrong in ({"b": [1.0, 2.0]}, {"a": [1, 3]}, {"a": [1]}):
        with pytest.raises(ValueError):
            check_vectors(expected, wrong, "user")
    with pytest.raises(ValueError):
        check_vectors({"i": [np.inf]}, {"i": [np.inf]}, "item")


def test_missing_bundle_stops_before_redis(tmp_path):
    with pytest.raises(ValueError, match="verified replay"):
        verify(tmp_path, tmp_path)
