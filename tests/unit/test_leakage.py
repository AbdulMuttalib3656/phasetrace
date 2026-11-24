from phasetrace.leakage import audit_features


def test_feature_leakage_scan_clean(store):
    store.add_features(
        "e",
        "1.0.0",
        {"recent_error_rate": 0.2},
        {"availability_step": 3, "target_derived": False, "controller_proximal": False},
    )
    assert audit_features(store) == []
