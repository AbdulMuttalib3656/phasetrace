from phasetrace.leakage import audit_features


def test_future_feature_name_rejected(store):
    store.add_features(
        "e",
        "2.0",
        {"future_success": 1.0},
        {
            "availability_step": 2,
            "max_source_step": 2,
            "target_derived": False,
            "controller_proximal": False,
        },
    )
    assert audit_features(store)


def test_source_after_prediction_rejected(store):
    store.add_features(
        "e",
        "2.0",
        {"error_trend": 0.1},
        {
            "availability_step": 2,
            "max_source_step": 3,
            "target_derived": False,
            "controller_proximal": False,
        },
    )
    assert audit_features(store)
