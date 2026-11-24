from phasetrace.analysis import classify_case


def test_failure_case_categories():
    assert (
        classify_case(0.8, 0.5, "recovery") == "recoverable_warning"
        and classify_case(0.8, 0.5, "escalation") == "true_early_warning"
    )
