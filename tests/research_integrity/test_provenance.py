import pytest

from phasetrace.experiments import _check_research_ready


def row(p="REAL_GROQ", g="g1", t="recovery"):
    return {"data_provenance": p, "group": g, "target": t}


def test_real_only_is_required():
    rows = [row(g=f"g{i}", t="recovery" if i % 2 else "escalation") for i in range(5)]
    _check_research_ready(rows)


def test_mock_rejected():
    rows = [row(g=f"g{i}", t="recovery" if i % 2 else "escalation") for i in range(4)] + [
        row("MOCK", "g4", "recovery")
    ]
    with pytest.raises(RuntimeError, match="REAL_GROQ"):
        _check_research_ready(rows)


def test_synthetic_rejected():
    rows = [row(g=f"g{i}", t="recovery" if i % 2 else "escalation") for i in range(4)] + [
        row("SYNTHETIC", "g4", "recovery")
    ]
    with pytest.raises(RuntimeError):
        _check_research_ready(rows)


def test_demo_rejected():
    rows = [row(g=f"g{i}", t="recovery" if i % 2 else "escalation") for i in range(4)] + [
        row("DEMO", "g4", "recovery")
    ]
    with pytest.raises(RuntimeError):
        _check_research_ready(rows)
