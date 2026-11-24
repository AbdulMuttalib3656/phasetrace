from phasetrace.lifecycle import LifecycleEngine


def test_lifecycle_progression():
    engine = LifecycleEngine()
    assert engine.phase == "PLANNING"
    engine.observe(1, "tool_call", True)
    assert engine.phase == "EXECUTION"
    engine.observe(2, "test_run", False)
    assert engine.phase == "VERIFICATION"
    engine.observe(3, "test_run", False)
    assert engine.phase == "RECOVERY"
