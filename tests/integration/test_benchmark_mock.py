from phasetrace.benchmark import load_tasks


def test_task_registry_has_multiple_families():
    ts = load_tasks()
    assert len(ts) >= 5 and len({t.task_family for t in ts}) >= 3


def test_task_collection_request_is_not_a_task_definition_limit():
    import inspect

    from phasetrace.benchmark import collect

    assert "runs_per_task" in inspect.signature(collect).parameters
