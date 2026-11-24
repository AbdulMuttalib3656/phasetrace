from phasetrace.config import experiment_group_key
from phasetrace.models import grouped_split


def test_grouped_split_no_group_overlap():
    rows = [
        {
            "task_id": f"g{i // 2}",
            "task_family": f"family{i // 4}",
            "values": {},
            "target": "recovery",
        }
        for i in range(20)
    ]
    assert experiment_group_key() == "task_id"
    tr, va, te = grouped_split(rows, seed=1)
    gs = lambda ix: {rows[i][experiment_group_key()] for i in ix}
    assert not (gs(tr) & gs(va) or gs(tr) & gs(te) or gs(va) & gs(te))
