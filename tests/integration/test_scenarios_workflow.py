import os, time
os.environ.setdefault('PHASETRACE_DB', '/tmp/phasetrace_workflow_test.sqlite3')
from fastapi.testclient import TestClient
from phasetrace.api import app

client = TestClient(app)

def wait_status(mid, target_statuses, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        d = client.get(f'/api/v1/missions/{mid}').json()
        if d['mission']['status'] in target_statuses:
            return d
        time.sleep(0.1)
    return d

def test_workflow_scenario_01_fix_failing_tests():
    # 1. Mission creation via free-form text
    r = client.post('/api/v1/missions', json={
        'mission_text': 'Fix failing tests in name normalization',
        'mode': 'demo',
        'policy': 'CHANGE_STRATEGY'
    })
    assert r.status_code == 200
    mid = r.json()['mission']['mission_id']
    assert r.json()['mission']['task_id'] == 'PYFIX-001'

    # 2. Execution start
    assert client.post(f'/api/v1/missions/{mid}/start').status_code == 200

    # 3. Wait for completed run
    d = wait_status(mid, {'completed', 'failed'})
    assert d['mission']['status'] == 'completed'

    # 4. Trajectory events
    events = d['events']
    assert any(e['event_type'] == 'test_failure' and not e['success'] for e in events)
    assert any(e['event_type'] == 'intervention_recommendation' for e in events)
    assert any(e['tool_name'] == 'write_file' for e in events)
    assert events[-1]['event_type'] == 'test_run' and bool(events[-1]['success']) is True

    # 5. Prediction and evidence
    preds = d['runtime_predictions']
    assert len(preds) >= 1
    p = preds[0]
    assert p['model_id'] == 'RUNTIME-HEURISTIC-1.0.0'
    assert 0.0 <= p['probability_escalation'] <= 1.0

    # 6. Interventions recorded
    ints = d['interventions']
    assert len(ints) >= 1
    assert ints[-1]['action'] == 'CHANGE_STRATEGY'
    assert ints[-1]['status'] == 'applied'

    # 7. Independent evaluation
    evals = d['evaluations']
    assert len(evals) >= 1
    assert evals[0]['success'] == 1
    assert evals[0]['final_status'] == 'success'

    # 8. Replay & summary endpoints
    assert client.get(f'/api/v1/missions/{mid}/trajectory').status_code == 200
    assert client.get(f'/api/v1/missions/{mid}/analysis').status_code == 200
    assert client.get(f'/api/v1/missions/{mid}/evaluation').status_code == 200

def test_workflow_scenario_02_debug_api_ask_user():
    # 1. Mission creation for API debug with ASK_USER policy
    r = client.post('/api/v1/missions', json={
        'task_id': 'API-001',
        'mode': 'demo',
        'policy': 'ASK_USER'
    })
    assert r.status_code == 200
    mid = r.json()['mission']['mission_id']

    # 2. Execution start
    client.post(f'/api/v1/missions/{mid}/start')

    # 3. Wait for pause in awaiting_user
    d = wait_status(mid, {'awaiting_user'})
    assert d['mission']['status'] == 'awaiting_user'

    # 4. User provides response/approval
    r_intervene = client.post(f'/api/v1/missions/{mid}/intervene', json={
        'action': 'ASK_USER',
        'approved': True,
        'user_input': 'Check mapping table for status codes'
    })
    assert r_intervene.status_code == 200

    # 5. Wait for resumption to complete
    d_final = wait_status(mid, {'completed', 'failed'})
    assert d_final['mission']['status'] == 'completed'
    assert d_final['evaluations'] and d_final['evaluations'][0]['success'] == 1

def test_workflow_scenario_03_deployment_stop():
    # 1. Mission creation for deployment config with STOP policy
    r = client.post('/api/v1/missions', json={
        'task_id': 'CONFIG-001',
        'mode': 'demo',
        'policy': 'STOP'
    })
    assert r.status_code == 200
    mid = r.json()['mission']['mission_id']

    # 2. Execution start
    client.post(f'/api/v1/missions/{mid}/start')

    # 3. Wait for terminal STOP state
    d = wait_status(mid, {'stopped'})
    assert d['mission']['status'] == 'stopped'
    ints = d['interventions']
    assert any(i['action'] == 'STOP' for i in ints)
