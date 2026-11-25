'use strict';

/* PHASETRACE mission-control UI. Every value rendered here comes from the backend API. */

// ------------------------------------------------------------------ helpers
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const esc=(v)=>String(v ?? '').replace(/[&<>'"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[c]));
const prettyState = (s) => String(s || 'unknown').replaceAll('_', ' ').toUpperCase();
const pct = (p) => `${Math.round(Number(p) * 100)}%`;
const isProbability = (p) => Number.isFinite(Number(p)) && Number(p) >= 0 && Number(p) <= 1;
const formatTime = (ts) => {
  if (!ts) return 'time unavailable';
  const d = new Date(ts);
  return Number.isNaN(d.getTime()) ? String(ts) : d.toLocaleString([], { dateStyle: 'medium', timeStyle: 'medium' });
};

const TERMINAL = new Set(['completed', 'failed', 'stopped', 'interrupted']);
const PAGE_SIZE = 25;
const POLICY_HELP = {
  CHANGE_STRATEGY: 'On an abnormal event the agent is told to use a materially different strategy.',
  CONTINUE: 'On an abnormal event the agent continues, with a reminder to verify.',
  ASK_USER: 'On an abnormal event the mission pauses until you respond in Mission chat.',
  STOP: 'On an abnormal event the mission stops safely and is evaluated as-is.',
};

const state = {
  current: null,
  lastDetail: null,
  poll: null,
  busy: false,
  health: null,
  tasks: [],
  historyOffset: 0,
};

// ------------------------------------------------------------------ API + auth
const auth = {
  get key() { return sessionStorage.getItem('phasetrace-key') || ''; },
  set key(v) { v ? sessionStorage.setItem('phasetrace-key', v) : sessionStorage.removeItem('phasetrace-key'); },
};

class ApiError extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

async function api(path, opt = {}) {
  const headers = { 'Content-Type': 'application/json', ...(opt.headers || {}) };
  if (auth.key) headers.Authorization = `Bearer ${auth.key}`;
  const r = await fetch(path, { ...opt, headers });
  if (r.status === 401) {
    promptForKey('The server rejected the request. Enter a valid access key.');
    throw new ApiError('Authentication required', 401);
  }
  if (!r.ok) {
    let message;
    try { message = (await r.json()).detail; } catch { message = r.statusText; }
    throw new ApiError(typeof message === 'string' ? message : JSON.stringify(message || r.statusText), r.status);
  }
  return r.status === 204 ? null : r.json();
}

function promptForKey(message) {
  const dialog = $('#auth-dialog');
  $('#auth-error').textContent = message || '';
  if (!dialog.open) dialog.showModal();
}

$('#auth-form').addEventListener('submit', async (e) => {
  const submitter = e.submitter?.value;
  if (submitter !== 'save') return;
  e.preventDefault();
  auth.key = $('#auth-key').value.trim();
  $('#auth-dialog').close();
  await boot();
});
$('#auth-button').addEventListener('click', () => promptForKey(''));

// ------------------------------------------------------------------ chrome
function toast(s) {
  const t = $('#toast');
  t.textContent = s;
  t.classList.add('show');
  clearTimeout(t._timer);
  t._timer = setTimeout(() => t.classList.remove('show'), 3600);
}
function showError(e) { if (e?.status !== 401) toast(e?.message || 'Request failed'); }

function setRuntime(label, ok = true) {
  $('#runtime').innerHTML = `<i></i><span>${esc(label)}</span>`;
  $('#runtime').classList.toggle('bad', !ok);
}

function view(id) {
  const target = $('#' + id);
  if (!target) return;
  $$('.view').forEach((x) => x.classList.toggle('active', x === target));
  $$('.side-nav [data-view]').forEach((x) => x.classList.toggle('active', x.dataset.view === id));
  if (id !== 'live' && id !== 'results') stopPolling();
  if (id === 'home') loadMissions(true).catch(showError);
  if (id === 'reliability') loadReliability().catch(showError);
  if (id === 'research') loadResearch().catch(showError);
  if (id === 'trajectories') refreshTrajectorySelect().catch(showError);
  if (id === 'live' && state.current) watchMission(state.current).catch(showError);
  window.scrollTo({ top: 0 });
}
$$('[data-view]').forEach((b) => b.addEventListener('click', (e) => { e.preventDefault(); view(b.dataset.view); }));

// ------------------------------------------------------------------ mission form
function selectedTask() { return state.tasks.find((t) => t.task_id === $('#mission-task').value); }

function updateFormNotes() {
  const task = selectedTask();
  $('#task-note').textContent = task
    ? `${task.task_id} · ${task.task_family} · ${task.difficulty}: ${task.description}`
    : 'Only supported benchmark task environments can run. Free-form objectives are matched to one when possible.';
  const live = state.health?.live;
  const liveSelected = $('#provider-mode').value === 'live';
  $('#mode-note').textContent = liveSelected
    ? (live?.available ? `Live: ${live.model} decides every action; code runs in the ${state.health.executor} sandbox.` : `Live mode unavailable: ${live?.reason || 'unknown'}`)
    : 'Reference run: a deterministic agent executes real tools on a fresh workspace (labelled DEMO, never research evidence).';
  $('#mode-note').classList.toggle('form-error', liveSelected && !live?.available);
  $('#policy-note').textContent = POLICY_HELP[$('#policy').value] || '';
  $('#threshold-value').textContent = Number($('#threshold').value).toFixed(2);
}
['#mission-task', '#provider-mode', '#policy', '#threshold'].forEach((s) => $(s).addEventListener('input', updateFormNotes));

async function startMission(taskId, taskText, mode, policy) {
  if (state.busy) return;
  state.busy = true;
  $('#start-mission').disabled = true;
  $('#mission-error').textContent = '';
  try {
    if (!taskText && !taskId) throw Error('Provide a mission objective or select a supported task.');
    const payload = { mode, policy, confidence_threshold: Number($('#threshold').value) };
    if (taskId) payload.task_id = taskId;
    if (taskText) payload.mission_text = taskText;
    const created = await api('/api/v1/missions', { method: 'POST', body: JSON.stringify(payload) });
    const id = created.mission?.mission_id;
    if (!id) throw Error('Backend did not return a mission identifier.');
    await api('/api/v1/missions/'+encodeURIComponent(id)+'/start', { method: 'POST' });
    toast(`Mission started on ${created.mission.task_id}.`);
    await openMission(id);
  } catch (e) {
    $('#mission-error').textContent = e.message;
    showError(e);
  } finally {
    state.busy = false;
    $('#start-mission').disabled = false;
  }
}

$('#mission-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const text = $('#mission-prompt').value.trim();
  const task = $('#mission-task').value;
  if (!text && !task) { $('#mission-error').textContent = 'Describe the mission or select a task before starting.'; return; }
  startMission(task || null, text || null, $('#provider-mode').value, $('#policy').value);
});

$$('[data-demo]').forEach((b) => b.addEventListener('click', () => {
  const task = b.dataset.demo;
  $('#mission-task').value = task;
  $('#mission-prompt').value = '';
  $('#provider-mode').value = 'demo';
  $('#policy').value = b.dataset.policy;
  updateFormNotes();
  startMission(task, null, 'demo', b.dataset.policy);
}));

// ------------------------------------------------------------------ history
function missionRow(m) {
  const deletable = TERMINAL.has(m.status) || m.status === 'created';
  return `<div class="mission-row" data-status="${esc(m.status)}">
    <button class="row-open" data-mission="${esc(m.mission_id)}">
      <span><strong>${esc(m.task_id)}</strong><small>${esc(m.mode)} · policy ${esc(m.policy)} · ${esc(m.mission_id.slice(0, 8))}</small></span>
      <span class="row-status">${esc(prettyState(m.status))}</span>
      <small>${esc(formatTime(m.created_at))}</small>
    </button>
    ${deletable ? `<button class="row-delete" data-delete="${esc(m.mission_id)}" aria-label="Delete mission ${esc(m.mission_id.slice(0, 8))}" title="Delete">✕</button>` : ''}
  </div>`;
}

async function loadMissions(reset = false) {
  if (reset) state.historyOffset = 0;
  const status = $('#history-filter').value;
  const query = new URLSearchParams({ limit: PAGE_SIZE, offset: state.historyOffset });
  if (status) query.set('status', status);
  const ms = await api('/api/v1/missions?' + query);
  const list = $('#missions');
  if (reset) list.innerHTML = '';
  if (!ms.length && state.historyOffset === 0) {
    list.innerHTML = '<div class="empty">No missions have been recorded yet. Start a mission to create real execution evidence.</div>';
  } else {
    list.insertAdjacentHTML('beforeend', ms.map(missionRow).join(''));
  }
  state.historyOffset += ms.length;
  $('#mission-count').textContent = `${state.historyOffset} shown`;
  $('#load-more').classList.toggle('hidden', ms.length < PAGE_SIZE);
}

$('#missions').addEventListener('click', async (e) => {
  const open = e.target.closest('[data-mission]');
  const del = e.target.closest('[data-delete]');
  if (open) openMission(open.dataset.mission).catch(showError);
  if (del && confirm('Delete this mission and all of its recorded evidence?')) {
    try {
      await api('/api/v1/missions/' + encodeURIComponent(del.dataset.delete), { method: 'DELETE' });
      toast('Mission deleted.');
      await loadMissions(true);
    } catch (err) { showError(err); }
  }
});
$('#history-filter').addEventListener('change', () => loadMissions(true).catch(showError));
$('#load-more').addEventListener('click', () => loadMissions(false).catch(showError));

// ------------------------------------------------------------------ trajectory rendering
function parseObservation(raw) {
  if (!raw) return null;
  try { return JSON.parse(raw); } catch { return null; }
}

function eventSummary(e) {
  const obs = parseObservation(e.observation);
  if (obs && typeof obs === 'object') {
    if (Array.isArray(obs.files)) return `${obs.files.length} file(s): ${obs.files.slice(0, 6).join(', ')}`;
    if (typeof obs.content === 'string') return `Read ${obs.content.split('\n').length} line(s)`;
    if (obs.written) return `Wrote ${obs.written}`;
    if (obs.error) return obs.error;
    if ('returncode' in obs) {
      const lines = `${obs.stdout || ''}\n${obs.stderr || ''}`.trim().split('\n').filter(Boolean);
      return `exit ${obs.returncode} · ${lines.at(-1) || 'no output'}`;
    }
  }
  return e.observation || e.agent_action || e.tool_name || e.error_code || 'Recorded trajectory event';
}

function eventDetail(e) {
  const obs = parseObservation(e.observation);
  let body = '';
  if (obs && typeof obs === 'object') {
    body = obs.content ?? [obs.stdout, obs.stderr].filter(Boolean).join('\n') ?? '';
    if (!body) body = JSON.stringify(obs, null, 2);
  } else if (e.observation && e.observation.length > 160) {
    body = e.observation;
  }
  let rationale = '';
  try { rationale = JSON.parse(e.state_context || '{}').rationale || ''; } catch { /* ignore */ }
  if (!body && !rationale) return '';
  return `<details><summary>Details</summary>${rationale ? `<p class="rationale">Rationale: ${esc(rationale)}</p>` : ''}${body ? `<pre>${esc(body)}</pre>` : ''}</details>`;
}

function renderEvents(events) {
  if (!events?.length) return '<div class="empty">No trajectory events recorded yet.</div>';
  return events.map((e, i) => {
    const good = e.success === true || e.success === 1;
    const fail = e.success === false || e.success === 0;
    const special = e.event_type === 'intervention_recommendation' ? ' intervene' : '';
    return `<div class="event ${fail ? 'fail' : good ? 'good' : ''}${special}">
      <span class="step">${esc(e.step_index ?? i)}</span>
      <span class="kind">${esc(prettyState(e.event_type || 'event'))}<span class="event-meta">${e.tool_name ? `${esc(e.tool_name)} · ` : ''}${esc(e.phase || 'phase n/a')}</span></span>
      <span class="detail">${esc(eventSummary(e))}${e.error_code ? `<span class="event-meta">Error: ${esc(e.error_code)}</span>` : ''}${eventDetail(e)}</span>
      <span class="result-mark">${good ? 'OK' : fail ? 'FAIL' : '—'}</span>
    </div>`;
  }).join('');
}

function predictorLabel(modelId) {
  const id = modelId || 'predictor not identified';
  return id.includes('HEURISTIC') ? `${id} (HEURISTIC — NOT A TRAINED ML MODEL)` : id;
}

const ABNORMAL_TYPES = new Set(['test_failure', 'tool_error', 'verification_failure', 'invalid_action', 'unexpected_environment']);
const hadAbnormal = (d) => (d?.events || []).some((e) => ABNORMAL_TYPES.has(e.event_type));

function renderPrediction(p, d) {
  if (!p) {
    const clean = d && TERMINAL.has(d.mission?.status) && !hadAbnormal(d);
    $('#prediction').textContent = clean
      ? 'No abnormal event occurred, so no reliability assessment was needed.'
      : 'No assessment yet. One is made as soon as an abnormal event (failing tests, tool error) is observed.';
    $('#signals').innerHTML = '';
    return;
  }
  const raw = Number(p.probability_escalation);
  $('#prediction').innerHTML = `<div class="muted micro">PREDICTION · ${esc(predictorLabel(p.model_id))}</div>
    <div class="prediction">
      <div class="big">${esc(prettyState(p.predicted_outcome || 'unavailable'))}</div>
      ${isProbability(raw)
        ? `<div class="risk" role="meter" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(raw * 100)}" aria-label="Escalation probability"><span style="width:${raw * 100}%"></span><i style="left:${Number(p.threshold) * 100}%" title="threshold"></i></div><div>${pct(raw)} escalation probability · threshold ${Number(p.threshold).toFixed(2)}</div>`
        : '<div class="small-copy">Probability unavailable from this predictor.</div>'}
      <small class="small-copy">Prediction step: ${esc(p.step_index)} · horizon ${esc(p.prediction_horizon_steps ?? 'n/a')} steps<br>Feature version: ${esc(p.feature_version || 'not recorded')}<br>${esc(formatTime(p.prediction_timestamp || p.created_at))}</small>
    </div>`;
  let ev = {};
  try { ev = JSON.parse(p.evidence_json || p.reason_json || '{}'); } catch { /* ignore */ }
  const s = ev.signals || {};
  $('#signals').innerHTML = Object.keys(s).length
    ? Object.entries(s).map(([k, v]) => `<div class="signal"><span>${esc(k.replaceAll('_', ' '))}</span><b>${typeof v === 'number' && Number.isFinite(v) ? esc(v.toFixed(3)) : esc(v ?? '—')}</b></div>`).join('')
    : '<div class="empty">No evidence signals were stored with this prediction.</div>';
}

function renderLive(d) {
  state.lastDetail = d;
  const m = d.mission;
  const status = m.status || 'unknown';
  $('#nav-live').disabled = false;
  $('#live-title').textContent = `${m.task_id} · ${m.mission_id.slice(0, 8)}`;
  $('#live-sub').textContent = `${String(m.mode || 'unknown').toUpperCase()} · policy ${m.policy} · ${d.task?.description || 'external agent session'}`;
  $('#live-status').dataset.state = status;
  $('#live-status').innerHTML = `<i></i><span>${esc(prettyState(status))}</span>`;
  $('#provenance').textContent = m.mode === 'demo' ? 'DEMO / CONTROLLED' : m.mode === 'live' ? `LIVE · ${d.config?.provider_model || 'GROQ'}` : 'EXTERNAL / OBSERVED';

  const alert = $('#mission-alert');
  const error = d.config?.error;
  if (error) { alert.textContent = `Mission error: ${error}`; alert.classList.remove('hidden'); }
  else if (status === 'awaiting_user') { alert.textContent = 'The mission is paused and waiting for your decision. Reply in Mission chat to resume.'; alert.classList.remove('hidden'); }
  else alert.classList.add('hidden');

  const phases = ['PLANNING', 'EXECUTION', 'VERIFICATION', 'RECOVERY', 'COMPLETION'];
  const visited = new Set((d.events || []).map((e) => e.phase));
  const last = d.events?.at(-1)?.phase;
  $('#lifecycle').innerHTML = phases.map((p) => `<div class="phase ${p === last ? 'current' : visited.has(p) ? 'visited' : ''}">${esc(p)}${p === last ? ' ←' : ''}</div>`).join('');

  const activity = $('#activity');
  const atBottom = activity.scrollHeight - activity.scrollTop - activity.clientHeight < 40;
  activity.innerHTML = renderEvents(d.events);
  if (atBottom) activity.scrollTop = activity.scrollHeight;

  renderPrediction(d.runtime_predictions?.at(-1) || d.predictions?.at(-1), d);
  const ints = d.interventions || [];
  if (ints.length) {
    const i = ints.at(-1);
    $('#intervention').classList.remove('hidden');
    $('#intervention').textContent = `${prettyState(i.status)} · ${prettyState(i.action)}${i.reason ? ' · ' + i.reason : ''}`;
  } else {
    $('#intervention').classList.add('hidden');
  }
  const controllable = (status === 'running' || status === 'awaiting_user') && m.mode !== 'adapter';
  $('#intervention-controls').classList.toggle('hidden', !controllable);
  $('#stop-mission').disabled = TERMINAL.has(status) || m.mode === 'adapter';
  const awaiting = status === 'awaiting_user';
  $('#user-response').disabled = !awaiting;
  $('#user-response-form button').disabled = !awaiting;
  $('#response-note').textContent = awaiting
    ? 'Mission is waiting for your decision. Enter your response and submit to resume.'
    : TERMINAL.has(status) ? 'This mission is no longer running.' : '';
}

function stopPolling() { if (state.poll) { clearInterval(state.poll); state.poll = null; } }

async function watchMission(id) {
  stopPolling();
  const d = await api('/api/v1/missions/' + encodeURIComponent(id));
  renderLive(d);
  if (TERMINAL.has(d.mission.status)) return d;
  state.poll = setInterval(async () => {
    try {
      const x = await api('/api/v1/missions/' + encodeURIComponent(id));
      renderLive(x);
      if (TERMINAL.has(x.mission.status)) {
        stopPolling();
        toast(`Mission ${prettyState(x.mission.status)}.`);
      }
    } catch (e) {
      stopPolling();
      toast('Live update failed: ' + e.message);
    }
  }, 1000);
  return d;
}

async function openMission(id) {
  state.current = id;
  view('live');
}

// ------------------------------------------------------------------ live controls
async function intervene(action, body = {}) {
  if (!state.current) return;
  try {
    const d = await api('/api/v1/missions/' + encodeURIComponent(state.current) + '/intervene', {
      method: 'POST', body: JSON.stringify({ action, ...body }),
    });
    renderLive(d);
    toast(`Intervention recorded: ${prettyState(action)}`);
    if (!state.poll && !TERMINAL.has(d.mission.status)) watchMission(state.current);
  } catch (e) { showError(e); }
}

$$('[data-action]').forEach((b) => b.addEventListener('click', () => {
  const action = b.dataset.action;
  const awaiting = state.lastDetail?.mission?.status === 'awaiting_user';
  intervene(action, { approved: action !== 'ASK_USER' || awaiting, user_input: $('#user-response').value.trim() || null });
}));

$('#stop-mission').addEventListener('click', async () => {
  if (!state.current || !confirm('Stop this mission? It will be evaluated in its current state.')) return;
  try {
    const d = await api('/api/v1/missions/' + encodeURIComponent(state.current) + '/stop', { method: 'POST' });
    renderLive(d);
    toast('Stop requested through the mission controller.');
  } catch (e) { showError(e); }
});

$('#export-mission').addEventListener('click', async () => {
  if (!state.current) return;
  try {
    const headers = auth.key ? { Authorization: `Bearer ${auth.key}` } : {};
    const r = await fetch('/api/v1/missions/' + encodeURIComponent(state.current) + '/export', { headers });
    if (!r.ok) throw new ApiError(`Export failed (${r.status})`, r.status);
    const url = URL.createObjectURL(await r.blob());
    const a = Object.assign(document.createElement('a'), { href: url, download: `phasetrace-${state.current}.json` });
    a.click();
    URL.revokeObjectURL(url);
  } catch (e) { showError(e); }
});

$('#user-response-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const answer = $('#user-response').value.trim();
  if (!answer) { $('#response-note').textContent = 'Enter a response first.'; return; }
  await intervene('ASK_USER', { approved: true, user_input: answer });
  $('#user-response').value = '';
  $('#response-note').textContent = state.lastDetail?.mission?.mode === 'live'
    ? 'Response sent to the live agent as operator guidance.'
    : 'Reference runs are deterministic; your response resumes the mission but does not change its scripted actions.';
});

$('#show-result').addEventListener('click', () => { if (state.lastDetail) renderResult(state.lastDetail); else view('results'); });

// ------------------------------------------------------------------ result + replay
function outcomeLabel(d) {
  const e = d.evaluations?.[0];
  const ep = d.episodes?.at(-1);
  if (ep) return ep.target === 'unresolved' ? 'UNRESOLVED (CENSORED)' : ep.target.toUpperCase();
  if (e) return e.success ? 'VERIFIED SUCCESS' : 'NOT VERIFIED';
  return 'PENDING / NOT EVALUATED';
}

function renderResult(d) {
  if (!d) return;
  view('results');
  const p = d.runtime_predictions?.at(-1) || d.predictions?.at(-1);
  const e = d.evaluations?.[0];
  const noAssessment = !p && e && !hadAbnormal(d);
  const relation = p && e
    ? ((String(p.predicted_outcome).toLowerCase() === 'recovery') === Boolean(e.success) ? 'Agreement by stored labels' : 'Labels differ')
    : noAssessment ? 'No assessment needed' : 'Insufficient data';
  $('#result-card').innerHTML = `
    <div class="metric"><span class="kicker">PHASETRACE PREDICTION</span><strong>${p ? esc(prettyState(p.predicted_outcome)) : noAssessment ? 'NOT NEEDED' : 'UNAVAILABLE'}</strong>
      <small>${p && isProbability(p.probability_escalation) ? `${pct(p.probability_escalation)} escalation probability<br>${esc(predictorLabel(p.model_id))}` : noAssessment ? 'The agent never hit an abnormal event, so no escalation risk was assessed.' : 'No prediction recorded'}</small></div>
    <div class="metric"><span class="kicker">INDEPENDENT EVALUATION</span><strong>${esc(outcomeLabel(d))}</strong>
      <small>${e ? `${esc(e.final_status)} · hidden tests passed ${esc(e.tests_passed)}, failed ${esc(e.tests_failed)}${e.failure_reason ? `<br><span class="reason">${esc(String(e.failure_reason).slice(0, 220))}</span>` : ''}` : 'No evaluator result is recorded.'}</small></div>
    <div class="metric"><span class="kicker">COMPARISON</span><strong>${esc(relation)}</strong>
      <small>Temporal order alone does not establish that an intervention caused an outcome.</small>
      <button class="button-outline" id="result-replay" style="margin-top:14px" type="button">Replay trajectory</button></div>`;
  $('#result-replay').addEventListener('click', async () => {
    view('trajectories');
    await refreshTrajectorySelect();
    $('#trajectory-select').value = d.mission.mission_id;
    renderReplay(d);
  });
}

function renderReplay(d) {
  const preds = d.runtime_predictions?.length ? d.runtime_predictions : d.predictions || [];
  const ints = d.interventions || [];
  const e = d.evaluations?.[0];
  $('#replay').innerHTML = `
    <div class="panel-title">${esc(d.mission.task_id)} · ${esc(prettyState(d.mission.status))} · ${esc(d.mission.mode || 'unknown provenance')}</div>
    ${renderEvents(d.events)}
    <div class="panel-rule"></div><div class="panel-title">PREDICTIONS</div>
    ${preds.length ? preds.map((p) => `<div class="event"><span class="step">${esc(p.step_index ?? '—')}</span><span class="kind">${esc(predictorLabel(p.model_id))}</span><span class="detail">${esc(prettyState(p.predicted_outcome))}<span class="event-meta">${esc(formatTime(p.prediction_timestamp || p.created_at))} · ${esc(p.prediction_horizon_steps ?? 'n/a')} step horizon</span></span><span class="result-mark">${isProbability(p.probability_escalation) ? pct(p.probability_escalation) : '—'}</span></div>`).join('') : '<p class="small-copy">Insufficient prediction data.</p>'}
    <div class="panel-rule"></div><div class="panel-title">INTERVENTIONS</div>
    ${ints.length ? ints.map((x) => `<div class="event"><span class="step">·</span><span class="kind">${esc(prettyState(x.action))}</span><span class="detail">${esc(x.reason || 'No reason recorded')}<span class="event-meta">${esc(formatTime(x.created_at))}</span></span><span class="result-mark">${esc(prettyState(x.status))}</span></div>`).join('') : '<p class="small-copy">No interventions recorded.</p>'}
    <div class="panel-rule"></div><div class="panel-title">INDEPENDENT EVALUATION &amp; TARGET</div>
    <p><strong>Outcome target:</strong> ${esc(outcomeLabel(d))}</p>
    <p class="small-copy">${e ? `Evaluator status: ${esc(e.final_status)} · hidden tests passed ${esc(e.tests_passed)}, failed ${esc(e.tests_failed)}` : 'No evaluator result recorded.'}</p>`;
}

async function refreshTrajectorySelect() {
  const ms = await api('/api/v1/missions?limit=200');
  const sel = $('#trajectory-select');
  const keep = sel.value;
  sel.innerHTML = '<option value="">Select a mission</option>' + ms.map((m) => `<option value="${esc(m.mission_id)}">${esc(m.task_id)} · ${esc(prettyState(m.status))} · ${esc(formatTime(m.created_at))}</option>`).join('');
  sel.value = keep;
}

$('#trajectory-select').addEventListener('change', async (e) => {
  if (!e.target.value) return;
  try {
    const d = await api('/api/v1/missions/' + encodeURIComponent(e.target.value));
    state.current = e.target.value;
    state.lastDetail = d;
    renderReplay(d);
  } catch (err) { showError(err); }
});

// ------------------------------------------------------------------ reliability
function metric(label, value, note = '') {
  return `<div class="metric"><span class="kicker">${esc(label)}</span><strong>${value === null || value === undefined ? '—' : esc(value)}</strong>${note ? `<small>${esc(note)}</small>` : ''}</div>`;
}

function bars(entries) {
  const max = Math.max(1, ...entries.map(([, v]) => v));
  return entries.length
    ? entries.map(([k, v]) => `<div class="bar-row"><span>${esc(prettyState(k))}</span><div class="bar"><i style="width:${(v / max) * 100}%"></i></div><b>${esc(v)}</b></div>`).join('')
    : '<div class="empty">Insufficient data — no missions recorded.</div>';
}

async function loadReliability() {
  const s = await api('/api/v1/reliability/summary');
  const successRate = s.evaluated ? `${Math.round((s.evaluation_success / s.evaluated) * 100)}% verified` : 'no evaluations yet';
  $('#reliability-summary').innerHTML = [
    metric('Missions', s.missions),
    metric('Evaluated', s.evaluated, successRate),
    metric('Recovery episodes', s.recovery),
    metric('Escalation episodes', s.escalation),
    metric('Unresolved (censored)', s.unresolved),
  ].join('');
  const a = s.prediction_agreement || {};
  $('#agreement').innerHTML = a.labelled
    ? `<div class="agreement">${metric('Labelled predictions', a.labelled)}${metric('Agree', a.agree, `${Math.round((a.agree / a.labelled) * 100)}%`)}${metric('Brier score', Number(a.brier).toFixed(3), 'lower is better')}</div>`
    : '<div class="empty">Insufficient data — no prediction has an evaluator-confirmed recovery or escalation target yet.</div>';
  $('#status-breakdown').innerHTML = bars(Object.entries(s.by_status || {}).sort((x, y) => y[1] - x[1]));
  const f = await api('/api/v1/failures');
  $('#failures').innerHTML = f.length
    ? f.map((x) => `<div class="event"><span class="step">${esc(x.prediction_step ?? '—')}</span><span class="kind">${esc(x.task_id || '')}<span class="event-meta">${esc(x.model_id || 'predictor')}</span></span><span class="detail">Predicted ${esc(prettyState(x.predicted_outcome))} (${isProbability(x.probability_escalation) ? pct(x.probability_escalation) : '—'})<span class="event-meta">Observed target: ${esc(x.target || 'unresolved')}</span></span><button class="text-button" data-open="${esc(x.mission_id)}" type="button">Open →</button></div>`).join('')
    : '<div class="empty">Insufficient data — no stored prediction disagrees with an evaluator-confirmed target.</div>';
}
$('#failures').addEventListener('click', (e) => { const b = e.target.closest('[data-open]'); if (b) openMission(b.dataset.open); });
$('#refresh-reliability').addEventListener('click', () => loadReliability().catch(showError));

// ------------------------------------------------------------------ research
function gate(label, have, need) {
  const ratio = need ? Math.min(1, have / need) : 1;
  return `<div class="gate ${have >= need ? 'met' : ''}"><div class="gate-head"><span>${esc(label)}</span><b>${esc(have)} / ${esc(need)}</b></div><div class="bar"><i style="width:${ratio * 100}%"></i></div></div>`;
}

async function loadResearch() {
  const r = await api('/api/v1/research/status');
  const c = r.counts, q = r.requirements, s = r.sufficiency;
  const provenance = Object.entries(c.provenance || {}).map(([k, v]) => `${k}: ${v}`).join(' · ') || 'no runs recorded';
  $('#research-gates').innerHTML = `
    <p class="small-copy">All runs by provenance — ${esc(provenance)}</p>
    ${gate('REAL_GROQ task groups', c.task_groups, q.task_groups)}
    ${gate('Min. executions per task', s.min_runs_per_task, q.executions_per_task)}
    ${gate('Recovery episodes', c.recovery, q.recovery_episodes)}
    ${gate('Escalation episodes', c.escalation, q.escalation_episodes)}
    ${gate('Task groups with recovery', c.recovery_groups, q.recovery_task_groups)}
    ${gate('Task groups with escalation', c.escalation_groups, q.escalation_task_groups)}
    <p class="${s.eligible ? 'ok-text' : 'small-copy'}">${s.eligible ? 'Dataset is eligible: run `phasetrace experiments run`.' : 'Not yet eligible: ' + esc(s.reasons.join('; '))}</p>`;
  const exp = r.latest_experiment;
  if (!exp) {
    $('#experiment-results').innerHTML = '<div class="empty">No experiment has been run. Collect REAL_GROQ data with <code>phasetrace benchmark collect --provider groq</code>, then run <code>phasetrace experiments run</code>. Results appear here only after the sufficiency gates pass.</div>';
    return;
  }
  const models = [...new Set(exp.metrics.map((m) => m.model_id))];
  const names = ['auroc', 'auprc', 'f1', 'brier', 'ece'];
  const val = (m, n) => exp.metrics.find((x) => x.model_id === m && x.metric === n)?.value;
  $('#experiment-results').innerHTML = `<p class="small-copy">Experiment ${esc(exp.experiment_id.slice(0, 8))} · ${esc(formatTime(exp.created_at))} · grouped split by ${esc(exp.manifest.group_key)}</p>
    <table class="data-table"><thead><tr><th>Model</th>${names.map((n) => `<th>${esc(n.toUpperCase())}</th>`).join('')}</tr></thead>
    <tbody>${models.map((m) => `<tr><td>${esc(m)}</td>${names.map((n) => `<td>${Number.isFinite(val(m, n)) ? esc(val(m, n).toFixed(3)) : '—'}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}

// ------------------------------------------------------------------ integrations
$('#copy-adapter').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText($('#adapter-example').textContent);
    $('#copy-note').textContent = 'Example copied.';
  } catch {
    $('#copy-note').textContent = 'Clipboard access unavailable; select and copy the example manually.';
  }
});

// ------------------------------------------------------------------ boot
async function boot() {
  try {
    const h = await (await fetch('/health')).json();
    state.health = h;
    $('#auth-button').classList.toggle('hidden', !h.auth_required);
    if (h.auth_required && !auth.key) {
      setRuntime('API KEY REQUIRED', false);
      promptForKey('');
      return;
    }
    setRuntime(`API READY · v${h.software_version}${h.live?.available ? ' · LIVE ON' : ''}`);
    state.tasks = await api('/api/v1/tasks');
    $('#mission-task').innerHTML = '<option value="">Auto-match task from mission description</option>'
      + state.tasks.map((t) => `<option value="${esc(t.task_id)}">${esc(t.task_id)} — ${esc(t.description)}</option>`).join('');
    $('#provider-mode').querySelector('[value="live"]').textContent = h.live?.available ? `Live Groq agent (${h.live.model})` : 'Live Groq agent (unavailable)';
    updateFormNotes();
    await loadMissions(true);
  } catch (e) {
    if (e?.status === 401) return;
    setRuntime('API UNAVAILABLE', false);
    $('#missions').innerHTML = '<div class="empty">The backend could not be reached. Mission actions are disabled until the API is available.</div>';
    toast('Backend unavailable: ' + e.message);
  }
}
boot();
