/* Research Digest — local web UI (vanilla JS, no build step).
 *
 * All API-derived text is inserted via textContent / createTextNode.
 * The single exception is the backend-rendered `html` field of a digest,
 * which is trusted and rendered into a styled article container.
 */
'use strict';

/* ======================================================================
 * Tiny DOM helpers
 * ==================================================================== */

const $ = (sel, root) => (root || document).querySelector(sel);

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [key, value] of Object.entries(attrs)) {
      if (value === null || value === undefined || value === false) continue;
      if (key === 'class') node.className = value;
      else if (key.startsWith('on') && typeof value === 'function') {
        node.addEventListener(key.slice(2), value);
      } else if (value === true) node.setAttribute(key, '');
      else node.setAttribute(key, String(value));
    }
  }
  appendChildren(node, children);
  return node;
}

function appendChildren(node, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

/** Static, trusted SVG markup only — never called with API data. */
function svgIcon(markup) {
  const span = document.createElement('span');
  span.innerHTML = markup;
  return span.firstElementChild || span;
}

const ICON_CHECK = '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4.5 12.5l5 5 10-11"/></svg>';

function loadingBlock(text) {
  return el('div', { class: 'loading-block' },
    el('span', { class: 'spinner', 'aria-hidden': 'true' }),
    el('span', null, text || 'Loading…'));
}

function errorCard(title, detail) {
  return el('div', { class: 'card error-card' },
    el('h3', null, title),
    detail ? el('p', null, detail) : null);
}

/* ======================================================================
 * Fetch wrapper + toasts
 * ==================================================================== */

class ApiError extends Error {
  constructor(message, status, body) {
    super(message);
    this.status = status;
    this.body = body;
  }
}

async function api(path, options) {
  const opts = Object.assign({}, options);
  if (opts.json !== undefined) {
    opts.method = opts.method || 'POST';
    opts.headers = Object.assign({ 'Content-Type': 'application/json' }, opts.headers);
    opts.body = JSON.stringify(opts.json);
    delete opts.json;
  }
  let res;
  try {
    res = await fetch(path, opts);
  } catch (err) {
    throw new ApiError('Network error — is the digest server running?', 0, null);
  }
  let body = null;
  const ctype = (res.headers.get('content-type') || '').toLowerCase();
  try {
    body = ctype.includes('json') ? await res.json() : await res.text();
  } catch (err) {
    body = null;
  }
  if (!res.ok) {
    let msg = 'HTTP ' + res.status;
    if (body && typeof body === 'object') {
      const detail = body.error || body.detail || body.message;
      if (detail) msg = typeof detail === 'string' ? detail : JSON.stringify(detail);
    } else if (typeof body === 'string' && body.trim()) {
      msg = body.trim().slice(0, 300);
    }
    throw new ApiError(msg, res.status, body);
  }
  return body;
}

function toast(message, kind, ms) {
  const host = $('#toasts');
  if (!host) return;
  const node = el('div', { class: 'toast toast-' + (kind || 'info'), role: 'status' }, message);
  host.append(node);
  requestAnimationFrame(() => node.classList.add('show'));
  const dismiss = () => {
    node.classList.remove('show');
    setTimeout(() => node.remove(), 250);
  };
  node.addEventListener('click', dismiss);
  setTimeout(dismiss, ms || 4200);
}

/* ======================================================================
 * Defensive field access (backend field names may drift slightly)
 * ==================================================================== */

function present(value) {
  if (value === undefined || value === null) return false;
  if (typeof value === 'string' && value.trim() === '') return false;
  if (Array.isArray(value) && value.length === 0) return false;
  return true;
}

/** First present value among `keys` on a single object. */
function pick(obj, keys) {
  if (!obj || typeof obj !== 'object') return null;
  for (const key of keys) {
    if (present(obj[key])) return obj[key];
  }
  return null;
}

/** Probe item itself, then plausible nested homes (assessment / paper / scores). */
function probe(item, keys) {
  if (!item || typeof item !== 'object') return null;
  const scopes = [item, item.assessment, item.annotation, item.paper, item.scores];
  for (const scope of scopes) {
    const value = pick(scope, keys);
    if (value !== null) return value;
  }
  return null;
}

function score10(item, keys) {
  const raw = probe(item, keys);
  const num = Number(raw);
  if (raw === null || !Number.isFinite(num)) return null;
  return Math.min(10, Math.max(0, num));
}

function fmtScore(value) {
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

function httpUrl(value) {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return /^https?:\/\//i.test(trimmed) ? trimmed : null;
}

/** Paragraph-preserving prose renderer (blank line = paragraph, \n = line break). */
function prose(text) {
  const wrap = el('div', { class: 'prose' });
  const paragraphs = String(text).split(/\n{2,}/);
  for (const paragraph of paragraphs) {
    if (!paragraph.trim()) continue;
    const p = el('p');
    paragraph.split('\n').forEach((line, i) => {
      if (i > 0) p.append(el('br'));
      p.append(document.createTextNode(line));
    });
    wrap.append(p);
  }
  return wrap;
}

function fmtDate(value, dateOnly) {
  if (!present(value)) return '';
  const str = String(value);
  if (/^\d{4}-\d{2}-\d{2}$/.test(str)) return str; // avoid UTC day-shift on bare dates
  const d = new Date(str);
  if (Number.isNaN(d.getTime())) return str;
  return dateOnly
    ? d.toLocaleDateString(undefined, { dateStyle: 'medium' })
    : d.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
}

/* ======================================================================
 * State
 * ==================================================================== */

const VIEWS = ['digest', 'run', 'profile', 'settings'];

const state = {
  status: null,
  digests: [],
  currentDigestName: null,
  digestsStale: false,
  running: false,
  runKind: null, // 'run' | 'profile'
  loaded: { profile: false, settings: false },
  ratings: loadRatings(),
};

function loadRatings() {
  try {
    const raw = localStorage.getItem('rd-ratings');
    const parsed = raw ? JSON.parse(raw) : null;
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch (err) {
    return {};
  }
}

function saveRating(arxivId, entry) {
  state.ratings[arxivId] = entry;
  try {
    localStorage.setItem('rd-ratings', JSON.stringify(state.ratings));
  } catch (err) { /* private mode etc. — in-memory state still works */ }
}

/* ======================================================================
 * Navigation
 * ==================================================================== */

function showView(name) {
  if (!VIEWS.includes(name)) name = 'digest';
  for (const view of VIEWS) {
    const section = $('#view-' + view);
    if (section) section.hidden = view !== name;
    const tab = $('.tab[data-view="' + view + '"]');
    if (tab) {
      tab.classList.toggle('active', view === name);
      tab.setAttribute('aria-selected', view === name ? 'true' : 'false');
    }
  }
  if (location.hash !== '#' + name) history.replaceState(null, '', '#' + name);
  onEnterView(name);
}

function onEnterView(name) {
  if (name === 'digest' && state.digestsStale) {
    state.digestsStale = false;
    loadDigests(true);
  } else if (name === 'profile' && !state.loaded.profile) {
    loadProfile();
  } else if (name === 'settings' && !state.loaded.settings) {
    loadSettings();
  }
}

/* ======================================================================
 * Status (top bar)
 * ==================================================================== */

async function loadStatus() {
  try {
    const status = await api('/api/status');
    state.status = status;
    const project = status && present(status.project) ? String(status.project) : 'Research Digest';
    const nameEl = $('#project-name');
    if (nameEl) nameEl.textContent = project;
    document.title = project + ' — Research Digest';
    if (status && status.running && !state.running) {
      beginPolling(state.runKind || 'run');
    }
  } catch (err) {
    toast('Could not reach the server: ' + err.message, 'error');
  }
}

/* ======================================================================
 * Digest view
 * ==================================================================== */

function digestOptionLabel(entry) {
  const parts = [present(entry.date) ? String(entry.date) : String(entry.name || 'digest')];
  const kept = Number(entry.kept);
  const scanned = Number(entry.scanned);
  if (Number.isFinite(kept) && Number.isFinite(scanned)) parts.push(kept + ' kept / ' + scanned + ' scanned');
  else if (Number.isFinite(kept)) parts.push(kept + ' kept');
  return parts.join('  ·  ');
}

async function loadDigests(selectNewest) {
  const body = $('#digest-body');
  const picker = $('#digest-picker');
  const select = $('#digest-select');
  try {
    const list = await api('/api/digests');
    state.digests = Array.isArray(list) ? list : [];
  } catch (err) {
    body.replaceChildren(errorCard('Could not load digests', err.message));
    return;
  }

  select.replaceChildren();
  if (state.digests.length === 0) {
    picker.hidden = true;
    body.replaceChildren(noDigestsCard());
    return;
  }

  for (const entry of state.digests) {
    select.append(el('option', { value: String(entry.name) }, digestOptionLabel(entry)));
  }
  picker.hidden = false;

  const keepCurrent = !selectNewest
    && state.currentDigestName
    && state.digests.some((d) => String(d.name) === state.currentDigestName);
  const target = keepCurrent ? state.currentDigestName : String(state.digests[0].name);
  select.value = target;
  await loadDigest(target);
}

function noDigestsCard() {
  const card = el('div', { class: 'card empty-state' },
    el('span', { class: 'empty-icon' }, svgIcon(ICON_CHECK)),
    el('h3', null, 'No digests yet'),
    el('p', null, 'Run the pipeline to scan today’s papers and build your first digest.'),
    el('p', null, ''));
  const btn = el('button', { class: 'btn btn-primary', type: 'button' }, 'Go to Run');
  btn.addEventListener('click', () => showView('run'));
  card.append(el('div', { style: 'margin-top:14px' }, btn));
  return card;
}

async function loadDigest(name) {
  state.currentDigestName = name;
  const body = $('#digest-body');
  body.replaceChildren(loadingBlock('Loading digest…'));
  let data;
  try {
    data = await api('/api/digest/' + encodeURIComponent(name));
  } catch (err) {
    body.replaceChildren(errorCard('Could not load this digest', err.message));
    return;
  }
  renderDigest(data || {});
}

function renderDigest(data) {
  const body = $('#digest-body');
  body.replaceChildren();

  const digest = data && typeof data.digest === 'object' ? data.digest : null;
  const items = digest && Array.isArray(digest.items) ? digest.items : null;
  const html = typeof data.html === 'string' && data.html.trim() ? data.html : null;

  if (digest) body.append(digestSummary(data, digest, items));

  if (items && items.length > 0) {
    for (const item of items) body.append(paperCard(item));
  } else if (digest && items) {
    body.append(emptyDigestCard(digest)); // explicit empty items: nothing cleared the bar
  } else if (html) {
    const article = el('article', { class: 'card legacy-article' });
    article.innerHTML = html; // trusted: rendered by the backend
    body.append(article);
  } else if (digest) {
    body.append(emptyDigestCard(digest));
  } else {
    body.append(errorCard('Nothing to show', 'This digest has no structured data and no rendered HTML.'));
  }
}

function digestSummary(data, digest, items) {
  const listEntry = state.digests.find((d) => String(d.name) === String(data.name)) || {};
  const scanned = pick(digest, ['papers_scanned', 'scanned']);
  const triaged = pick(digest, ['papers_triaged', 'triaged']);
  const kept = items ? items.length : pick(listEntry, ['kept']);

  const stats = el('div', { class: 'digest-stats' });
  const addStat = (value, label) => {
    if (!present(value) && value !== 0) return;
    stats.append(el('div', { class: 'stat' },
      el('span', { class: 'stat-value' }, String(value)),
      el('span', { class: 'stat-label' }, label)));
  };
  addStat(scanned, 'scanned');
  addStat(triaged, 'triaged');
  addStat(kept, 'kept');

  const summary = el('div', { class: 'card digest-summary' },
    el('div', { class: 'digest-summary-main' },
      el('div', { class: 'digest-summary-date' }, fmtDate(pick(digest, ['run_date', 'date']) || data.name, true)),
      present(digest.source_label)
        ? el('div', { class: 'digest-summary-source' }, String(digest.source_label))
        : null),
    stats);

  const profileSummary = pick(digest, ['profile_summary']);
  if (profileSummary) {
    summary.append(el('details', { class: 'digest-profile-note' },
      el('summary', null, 'Profile used for this run'),
      prose(profileSummary)));
  }
  return summary;
}

function emptyDigestCard(digest) {
  const scanned = pick(digest, ['papers_scanned', 'scanned']);
  const triaged = pick(digest, ['papers_triaged', 'triaged']);
  const stats = el('div', { class: 'empty-stats' });
  if (present(scanned) || scanned === 0) {
    stats.append(el('div', { class: 'stat' },
      el('span', { class: 'stat-value' }, String(scanned)),
      el('span', { class: 'stat-label' }, 'papers scanned')));
  }
  if (present(triaged) || triaged === 0) {
    stats.append(el('div', { class: 'stat' },
      el('span', { class: 'stat-value' }, String(triaged)),
      el('span', { class: 'stat-label' }, 'triaged closely')));
  }
  return el('div', { class: 'card empty-state' },
    el('span', { class: 'empty-icon' }, svgIcon(ICON_CHECK)),
    el('h3', null, 'Nothing cleared the bar'),
    el('p', null, 'Every paper from this scan was read and weighed against your project — none were a strong enough fit to recommend. That’s the filter working.'),
    stats.childElementCount ? stats : null);
}

/* ---------- paper cards ---------- */

const SECTION_SPECS = [
  ['What it is', ['what_it_is', 'what', 'description']],
  ['Why it matters to us', ['why_it_matters', 'why_it_matters_to_us', 'why_matters', 'why']],
  ['How to try it', ['how_to_try', 'how_to_try_it', 'how_to_apply', 'how']],
];

function paperCard(item) {
  const paper = item && typeof item.paper === 'object' && item.paper ? item.paper : (item || {});
  const title = pick(paper, ['title']) || pick(item, ['title']) || 'Untitled paper';
  const arxivId = pick(paper, ['arxiv_id', 'arxivId', 'id']) || pick(item, ['arxiv_id']);

  let absUrl = httpUrl(pick(paper, ['abs_url', 'url']) || pick(item, ['abs_url']));
  if (!absUrl && arxivId && /^\d{4}\.\d{4,5}(v\d+)?$/.test(String(arxivId))) {
    absUrl = 'https://arxiv.org/abs/' + arxivId;
  }
  const pdfUrl = httpUrl(pick(paper, ['pdf_url']) || pick(item, ['pdf_url']));
  const codeUrl = httpUrl(probe(item, ['code_url', 'code', 'repo_url', 'github_url']));
  const projectUrl = httpUrl(probe(item, ['project_url', 'project_page']));

  const card = el('article', { class: 'card paper-card' });

  /* header */
  const titleEl = el('h3', { class: 'paper-title' });
  if (absUrl) {
    titleEl.append(el('a', { href: absUrl, target: '_blank', rel: 'noopener noreferrer' }, String(title)));
  } else {
    titleEl.append(document.createTextNode(String(title)));
  }
  const head = el('header', { class: 'paper-head' },
    el('div', { class: 'paper-title-row' },
      titleEl,
      arxivId ? el('span', { class: 'chip chip-id' }, 'arXiv:' + arxivId) : null));

  const authors = pick(paper, ['authors']) || pick(item, ['authors']);
  if (present(authors)) {
    const text = Array.isArray(authors) ? authors.join(', ') : String(authors);
    head.append(el('p', { class: 'paper-authors', title: text }, text));
  }
  card.append(head);

  /* score meters */
  const meters = el('div', { class: 'meters' });
  const meterSpecs = [
    ['Relevance', score10(item, ['relevance', 'relevance_score'])],
    ['Actionability', score10(item, ['actionability', 'actionability_score'])],
    ['Impact vs effort', score10(item, ['impact_vs_effort', 'impact_versus_effort', 'impact'])],
  ];
  for (const [label, value] of meterSpecs) {
    if (value === null) continue;
    meters.append(meter(label, value));
  }
  if (meters.childElementCount > 0) card.append(meters);

  /* annotated sections */
  for (const [heading, keys] of SECTION_SPECS) {
    const text = probe(item, keys);
    if (typeof text !== 'string' || !text.trim()) continue;
    card.append(el('section', { class: 'paper-section' },
      el('h4', null, heading),
      prose(text)));
  }

  /* optional abstract */
  const abstract = pick(paper, ['abstract']) || pick(item, ['abstract']);
  if (typeof abstract === 'string' && abstract.trim()) {
    card.append(el('details', { class: 'paper-abstract' },
      el('summary', null, 'Abstract'),
      prose(abstract)));
  }

  /* evidence footer */
  const evidence = probe(item, ['evidence', 'why_suggested', 'why_this_was_suggested', 'triage_reason', 'reasons']);
  if (present(evidence)) {
    const block = el('div', { class: 'evidence' }, el('h4', null, 'Why this was suggested'));
    if (Array.isArray(evidence)) {
      block.append(el('ul', null, evidence.filter(present).map((line) => el('li', null, String(line)))));
    } else {
      block.append(prose(String(evidence)));
    }
    card.append(block);
  }

  /* link buttons */
  const links = [
    ['Abstract', absUrl],
    ['PDF', pdfUrl],
    ['Code', codeUrl],
    ['Project page', projectUrl],
  ].filter(([, url]) => url);
  if (links.length > 0) {
    card.append(el('div', { class: 'paper-links' },
      links.map(([label, url]) =>
        el('a', { class: 'btn-link', href: url, target: '_blank', rel: 'noopener noreferrer' }, label))));
  }

  /* rating */
  const rating = el('div', { class: 'rating' });
  renderRating(rating, arxivId ? String(arxivId) : null);
  card.append(rating);

  return card;
}

function meter(label, value) {
  const pct = Math.round((value / 10) * 100);
  const fill = el('div', { class: 'meter-fill' });
  fill.style.width = pct + '%';
  return el('div', { class: 'meter' },
    el('div', { class: 'meter-top' },
      el('span', { class: 'meter-label' }, label),
      el('span', { class: 'meter-value' }, fmtScore(value) + '/10')),
    el('div', {
      class: 'meter-track',
      role: 'img',
      'aria-label': label + ': ' + fmtScore(value) + ' out of 10',
    }, fill));
}

/* ---------- rating ---------- */

const VERDICTS = [
  { verdict: 'up', button: '👍', recorded: '👍 Useful' },
  { verdict: 'down', button: '👎', recorded: '👎 Not useful' },
  { verdict: 'adopted', button: '★ Adopted', recorded: '★ Adopted' },
];

function verdictSpec(verdict) {
  return VERDICTS.find((v) => v.verdict === verdict) || { verdict, recorded: String(verdict) };
}

function renderRating(host, arxivId, forceButtons) {
  host.replaceChildren();
  const existing = arxivId ? state.ratings[arxivId] : null;

  if (existing && !forceButtons) {
    const spec = verdictSpec(existing.verdict);
    const recorded = el('span', {
      class: 'rating-recorded' + (existing.verdict === 'down' ? ' down' : ''),
    }, spec.recorded);
    const change = el('button', { class: 'btn btn-ghost btn-small', type: 'button' }, 'Change');
    change.addEventListener('click', () => renderRating(host, arxivId, true));
    host.append(recorded);
    if (existing.note) host.append(el('span', { class: 'rating-note', title: existing.note }, '“' + existing.note + '”'));
    host.append(change);
    return;
  }

  host.append(el('span', { class: 'rating-prompt' }, 'Rate this pick'));
  for (const spec of VERDICTS) {
    const btn = el('button', { class: 'rate-btn', type: 'button', title: spec.recorded }, spec.button);
    if (!arxivId) {
      btn.disabled = true;
      btn.title = 'No arXiv id on this item — cannot record feedback';
    } else {
      btn.addEventListener('click', () => renderRatingForm(host, arxivId, spec));
    }
    host.append(btn);
  }
  if (forceButtons && arxivId && state.ratings[arxivId]) {
    const cancel = el('button', { class: 'btn btn-ghost btn-small', type: 'button' }, 'Cancel');
    cancel.addEventListener('click', () => renderRating(host, arxivId));
    host.append(cancel);
  }
}

function renderRatingForm(host, arxivId, spec) {
  host.replaceChildren();
  const chosen = el('span', { class: 'rate-btn selected', 'aria-hidden': 'true' }, spec.button);
  const input = el('input', {
    type: 'text',
    placeholder: 'Optional note…',
    maxlength: '500',
    'aria-label': 'Optional note for this rating',
  });
  const confirm = el('button', { class: 'btn btn-primary btn-small', type: 'button' }, 'Confirm');
  const cancel = el('button', { class: 'btn btn-ghost btn-small', type: 'button' }, 'Cancel');

  const submit = async () => {
    confirm.disabled = true;
    cancel.disabled = true;
    confirm.textContent = 'Saving…';
    const note = input.value.trim();
    try {
      await api('/api/rate', { json: { arxiv_id: arxivId, verdict: spec.verdict, note: note || null } });
      saveRating(arxivId, { verdict: spec.verdict, note: note || null, at: Date.now() });
      renderRating(host, arxivId);
      toast('Feedback recorded', 'success');
      if (state.loaded.settings) loadMemory();
    } catch (err) {
      toast('Could not save rating: ' + err.message, 'error');
      confirm.disabled = false;
      cancel.disabled = false;
      confirm.textContent = 'Confirm';
    }
  };

  confirm.addEventListener('click', submit);
  input.addEventListener('keydown', (e) => { if (e.key === 'Enter') submit(); });
  cancel.addEventListener('click', () => renderRating(host, arxivId));

  host.append(el('div', { class: 'rating-form' }, chosen, input, confirm, cancel));
  input.focus();
}

/* ======================================================================
 * Run view + shared run/log polling
 * ==================================================================== */

const RUN_POLL_MS = 1500;
let pollTimer = null;
let pollFailures = 0;

function setRunningUI(running) {
  state.running = running;
  const spinner = $('#topbar-spinner');
  if (spinner) spinner.hidden = !running;
  const topRun = $('#topbar-run');
  if (topRun) {
    topRun.disabled = running;
    topRun.textContent = running ? 'Running…' : 'Run';
  }
  const bigRun = $('#run-now');
  if (bigRun) bigRun.disabled = running;
  const status = $('#run-status');
  if (status) status.hidden = !running;
  const statusText = $('#run-status-text');
  if (statusText) {
    statusText.textContent = state.runKind === 'profile'
      ? 'Rebuilding the project profile…'
      : 'Pipeline is running…';
  }
  const rebuild = $('#profile-rebuild');
  if (rebuild) rebuild.disabled = running;
}

async function startRun(kind) {
  if (state.running) {
    showView('run');
    return;
  }
  const refreshEl = $('#run-refresh-profile');
  const refreshProfile = !!(refreshEl && refreshEl.checked);
  try {
    if (kind === 'profile') {
      await api('/api/profile/refresh', { method: 'POST' });
    } else {
      await api('/api/run', { json: { refresh_profile: refreshProfile } });
    }
  } catch (err) {
    if (err.status === 409) {
      toast('A run is already in progress', 'error');
      beginPolling(kind); // attach to the run that is already going
    } else {
      toast('Could not start: ' + err.message, 'error');
    }
    return;
  }
  toast(kind === 'profile' ? 'Profile rebuild started' : 'Run started', 'success');
  beginPolling(kind);
}

function beginPolling(kind) {
  state.runKind = kind || 'run';
  setRunningUI(true);
  const result = $('#run-result');
  if (result) result.hidden = true;
  clearTimeout(pollTimer);
  pollFailures = 0;
  pollRunLog();
}

async function pollRunLog() {
  let data;
  try {
    data = await api('/api/run/log');
    pollFailures = 0;
  } catch (err) {
    pollFailures += 1;
    if (pollFailures >= 4) {
      setRunningUI(false);
      toast('Lost contact with the server while following the run', 'error');
      return;
    }
    pollTimer = setTimeout(pollRunLog, RUN_POLL_MS);
    return;
  }
  renderRunLog(data && data.lines);
  if (data && data.running) {
    pollTimer = setTimeout(pollRunLog, RUN_POLL_MS);
  } else {
    finishRun(data ? data.result : null);
  }
}

function renderRunLog(lines) {
  const box = $('#run-log');
  const pre = $('#run-log-lines');
  if (!box || !pre) return;
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 48;
  pre.textContent = Array.isArray(lines) && lines.length
    ? lines.map(String).join('\n')
    : '(waiting for output…)';
  box.hidden = false;
  if (atBottom) box.scrollTop = box.scrollHeight;
}

function finishRun(result) {
  const kind = state.runKind || 'run';
  state.runKind = null;
  setRunningUI(false);

  const text = typeof result === 'string' ? result.trim() : '';
  const isError = /\b(error|errored|fail|failed|failure|exception|traceback|aborted)\b/i.test(text);
  renderRunResult(kind, text, isError);

  state.digestsStale = true;
  loadStatus();

  if (kind === 'profile') {
    state.loaded.profile = false;
    const profileView = $('#view-profile');
    if (profileView && !profileView.hidden) loadProfile();
  }

  if (isError) toast(kind === 'profile' ? 'Profile rebuild failed' : 'Run finished with an error', 'error');
  else toast(kind === 'profile' ? 'Profile rebuilt' : 'Digest run finished', 'success');
}

function renderRunResult(kind, text, isError) {
  const box = $('#run-result');
  if (!box) return;
  box.replaceChildren();
  box.className = 'run-result ' + (isError ? 'error' : 'success');

  const fallback = kind === 'profile'
    ? 'Profile rebuild complete.'
    : 'Run complete.';
  box.append(el('span', { class: 'result-msg' }, text || fallback));

  if (!isError && kind !== 'profile') {
    const view = el('button', { class: 'btn btn-primary btn-small', type: 'button' }, 'View digest');
    view.addEventListener('click', async () => {
      state.digestsStale = false;
      await loadDigests(true);
      showView('digest');
    });
    box.append(view);
  }
  box.hidden = false;
}

/* ======================================================================
 * Profile view
 * ==================================================================== */

async function loadProfile() {
  state.loaded.profile = true;
  const body = $('#profile-body');
  body.replaceChildren(loadingBlock('Loading profile…'));
  let data;
  try {
    data = await api('/api/profile');
  } catch (err) {
    state.loaded.profile = false;
    body.replaceChildren(errorCard('Could not load profile', err.message));
    return;
  }
  renderProfile(data || {});
}

const STATUS_CLASSES = [
  [/mature|done|complete|stable|solid/i, 'good'],
  [/in[-_\s]?progress|active|building|underway|wip|ongoing/i, 'info'],
  [/struggl|blocked|stuck|at[-_\s]?risk|behind|pain/i, 'warn'],
  [/not[-_\s]?started|todo|planned|missing|future/i, 'off'],
];

function statusChip(status) {
  const label = present(status) ? String(status) : 'unknown';
  let cls = 'neutral';
  for (const [pattern, name] of STATUS_CLASSES) {
    if (pattern.test(label)) { cls = name; break; }
  }
  return el('span', { class: 'status-chip status-' + cls }, label);
}

function collapsibleSection(title, values, asChips) {
  if (!present(values)) return null;
  const list = Array.isArray(values) ? values.filter(present) : [values];
  if (list.length === 0) return null;
  const body = el('div', { class: 'collapsible-body' });
  if (asChips) {
    body.append(el('div', { class: 'chip-row' }, list.map((v) => el('span', { class: 'chip' }, String(v)))));
  } else {
    body.append(el('ul', null, list.map((v) => el('li', null, String(v)))));
  }
  return el('details', { class: 'collapsible' },
    el('summary', null, title + ' (' + list.length + ')'),
    body);
}

function renderProfile(data) {
  const body = $('#profile-body');
  body.replaceChildren();
  const profile = data && typeof data.profile === 'object' ? data.profile : null;
  const fresh = !!(data && data.fresh);

  if (!profile) {
    const card = el('div', { class: 'card empty-state' },
      el('span', { class: 'empty-icon' }, svgIcon(ICON_CHECK)),
      el('h3', null, 'No profile yet'),
      el('p', null, 'The project profile is built by reading your repos. Rebuild it to get started.'));
    card.append(el('div', { style: 'margin-top:14px' }, rebuildButton()));
    body.append(card);
    return;
  }

  /* hero: mission + progress */
  const hero = el('section', { class: 'card profile-hero' });
  if (present(profile.summary)) hero.append(el('p', { class: 'profile-summary' }, String(profile.summary)));
  if (present(profile.mission)) {
    hero.append(el('div', { class: 'profile-block' }, el('h3', null, 'Mission'), prose(String(profile.mission))));
  }
  if (present(profile.progress)) {
    hero.append(el('div', { class: 'profile-block' }, el('h3', null, 'Progress'), prose(String(profile.progress))));
  }
  if (hero.childElementCount > 0) body.append(hero);

  /* components */
  const components = Array.isArray(profile.components) ? profile.components.filter((c) => c && typeof c === 'object') : [];
  if (components.length > 0) {
    body.append(el('h2', { class: 'section-heading' }, 'Component areas'));
    body.append(el('div', { class: 'components-grid' }, components.map((c) =>
      el('div', { class: 'card component-card' },
        el('div', { class: 'component-head' },
          el('span', { class: 'component-name' }, present(c.name) ? String(c.name) : 'Component'),
          statusChip(c.status)),
        present(c.needs) ? el('p', { class: 'component-needs' }, String(c.needs)) : null))));
  }

  /* next steps */
  const steps = Array.isArray(profile.next_steps) ? profile.next_steps.filter(present) : [];
  if (steps.length > 0) {
    body.append(el('h2', { class: 'section-heading' }, 'Next steps'));
    body.append(el('div', { class: 'card' },
      el('ol', { class: 'next-steps' }, steps.map((s) => el('li', null, String(s))))));
  }

  /* collapsible secondary sections */
  const extras = el('div', { class: 'profile-extra' },
    collapsibleSection('Current focus', profile.current_focus, false),
    collapsibleSection('Pain points', profile.pain_points, false),
    collapsibleSection('Stack', profile.stack, true),
    collapsibleSection('Keywords', profile.keywords, true),
    collapsibleSection('Cross-domain hints', profile.cross_domain_hints, false));
  if (extras.childElementCount > 0) {
    body.append(el('h2', { class: 'section-heading' }, 'Details'));
    body.append(extras);
  }

  /* footer */
  const footer = el('div', { class: 'card profile-footer' });
  footer.append(el('span', {
    class: 'chip ' + (fresh ? 'badge-fresh' : 'badge-stale'),
  }, fresh ? 'Fresh' : 'Stale'));
  if (present(profile.generated_at)) {
    footer.append(el('span', null, 'Generated ' + fmtDate(profile.generated_at)));
  }
  const repos = Array.isArray(profile.repos) ? profile.repos.filter(present) : [];
  for (const repo of repos) footer.append(el('span', { class: 'chip repo-chip' }, String(repo)));
  footer.append(el('span', { class: 'spacer' }));
  footer.append(rebuildButton());
  body.append(footer);
}

function rebuildButton() {
  const btn = el('button', { class: 'btn btn-primary', type: 'button', id: 'profile-rebuild' }, 'Rebuild profile');
  btn.disabled = state.running;
  btn.addEventListener('click', () => {
    startRun('profile');
    toastHint();
  });
  return btn;
}

let hintShown = false;
function toastHint() {
  if (hintShown) return;
  hintShown = true;
  setTimeout(() => {
    if (state.running) toast('Follow progress in the Run tab', 'info');
  }, 600);
}

/* ======================================================================
 * Settings view
 * ==================================================================== */

async function loadSettings() {
  state.loaded.settings = true;
  const textarea = $('#config-yaml');
  try {
    const data = await api('/api/config');
    textarea.value = data && typeof data.yaml === 'string' ? data.yaml : '';
  } catch (err) {
    state.loaded.settings = false;
    toast('Could not load config: ' + err.message, 'error');
  }
  loadMemory();
}

async function saveConfig() {
  const btn = $('#config-save');
  const errEl = $('#config-error');
  const textarea = $('#config-yaml');
  errEl.hidden = true;
  errEl.textContent = '';
  btn.disabled = true;
  btn.textContent = 'Saving…';
  try {
    await api('/api/config', { method: 'PUT', json: { yaml: textarea.value } });
    toast('Configuration saved', 'success');
  } catch (err) {
    if (err.status === 400) {
      errEl.textContent = err.message;
      errEl.hidden = false;
    } else {
      toast('Save failed: ' + err.message, 'error');
    }
  } finally {
    btn.disabled = false;
    btn.textContent = 'Save';
  }
}

async function loadMemory() {
  const host = $('#memory-body');
  let mem;
  try {
    mem = await api('/api/memory');
  } catch (err) {
    host.replaceChildren(el('p', { class: 'muted' }, 'Could not load memory: ' + err.message));
    return;
  }
  host.replaceChildren(renderMemory(mem || {}));
}

function renderMemory(mem) {
  const seen = Number(mem.seen_count);
  const adopted = Array.isArray(mem.adopted) ? mem.adopted.filter(present) : [];
  const feedback = Array.isArray(mem.feedback) ? mem.feedback.filter(present) : [];

  const listOrEmpty = (items, emptyText) => items.length
    ? el('ul', { class: 'memory-list' }, items.map((item) => el('li', null, String(item))))
    : el('p', { class: 'memory-empty' }, emptyText);

  return el('div', { class: 'memory-grid' },
    el('div', { class: 'memory-stat stat' },
      el('span', { class: 'stat-value' }, Number.isFinite(seen) ? seen.toLocaleString() : '—'),
      el('span', { class: 'stat-label' }, 'papers seen')),
    el('div', { class: 'memory-col' },
      el('h3', null, 'Adopted'),
      listOrEmpty(adopted, 'Nothing adopted yet')),
    el('div', { class: 'memory-col' },
      el('h3', null, 'Recent feedback'),
      listOrEmpty(feedback, 'No feedback yet')));
}

/* ======================================================================
 * Init
 * ==================================================================== */

function init() {
  document.querySelectorAll('.tab').forEach((tab) => {
    tab.addEventListener('click', () => showView(tab.dataset.view));
  });
  window.addEventListener('hashchange', () => showView(location.hash.slice(1)));

  $('#topbar-run').addEventListener('click', () => {
    showView('run');
    startRun('run');
  });
  $('#run-now').addEventListener('click', () => startRun('run'));
  $('#digest-select').addEventListener('change', (e) => loadDigest(e.target.value));
  $('#config-save').addEventListener('click', saveConfig);

  showView(location.hash.slice(1) || 'digest');
  loadStatus();
  loadDigests(true);
}

document.addEventListener('DOMContentLoaded', init);
