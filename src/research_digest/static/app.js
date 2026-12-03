/* Research Digest — local web UI (vanilla JS, no build step).
 *
 * All API-derived text is inserted via textContent / createTextNode.
 * The single exception is the backend-rendered `legacy_html` field of a
 * timeline day, which is trusted and rendered into a styled article container.
 * External hrefs are only emitted after http(s) sanitization (httpUrl);
 * the jargon-popover search link is a fixed prefix + encodeURIComponent(term).
 * [[term]] markers in new-format prose fields become click-to-explain
 * buttons — still built node-by-node, never via innerHTML.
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

/** Project to send as ?project= — null when the default project is active. */
function projectParam() {
  const name = state.activeProject;
  if (!name) return null;
  if (state.activeDefault && name === state.activeDefault) return null;
  return name;
}

/** API paths that are global to the tool — never sent with ?project=. */
const UNSCOPED_API = ['/api/projects', '/api/consent', '/api/usage', '/api/github/'];

/** Every /api call is scoped to the active project (except global endpoints). */
function scopedPath(path) {
  const proj = projectParam();
  if (!proj) return path;
  if (!path.startsWith('/api/') || UNSCOPED_API.some((prefix) => path.startsWith(prefix))) return path;
  return path + (path.includes('?') ? '&' : '?') + 'project=' + encodeURIComponent(proj);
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
    res = await fetch(scopedPath(path), opts);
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

/**
 * toast(message, kind, ms, action?)
 * action: { label, onClick } renders a small button inside the toast.
 */
function toast(message, kind, ms, action) {
  const host = $('#toasts');
  if (!host) return;
  const node = el('div', { class: 'toast toast-' + (kind || 'info'), role: 'status' },
    el('span', { class: 'toast-msg' }, message));
  const dismiss = () => {
    node.classList.remove('show');
    setTimeout(() => node.remove(), 250);
  };
  if (action && action.label) {
    node.classList.add('toast-with-action');
    const btn = el('button', { class: 'btn btn-primary btn-small toast-action', type: 'button' }, action.label);
    btn.addEventListener('click', () => {
      dismiss();
      try { if (typeof action.onClick === 'function') action.onClick(); } catch (err) { /* toast action must not crash the app */ }
    });
    node.append(btn);
  } else {
    node.addEventListener('click', dismiss);
  }
  host.append(node);
  requestAnimationFrame(() => node.classList.add('show'));
  setTimeout(dismiss, ms || (action ? 10000 : 4200));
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

/** Paragraph-preserving prose renderer (blank line = paragraph, \n = line break).
 * With a `jargon` map, [[term]] markers become click-to-explain buttons. */
function prose(text, jargon) {
  const wrap = el('div', { class: 'prose' });
  const paragraphs = String(text).split(/\n{2,}/);
  for (const paragraph of paragraphs) {
    if (!paragraph.trim()) continue;
    const p = el('p');
    paragraph.split('\n').forEach((line, i) => {
      if (i > 0) p.append(el('br'));
      p.append(...inlineNodes(line, jargon));
    });
    wrap.append(p);
  }
  return wrap;
}

/**
 * Bullet-aware renderer: consecutive "- " lines become a real <ul>,
 * other non-empty lines become paragraphs. Falls back to prose() when
 * the text has no bullet lines at all. `jargon` (optional) enables
 * [[term]] markers inside paragraphs and bullet lines alike.
 */
function bullets(text, jargon) {
  const lines = String(text).split('\n');
  if (!lines.some((l) => /^\s*-\s+\S/.test(l))) return prose(text, jargon);
  const wrap = el('div', { class: 'prose' });
  let list = null;
  for (const raw of lines) {
    const line = raw.trim();
    if (!line) { list = null; continue; }
    const m = /^-\s+(.*)$/.exec(line);
    if (m) {
      if (!list) {
        list = el('ul', { class: 'bullet-list' });
        wrap.append(list);
      }
      list.append(el('li', null, inlineNodes(m[1], jargon)));
    } else {
      list = null;
      wrap.append(el('p', null, inlineNodes(line, jargon)));
    }
  }
  return wrap;
}

/* ======================================================================
 * Jargon — [[term]] markers become click-to-explain popover buttons
 * ==================================================================== */

const JARGON_RE = /\[\[([^[\]]*)\]\]/g;

/**
 * One line of prose → array of nodes. Without a jargon map — or without
 * markers — this is a single text node, identical to the old rendering.
 * Brackets are never shown; the bare term becomes a <button>.
 */
function inlineNodes(line, jargon) {
  const text = String(line);
  if (!jargon || text.indexOf('[[') === -1) return [document.createTextNode(text)];
  const nodes = [];
  let last = 0;
  JARGON_RE.lastIndex = 0;
  let m;
  while ((m = JARGON_RE.exec(text)) !== null) {
    if (m.index > last) nodes.push(document.createTextNode(text.slice(last, m.index)));
    const term = m[1].trim();
    if (term) nodes.push(jargonButton(term, jargon));
    else nodes.push(document.createTextNode(m[0])); // empty [[ ]] — leave literal
    last = m.index + m[0].length;
  }
  if (last < text.length) nodes.push(document.createTextNode(text.slice(last)));
  return nodes;
}

/** Map of lowercased term → explanation for one digest item (may be empty). */
function jargonMap(item) {
  const map = new Map();
  const raw = probe(item, ['jargon', 'jargon_terms']);
  if (!Array.isArray(raw)) return map;
  for (const entry of raw) {
    if (!entry || typeof entry !== 'object') continue;
    const term = typeof entry.term === 'string' ? entry.term.trim() : '';
    if (!term) continue;
    const explanation = typeof entry.explanation === 'string' ? entry.explanation.trim() : '';
    if (!map.has(term.toLowerCase())) map.set(term.toLowerCase(), explanation);
  }
  return map;
}

function jargonButton(term, jargon) {
  const btn = el('button', {
    class: 'jargon-term',
    type: 'button',
    'aria-haspopup': 'dialog',
    'aria-expanded': 'false',
    title: 'What does this mean?',
  }, term);
  btn.addEventListener('click', () => toggleJargonPopover(btn, term, jargon));
  return btn;
}

/* ---------- popover (one at a time, anchored to the clicked term) ---------- */

let jargonPop = null; // { node, anchor }

function closeJargonPopover(returnFocus) {
  if (!jargonPop) return;
  const { node, anchor } = jargonPop;
  jargonPop = null;
  node.remove();
  if (anchor) {
    anchor.setAttribute('aria-expanded', 'false');
    if (returnFocus && typeof anchor.focus === 'function') anchor.focus();
  }
}

function toggleJargonPopover(anchor, term, jargon) {
  if (jargonPop && jargonPop.anchor === anchor) {
    closeJargonPopover(true); // clicking the open term again closes it
    return;
  }
  closeJargonPopover(false); // one popover at a time
  openJargonPopover(anchor, term, jargon);
}

function openJargonPopover(anchor, term, jargon) {
  const explanation = jargon && typeof jargon.get === 'function' ? jargon.get(term.toLowerCase()) : null;
  const body = present(explanation)
    ? el('p', { class: 'jargon-pop-text' }, explanation)
    : el('p', { class: 'jargon-pop-text jargon-pop-missing' }, 'No explanation available');
  const search = el('a', {
    class: 'jargon-pop-search',
    href: 'https://www.google.com/search?q=' + encodeURIComponent(term),
    target: '_blank',
    rel: 'noopener noreferrer',
  }, 'search the web ↗');
  const pop = el('div', { class: 'jargon-pop', role: 'dialog', 'aria-label': term, tabindex: '-1' },
    el('h4', { class: 'jargon-pop-term' }, term),
    body,
    el('div', { class: 'jargon-pop-foot' }, search));
  document.body.append(pop);
  jargonPop = { node: pop, anchor };
  anchor.setAttribute('aria-expanded', 'true');
  positionJargonPopover(pop, anchor);
  if (typeof pop.focus === 'function') pop.focus(); // Tab reaches the search link
}

/** Above the term by default; flips below near the viewport top; clamped
 * horizontally so it never leaves the viewport. */
function positionJargonPopover(pop, anchor) {
  if (typeof anchor.getBoundingClientRect !== 'function') return; // non-browser test DOM
  const a = anchor.getBoundingClientRect();
  const margin = 8;
  const gap = 9; // caret + breathing room
  const vw = window.innerWidth || document.documentElement.clientWidth || 0;
  const w = pop.offsetWidth || 300;
  const h = pop.offsetHeight || 120;
  let left = a.left + a.width / 2 - w / 2;
  left = Math.max(margin, Math.min(left, vw - w - margin));
  let top = a.top - h - gap;
  const below = top < margin;
  if (below) top = a.bottom + gap;
  pop.classList.toggle('below', below);
  pop.style.left = Math.round(left) + 'px';
  pop.style.top = Math.round(top) + 'px';
  // caret keeps pointing at the term even when the popover body is clamped
  const arrowX = Math.max(14, Math.min(a.left + a.width / 2 - left, w - 14));
  pop.style.setProperty('--arrow-left', Math.round(arrowX) + 'px');
}

/** Any scroll outside the popover dismisses it (capture catches inner panes). */
function onAnyScroll(event) {
  if (!jargonPop) return;
  const target = event ? event.target : null;
  if (target && target instanceof Node
      && typeof jargonPop.node.contains === 'function'
      && jargonPop.node.contains(target)) return;
  closeJargonPopover(false);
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

/* ---------- day labels (browser-local) ---------- */

function parseDay(dateStr) {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(dateStr || ''));
  if (!m) return null;
  return new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
}

function daysAgo(dateStr) {
  const d = parseDay(dateStr);
  if (!d) return null;
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  return Math.round((today.getTime() - d.getTime()) / 86400000); // round absorbs DST hour shifts
}

function dayLabel(dateStr) {
  const diff = daysAgo(dateStr);
  if (diff === null) return String(dateStr || 'Unknown day');
  if (diff === 0) return 'Today';
  if (diff === 1) return 'Yesterday';
  const d = parseDay(dateStr);
  return d.toLocaleDateString(undefined, { weekday: 'short', month: 'short', day: 'numeric' });
}

function daySubdate(dateStr) {
  const d = parseDay(dateStr);
  if (!d) return '';
  const diff = daysAgo(dateStr);
  if (diff === 0 || diff === 1) {
    return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
  }
  const now = new Date();
  return d.getFullYear() !== now.getFullYear() ? String(d.getFullYear()) : '';
}

/* ======================================================================
 * State
 * ==================================================================== */

const VIEWS = ['digest', 'profile', 'settings'];

const state = {
  status: null,
  view: null,
  timelineDays: [],
  digestsStale: false,
  running: false,
  stopping: false, // stop requested; run halts at the next stage boundary
  runKind: null, // 'run' | 'profile'
  loaded: { profile: false, settings: false },
  ratings: loadRatings(),
  projects: [],
  activeDefault: null,
  activeProject: loadStoredProject(),
  menuOpen: false,
  modalOpen: false,
  consentGranted: false, // session cache of GET /api/consent → granted: true
  consentOpen: false,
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

function clearRating(arxivId) {
  delete state.ratings[arxivId];
  try {
    localStorage.setItem('rd-ratings', JSON.stringify(state.ratings));
  } catch (err) { /* private mode etc. — in-memory state still works */ }
}

function loadStoredProject() {
  try {
    const raw = localStorage.getItem('rd-project');
    return raw && raw.trim() ? raw : null;
  } catch (err) {
    return null;
  }
}

function storeProject(name) {
  try {
    if (name) localStorage.setItem('rd-project', name);
    else localStorage.removeItem('rd-project');
  } catch (err) { /* private mode etc. */ }
}

/** Display name of the active project. */
function activeName() {
  return state.activeProject
    || state.activeDefault
    || (state.status && present(state.status.project) ? String(state.status.project) : null);
}

/* ======================================================================
 * Navigation
 * ==================================================================== */

function showView(name) {
  if (!VIEWS.includes(name)) name = 'digest';
  state.view = name;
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
    loadTimeline();
  } else if (name === 'profile' && !state.loaded.profile) {
    loadProfile();
  } else if (name === 'settings') {
    if (!state.loaded.settings) loadSettings();
    loadUsage(); // usage panel refreshes on every settings entry
  }
}

/* ======================================================================
 * Status (top bar)
 * ==================================================================== */

function updateBrand() {
  const name = activeName() || 'Research Digest';
  const nameEl = $('#project-name');
  if (nameEl) nameEl.textContent = name;
  document.title = name + ' — Research Digest';
}

async function loadStatus() {
  try {
    const status = await api('/api/status');
    state.status = status;
    updateBrand();
    renderTopbarRepos(status && status.repos);
    if (status && status.running && !state.running) {
      beginPolling(state.runKind || 'run'); // attach to an already-running pipeline
    }
  } catch (err) {
    toast('Could not reach the server: ' + err.message, 'error');
  }
}

/** 'https://github.com/o/r/tree/dev/sub' -> 'o/r@dev', '~/code/thing' -> 'thing'. */
function repoLabel(source) {
  const s = String(source);
  const m = s.match(/github\.com[/:]([^/]+)\/([^/#?]+)(?:\/tree\/([^/#?]+))?/);
  if (m) {
    let label = m[1] + '/' + m[2].replace(/\.git$/, '');
    if (m[3]) label += '@' + decodeURIComponent(m[3]);
    return label;
  }
  const parts = s.replace(/\/+$/, '').split('/');
  return parts[parts.length - 1] || s;
}

/** The project's repos — a horizontal strip across the page, right below the
 * header. One chip per repo; hidden entirely for seed-only projects. */
function renderTopbarRepos(repos) {
  const strip = $('#repo-strip');
  const host = $('#topbar-repos');
  if (!strip || !host) return; // stale cached index.html
  const list = Array.isArray(repos) ? repos.filter(present) : [];
  host.replaceChildren();
  if (list.length === 0) {
    host.append(el('span', { class: 'rp-selected-empty' }, 'none yet'));
  }
  for (const source of list) {
    host.append(el('span', { class: 'repo-chip', title: String(source) }, repoLabel(source)));
  }
  strip.hidden = false;
}

/* ======================================================================
 * Projects (top-left dropdown + new-project modal)
 * ==================================================================== */

async function loadProjects() {
  let data;
  try {
    data = await api('/api/projects');
  } catch (err) {
    return; // dropdown falls back to whatever /api/status said
  }
  state.activeDefault = data && present(data.active_default) ? String(data.active_default) : null;
  state.projects = (data && Array.isArray(data.projects) ? data.projects : [])
    .filter((p) => p && present(p.name))
    .map((p) => ({ name: String(p.name) }));
  if (state.activeProject && !state.projects.some((p) => p.name === state.activeProject)) {
    // stored project no longer exists on disk
    state.activeProject = null;
    storeProject(null);
    toast('Saved project no longer exists — switched back to the default project', 'info');
    refreshAllViews();
  }
  updateBrand();
  if (state.menuOpen) renderProjectMenu();
}

function renderProjectMenu() {
  const menu = $('#project-menu');
  if (!menu) return;
  menu.replaceChildren();
  const active = activeName();
  if (state.projects.length === 0) {
    menu.append(el('div', { class: 'menu-empty' }, 'No projects found'));
  }
  for (const project of state.projects) {
    const isActive = project.name === active;
    const item = el('button', {
      type: 'button',
      class: 'menu-item' + (isActive ? ' active' : ''),
      role: 'menuitemradio',
      'aria-checked': isActive ? 'true' : 'false',
    },
      el('span', { class: 'menu-check', 'aria-hidden': 'true' }, isActive ? '✓' : ''),
      el('span', { class: 'menu-item-name' }, project.name));
    item.addEventListener('click', () => {
      closeProjectMenu();
      switchProject(project.name);
    });
    menu.append(item);
  }
  menu.append(el('div', { class: 'menu-divider', 'aria-hidden': 'true' }));
  const add = el('button', { type: 'button', class: 'menu-item menu-new', role: 'menuitem' },
    el('span', { class: 'menu-check', 'aria-hidden': 'true' }, '+'),
    el('span', { class: 'menu-item-name' }, 'New project…'));
  add.addEventListener('click', () => {
    closeProjectMenu();
    openNewProjectModal();
  });
  menu.append(add);
}

function toggleProjectMenu() {
  if (state.menuOpen) closeProjectMenu();
  else openProjectMenu();
}

function openProjectMenu() {
  state.menuOpen = true;
  renderProjectMenu();
  const menu = $('#project-menu');
  if (menu) menu.hidden = false;
  const btn = $('#project-menu-btn');
  if (btn) btn.setAttribute('aria-expanded', 'true');
  loadProjects(); // refresh the list in the background; re-renders if still open
}

function closeProjectMenu() {
  state.menuOpen = false;
  const menu = $('#project-menu');
  if (menu) menu.hidden = true;
  const btn = $('#project-menu-btn');
  if (btn) btn.setAttribute('aria-expanded', 'false');
}

function switchProject(name) {
  if (!present(name) || name === activeName()) return;
  state.activeProject = String(name);
  storeProject(state.activeProject);
  updateBrand();
  refreshAllViews();
  toast('Switched to ' + state.activeProject, 'info', 2600);
}

/* --- rename the active project (pencil next to the brand) ------------------ */

function startRenameProject() {
  const form = $('#project-rename-form');
  const input = $('#project-rename-input');
  const brandBtn = $('#project-menu-btn');
  const editBtn = $('#project-rename-btn');
  if (!form || !input || !brandBtn) return;
  closeProjectMenu();
  brandBtn.hidden = true;
  if (editBtn) editBtn.hidden = true;
  form.hidden = false;
  input.value = activeName() || '';
  input.focus();
  input.select();
}

function endRenameProject() {
  const form = $('#project-rename-form');
  const brandBtn = $('#project-menu-btn');
  const editBtn = $('#project-rename-btn');
  if (form) form.hidden = true;
  if (brandBtn) brandBtn.hidden = false;
  if (editBtn) editBtn.hidden = false;
}

async function submitRenameProject() {
  const input = $('#project-rename-input');
  const newName = input ? input.value.trim() : '';
  const oldName = activeName();
  endRenameProject();
  if (!newName || newName === oldName) return;
  try {
    await api('/api/project/rename', { json: { name: newName } });
  } catch (err) {
    toast('Rename failed: ' + err.message, 'error');
    return;
  }
  if (state.activeProject) {
    state.activeProject = newName; // keep the stored selection valid
    storeProject(newName);
  }
  await loadProjects(); // refreshes active_default after a launch-project rename
  updateBrand();
  loadStatus();
  toast('Renamed to ' + newName, 'success', 2600);
}

/** Re-fetch everything for the (newly) active project. */
function refreshAllViews() {
  state.loaded.profile = false;
  state.loaded.settings = false;
  state.digestsStale = false;
  const resultBox = $('#run-result');
  if (resultBox) resultBox.hidden = true;
  const usageLine = $('#run-usage-line');
  if (usageLine) usageLine.hidden = true;
  loadStatus();
  loadTimeline();
  if (state.view === 'profile') loadProfile();
  if (state.view === 'settings') loadSettings();
}

/* ---------- new-project modal ---------- */

let modalReturnFocus = null;

const MODAL_FIELD_IDS = ['np-name', 'np-repos', 'np-pick-repos', 'np-cats-other', 'np-cancel', 'np-create'];

/* Common arXiv categories in plain language; the free-text field below the
   grid covers everything else (https://arxiv.org/category_taxonomy). */
const ARXIV_CATEGORIES = [
  ['cs.RO', 'Robotics'],
  ['cs.LG', 'Machine learning'],
  ['cs.CV', 'Computer vision'],
  ['cs.CL', 'Language & NLP'],
  ['cs.AI', 'AI (general)'],
  ['cs.NE', 'Neural & evolutionary computing'],
  ['cs.MA', 'Multi-agent systems'],
  ['cs.HC', 'Human-computer interaction'],
  ['eess.SY', 'Systems & control'],
  ['eess.IV', 'Image & video processing'],
  ['eess.AS', 'Audio & speech'],
  ['stat.ML', 'ML theory & statistics'],
  ['math.OC', 'Optimization & control'],
  ['cs.DC', 'Distributed computing'],
  ['cs.SE', 'Software engineering'],
  ['cs.CR', 'Security & cryptography'],
];

function renderCatsGrid(checked) {
  const grid = $('#np-cats-grid');
  if (!grid) return;
  const active = new Set(checked && checked.length ? checked : ['cs.LG']);
  grid.replaceChildren();
  for (const [code, label] of ARXIV_CATEGORIES) {
    const box = el('input', { type: 'checkbox', value: code, 'aria-label': label + ' (' + code + ')' });
    box.checked = active.has(code);
    grid.append(el('label', { class: 'cat-chip' },
      box,
      el('span', { class: 'cat-label' }, label),
      el('span', { class: 'cat-code' }, code)));
  }
}

function openNewProjectModal() {
  const backdrop = $('#modal-backdrop');
  if (!backdrop) return;
  $('#np-name').value = '';
  $('#np-repos').value = '';
  const other = $('#np-cats-other');
  if (other) other.value = '';
  renderCatsGrid();
  const errEl = $('#np-error');
  errEl.hidden = true;
  errEl.textContent = '';
  const create = $('#np-create');
  create.disabled = false;
  create.textContent = 'Create project';
  backdrop.hidden = false;
  state.modalOpen = true;
  modalReturnFocus = document.activeElement || null;
  const name = $('#np-name');
  if (name && typeof name.focus === 'function') name.focus();
}

function closeNewProjectModal() {
  const backdrop = $('#modal-backdrop');
  if (backdrop) backdrop.hidden = true;
  state.modalOpen = false;
  if (modalReturnFocus && typeof modalReturnFocus.focus === 'function') modalReturnFocus.focus();
  modalReturnFocus = null;
}

/** Keep Tab cycling inside the modal while it is open. */
function trapModalFocus(event) {
  if (event.key !== 'Tab' || !state.modalOpen) return;
  const fields = MODAL_FIELD_IDS.map((id) => $('#' + id)).filter((n) => n && !n.disabled);
  if (fields.length === 0) return;
  const first = fields[0];
  const last = fields[fields.length - 1];
  const active = document.activeElement;
  if (event.shiftKey && active === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && active === last) {
    event.preventDefault();
    first.focus();
  }
}

async function submitNewProject() {
  const errEl = $('#np-error');
  errEl.hidden = true;
  errEl.textContent = '';
  const name = $('#np-name').value.trim();
  if (!name) {
    errEl.textContent = 'A project name is required.';
    errEl.hidden = false;
    return;
  }
  // Description is deliberately gone from the dialog: the profile stage
  // deep-dives the repos anyway, so a hand-written blurb added nothing.
  const description = '';
  const repos = $('#np-repos').value.split('\n').map((s) => s.trim()).filter(Boolean);
  const grid = $('#np-cats-grid');
  const picked = grid
    ? Array.from(grid.querySelectorAll('input:checked')).map((box) => box.value)
    : [];
  const other = $('#np-cats-other');
  const extras = (other ? other.value : '').split(',').map((s) => s.trim()).filter(Boolean);
  let categories = picked.concat(extras.filter((c) => !picked.includes(c)));
  if (categories.length === 0) categories = ['cs.LG'];

  const create = $('#np-create');
  create.disabled = true;
  create.textContent = 'Creating…';
  let res;
  try {
    res = await api('/api/projects', { json: { name, description, repos, categories } });
  } catch (err) {
    errEl.textContent = err.message;
    errEl.hidden = false;
    create.disabled = false;
    create.textContent = 'Create project';
    return;
  }
  closeNewProjectModal();
  await loadProjects();
  const finalName = res && present(res.name) ? String(res.name) : name;
  switchProject(finalName);
  toast('Project created — run it now?', 'success', 12000, {
    label: 'Run now',
    onClick: () => {
      showView('digest');
      startRun('run');
    },
  });
}

/* ======================================================================
 * Repo picker — tick repos from the GitHub CLI accounts on this machine
 * ==================================================================== */

const picker = {
  open: false,
  sel: [],          // ordered repo entries (URLs and local paths), as saved
  data: null,       // GET /api/github/repos
  filter: 'all',    // 'all' or one login
  onDone: null,     // async (entries) => void; throw to keep the dialog open
  returnFocus: null,
};

/** 'https://github.com/O/R/tree/x' -> 'o/r'; local paths -> null. */
function ghKey(source) {
  const m = String(source).match(/github\.com[/:]([^/]+)\/([^/#?]+)/);
  return m ? (m[1] + '/' + m[2].replace(/\.git$/, '')).toLowerCase() : null;
}

function openRepoPicker(options) {
  const backdrop = $('#repo-picker-backdrop');
  if (!backdrop) return; // stale cached index.html
  picker.sel = (options.initial || []).map(String).filter(Boolean);
  picker.onDone = options.onDone;
  picker.filter = 'all';
  picker.returnFocus = document.activeElement || null;
  $('#repo-picker-title').textContent = options.title || 'Repos in this project';
  const save = $('#rp-save');
  save.textContent = save.dataset.label = options.saveLabel || 'Save';
  save.disabled = false;
  $('#rp-search').value = '';
  $('#rp-manual').value = '';
  showPickerError('');
  backdrop.hidden = false;
  picker.open = true;
  renderPickerSelected();
  loadPickerRepos(false);
  $('#rp-search').focus();
}

function closeRepoPicker() {
  const backdrop = $('#repo-picker-backdrop');
  if (backdrop) backdrop.hidden = true;
  picker.open = false;
  picker.onDone = null;
  if (picker.returnFocus && typeof picker.returnFocus.focus === 'function') picker.returnFocus.focus();
  picker.returnFocus = null;
}

function showPickerError(message) {
  const errEl = $('#rp-error');
  errEl.textContent = message || '';
  errEl.hidden = !message;
}

async function loadPickerRepos(refresh) {
  const list = $('#rp-list');
  list.replaceChildren(loadingBlock('Loading your GitHub repos…'));
  $('#rp-accounts').textContent = '';
  $('#rp-filters').replaceChildren();
  try {
    picker.data = await api('/api/github/repos' + (refresh ? '?refresh=true' : ''));
  } catch (err) {
    picker.data = null;
    list.replaceChildren(el('p', { class: 'rp-list-note' }, 'Could not load GitHub repos: ' + err.message));
    return;
  }
  if (!picker.open) return;
  renderPickerAccounts();
  renderPickerList();
}

function renderPickerAccounts() {
  const data = picker.data || {};
  const accounts = Array.isArray(data.accounts) ? data.accounts : [];
  const line = $('#rp-accounts');
  const reload = el('button', { type: 'button', class: 'btn-link', onclick: () => loadPickerRepos(true) }, 'Reload');
  if (!data.available) {
    line.textContent = 'The GitHub CLI (gh) was not found on this machine. You can still add folders and URLs below.';
  } else if (accounts.length === 0) {
    line.replaceChildren('The GitHub CLI is not signed in. Run “gh auth login” in a terminal, then ', reload, '.');
  } else {
    line.replaceChildren('Signed in through the GitHub CLI as ' + accounts.join(' and ') + '. ', reload);
  }
  const filters = $('#rp-filters');
  filters.replaceChildren();
  if (accounts.length > 1) {
    for (const name of ['all'].concat(accounts)) {
      filters.append(el('button', {
        type: 'button',
        class: 'rp-filter',
        'aria-pressed': String(picker.filter === name),
        onclick: () => { picker.filter = name; renderPickerAccounts(); renderPickerList(); },
      }, name === 'all' ? 'All' : name));
    }
  }
}

function pickerHas(key) {
  return picker.sel.some((entry) => ghKey(entry) === key);
}

function renderPickerList() {
  const list = $('#rp-list');
  const data = picker.data;
  if (!data) return;
  const query = $('#rp-search').value.trim().toLowerCase();
  const repos = (Array.isArray(data.repos) ? data.repos : []).filter((repo) => {
    if (picker.filter !== 'all' && !(repo.accounts || []).includes(picker.filter)) return false;
    if (!query) return true;
    return (repo.full_name + ' ' + (repo.description || '')).toLowerCase().includes(query);
  });
  list.replaceChildren();
  for (const message of (data.errors || [])) {
    list.append(el('p', { class: 'rp-list-note' }, 'Could not list repos for ' + message));
  }
  if (repos.length === 0) {
    if (data.available && (data.accounts || []).length) {
      list.append(el('p', { class: 'rp-list-note' }, query ? 'No repos match “' + query + '”.' : 'No repos found.'));
    } else if (!(data.errors || []).length) {
      list.append(el('p', { class: 'rp-list-note' }, 'No GitHub repos to show.'));
    }
    return;
  }
  for (const repo of repos) {
    const key = String(repo.full_name).toLowerCase();
    const box = el('input', { type: 'checkbox', 'aria-label': repo.full_name });
    box.checked = pickerHas(key);
    box.addEventListener('change', () => {
      if (box.checked) {
        if (!pickerHas(key)) picker.sel.push(String(repo.url));
      } else {
        picker.sel = picker.sel.filter((entry) => ghKey(entry) !== key);
      }
      renderPickerSelected();
    });
    let pushed = '';
    const when = repo.pushed_at ? new Date(repo.pushed_at) : null;
    if (when && !Number.isNaN(when.getTime())) {
      pushed = when.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
    }
    list.append(el('label', { class: 'rp-row' },
      box,
      el('span', { class: 'rp-row-main' },
        el('span', { class: 'rp-row-name' }, repo.full_name),
        repo.description ? el('span', { class: 'rp-row-desc', title: repo.description }, repo.description) : null),
      el('span', { class: 'rp-row-meta' },
        repo.private ? el('span', { class: 'rp-badge' }, 'private') : null,
        repo.archived ? el('span', { class: 'rp-badge' }, 'archived') : null,
        pushed)));
  }
}

function renderPickerSelected() {
  const host = $('#rp-selected');
  host.replaceChildren();
  if (picker.sel.length === 0) {
    host.append(el('span', { class: 'rp-selected-empty' }, 'No repos yet. Tick the ones this project should read.'));
    return;
  }
  for (const entry of picker.sel) {
    host.append(el('span', { class: 'rp-chip', title: entry },
      el('span', { class: 'rp-chip-label' }, repoLabel(entry)),
      el('button', {
        type: 'button',
        class: 'rp-chip-x',
        'aria-label': 'Remove ' + repoLabel(entry),
        onclick: () => {
          picker.sel = picker.sel.filter((other) => other !== entry);
          renderPickerSelected();
          renderPickerList();
        },
      }, '×')));
  }
}

function addPickerManual() {
  const input = $('#rp-manual');
  const value = input.value.trim();
  if (!value) return;
  const key = ghKey(value);
  if (!picker.sel.includes(value) && !(key && value.indexOf('/tree/') < 0 && pickerHas(key))) {
    picker.sel.push(value);
  }
  input.value = '';
  renderPickerSelected();
  renderPickerList();
}

async function savePicker() {
  const save = $('#rp-save');
  const done = picker.onDone;
  showPickerError('');
  save.disabled = true;
  save.textContent = 'Saving…';
  try {
    if (done) await done(picker.sel.slice());
  } catch (err) {
    showPickerError(err.message);
    save.disabled = false;
    save.textContent = save.dataset.label || 'Save';
    return;
  }
  closeRepoPicker();
}

/** Keep Tab cycling inside the picker while it is open. */
function trapPickerFocus(event) {
  if (event.key !== 'Tab' || !picker.open) return;
  const fields = Array.from($('#repo-picker-backdrop').querySelectorAll('button, input'))
    .filter((node) => !node.disabled && node.offsetParent !== null);
  if (fields.length === 0) return;
  const first = fields[0];
  const last = fields[fields.length - 1];
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  }
}

/** The strip's button: edit the active project's repo list. */
function editProjectRepos() {
  openRepoPicker({
    title: 'Repos in ' + (activeName() || 'this project'),
    initial: (state.status && state.status.repos) || [],
    onDone: async (repos) => {
      await api('/api/repos', { method: 'PUT', json: { repos } });
      toast('Repos saved. The profile rebuilds on the next run.', 'success', 7000);
      await loadStatus();
      state.loaded.settings = false;
      state.loaded.profile = false;
      if (state.view === 'settings') loadSettings();
      if (state.view === 'profile') loadProfile();
    },
  });
}

/** New-project dialog: fill its repos box from the picker. */
function pickNewProjectRepos() {
  const box = $('#np-repos');
  openRepoPicker({
    title: 'Repos for the new project',
    saveLabel: 'Use these',
    initial: box.value.split('\n').map((line) => line.trim()).filter(Boolean),
    onDone: async (repos) => { box.value = repos.join('\n'); },
  });
}

/** Settings: say whether the GitHub CLI login is in use. */
async function loadGithubCli() {
  const statusEl = $('#gh-cli-status');
  if (!statusEl) return; // stale cached index.html
  let data;
  try {
    data = await api('/api/github/repos');
  } catch (err) {
    statusEl.textContent = 'Could not check the GitHub CLI: ' + err.message;
    return;
  }
  const accounts = (data && data.accounts) || [];
  statusEl.classList.toggle('gh-status-ok', accounts.length > 0);
  if (!data || !data.available) {
    statusEl.textContent = 'GitHub CLI (gh) not found — private repos need a token below.';
  } else if (accounts.length === 0) {
    statusEl.textContent = 'GitHub CLI found but not signed in — run “gh auth login”, or save a token below.';
  } else {
    statusEl.textContent = '✓ Connected through the GitHub CLI as ' + accounts.join(' and ') +
      ' (' + (data.repos || []).length + ' repos). Pick repos with “Add or remove repos” under the header.';
  }
}

/* ======================================================================
 * Consent — one-time approval to use the user's Claude subscription
 * ==================================================================== */

let consentPendingAction = null;
let consentReturnFocus = null;

/** True when the backend refused an action because consent is missing. */
function isConsentError(err) {
  if (!err || err.status !== 403) return false;
  const detail = err.body && typeof err.body === 'object' && typeof err.body.error === 'string'
    ? err.body.error
    : String(err.message || '');
  return /consent/i.test(detail);
}

/**
 * Session-cached consent check. Returns true when the action may proceed.
 * If the check itself fails (older backend / transient error) we proceed —
 * the 403 consent-required handling on the action still guards the real call.
 */
async function haveConsent() {
  if (state.consentGranted) return true;
  let data;
  try {
    data = await api('/api/consent');
  } catch (err) {
    return true;
  }
  if (data && data.granted === true) {
    state.consentGranted = true;
    return true;
  }
  return false;
}

/** Open the consent dialog; `onAllow` runs after consent is recorded. */
function openConsentDialog(onAllow) {
  const backdrop = $('#consent-backdrop');
  if (!backdrop) return;
  consentPendingAction = typeof onAllow === 'function' ? onAllow : null;
  const allow = $('#consent-allow');
  const deny = $('#consent-deny');
  if (allow) { allow.disabled = false; allow.textContent = 'Allow'; }
  if (deny) deny.disabled = false;
  backdrop.hidden = false;
  state.consentOpen = true;
  consentReturnFocus = document.activeElement || null;
  if (allow && typeof allow.focus === 'function') allow.focus();
}

function closeConsentDialog() {
  consentPendingAction = null;
  const backdrop = $('#consent-backdrop');
  if (backdrop) backdrop.hidden = true;
  state.consentOpen = false;
  if (consentReturnFocus && typeof consentReturnFocus.focus === 'function') consentReturnFocus.focus();
  consentReturnFocus = null;
}

/** "Not now" / Esc / backdrop click — close the dialog, run nothing. */
function denyConsent() {
  const allow = $('#consent-allow');
  if (allow && allow.disabled) return; // consent POST in flight
  closeConsentDialog();
}

/** "Allow" — record consent, then resume the action that was blocked. */
async function allowConsent() {
  const allow = $('#consent-allow');
  const deny = $('#consent-deny');
  if (allow) { allow.disabled = true; allow.textContent = 'Allowing…'; }
  if (deny) deny.disabled = true;
  try {
    await api('/api/consent', { method: 'POST' });
  } catch (err) {
    if (allow) { allow.disabled = false; allow.textContent = 'Allow'; }
    if (deny) deny.disabled = false;
    toast('Could not record consent: ' + err.message, 'error');
    return;
  }
  state.consentGranted = true;
  const action = consentPendingAction;
  closeConsentDialog();
  if (action) action();
}

/** Keep Tab cycling inside the consent dialog while it is open. */
function trapConsentFocus(event) {
  if (event.key !== 'Tab' || !state.consentOpen) return;
  const fields = ['consent-deny', 'consent-allow'].map((id) => $('#' + id)).filter((n) => n && !n.disabled);
  if (fields.length === 0) return;
  const first = fields[0];
  const last = fields[fields.length - 1];
  const active = document.activeElement;
  if (event.shiftKey && active === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && active === last) {
    event.preventDefault();
    first.focus();
  }
}

/* ======================================================================
 * Digest timeline
 * ==================================================================== */

async function loadTimeline() {
  const host = $('#timeline');
  if (!host) return;
  closeJargonPopover(false); // its anchor is about to be replaced
  host.replaceChildren(loadingBlock('Loading digest timeline…'));
  let data;
  try {
    data = await api('/api/timeline');
  } catch (err) {
    host.replaceChildren(errorCard('Could not load the timeline', err.message));
    updateLastRunLine(null);
    return;
  }
  const days = data && Array.isArray(data.days) ? data.days : [];
  state.timelineDays = days;
  renderTimeline(days);
  updateLastRunLine(days);
}

function renderTimeline(days) {
  const host = $('#timeline');
  host.replaceChildren();
  if (days.length === 0) {
    host.append(noDigestsCard());
    return;
  }
  for (const day of days) {
    if (!day || typeof day !== 'object') continue;
    host.append(dayGroup(day));
  }
}

function updateLastRunLine(days) {
  const line = $('#last-run-line');
  if (!line) return;
  if (!days) { line.textContent = ''; return; }
  if (days.length === 0) {
    line.textContent = 'No digests yet — run your first one.';
    return;
  }
  const newest = days[0] || {};
  const kept = Number(newest.kept);
  const parts = ['Last digest: ' + dayLabel(newest.date)];
  if (Number.isFinite(kept)) parts.push(kept === 1 ? '1 paper kept' : kept + ' papers kept');
  line.textContent = parts.join(' · ');
}

function noDigestsCard() {
  const card = el('div', { class: 'card empty-state' },
    el('span', { class: 'empty-icon' }, svgIcon(ICON_CHECK)),
    el('h3', null, 'No digests yet'),
    el('p', null, 'Run the pipeline to scan today’s papers and start your timeline.'));
  const btn = el('button', { class: 'btn btn-primary', type: 'button' }, 'Run today’s digest');
  btn.addEventListener('click', () => startRun('run'));
  card.append(el('div', { style: 'margin-top:14px' }, btn));
  return card;
}

function dayGroup(day) {
  const date = present(day.date) ? String(day.date) : '';
  const rail = el('div', { class: 'day-rail' },
    el('div', { class: 'day-rail-inner' },
      el('span', { class: 'day-dot', 'aria-hidden': 'true' }),
      el('div', { class: 'day-label' }, dayLabel(date)),
      present(daySubdate(date)) ? el('div', { class: 'day-date' }, daySubdate(date)) : null,
      dayMeta(day)));

  const cards = el('div', { class: 'day-cards' });
  const items = Array.isArray(day.items) ? day.items : [];
  const legacy = typeof day.legacy_html === 'string' && day.legacy_html.trim() ? day.legacy_html : null;
  if (items.length > 0) {
    // Right-aligned action row at the top of the cards column — level with
    // the day label in the left rail. Structured days only: the report is
    // built from the digest JSON, which legacy markdown-only days lack.
    if (date) {
      const reportLink = el('a', {
        class: 'btn btn-ghost btn-small day-report',
        href: scopedPath('/api/report/' + encodeURIComponent(date)),
        download: '',
        title: 'Download a concise, shareable report of this day (PDF)',
      }, 'Download report');
      cards.append(el('div', { class: 'day-actions' }, reportLink));
    }
    for (const item of items) cards.append(paperCard(item)); // in-day order preserved
  } else if (legacy) {
    const article = el('article', { class: 'card legacy-article' });
    article.innerHTML = legacy; // trusted: rendered by the backend
    cards.append(article);
  } else {
    cards.append(emptyDayRow(day));
  }
  return el('section', { class: 'day-group' }, rail, cards);
}

function dayMeta(day) {
  const kept = Number(day.kept);
  const scanned = Number(day.scanned);
  const bits = [];
  if (Number.isFinite(kept)) bits.push(kept + ' kept');
  if (day.scanned !== null && day.scanned !== undefined && Number.isFinite(scanned)) {
    bits.push(scanned + ' scanned');
  }
  return bits.length ? el('div', { class: 'day-meta' }, bits.join(' · ')) : null;
}

function emptyDayRow(day) {
  const scanned = Number(day.scanned);
  const hasScanned = day.scanned !== null && day.scanned !== undefined && Number.isFinite(scanned);
  const text = hasScanned
    ? 'scanned ' + scanned + ' — nothing cleared the bar'
    : 'nothing cleared the bar';
  return el('div', { class: 'day-empty' }, text);
}

/* ---------- paper cards ---------- */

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
  const published = pick(paper, ['published', 'published_at']) || pick(item, ['published']);
  const pubDate = typeof published === 'string' && /^\d{4}-\d{2}-\d{2}/.test(published)
    ? published.slice(0, 10)
    : null;
  const head = el('header', { class: 'paper-head' },
    el('div', { class: 'paper-title-row' },
      titleEl,
      arxivId ? el('span', { class: 'chip chip-id' }, 'arXiv:' + arxivId) : null,
      pubDate ? el('span', { class: 'chip chip-id', title: 'Publication date' }, 'Published ' + pubDate) : null));

  const authors = pick(paper, ['authors']) || pick(item, ['authors']);
  if (present(authors)) {
    const text = Array.isArray(authors) ? authors.join(', ') : String(authors);
    head.append(el('p', { class: 'paper-authors', title: text }, text));
  }
  card.append(head);

  /* compact score row */
  const meters = el('div', { class: 'meters-row' });
  const meterSpecs = [
    ['Relevance', score10(item, ['relevance', 'relevance_score'])],
    ['Actionability', score10(item, ['actionability', 'actionability_score'])],
    ['Impact/effort', score10(item, ['impact_vs_effort', 'impact_versus_effort', 'impact'])],
  ];
  for (const [label, value] of meterSpecs) {
    if (value === null) continue;
    meters.append(meterMini(label, value));
  }
  if (meters.childElementCount > 0) card.append(meters);

  /* jargon lookup for this item's prose fields (empty map on old items) */
  const jargon = jargonMap(item);

  /* "What's new" — the takeaway, directly under the title/score row.
   * Omitted entirely when the field is absent or empty (old items). */
  const whatsNew = probe(item, ['whats_new', 'whats_new_summary']);
  if (typeof whatsNew === 'string' && whatsNew.trim()) {
    card.append(el('div', { class: 'whats-new' },
      el('span', { class: 'whats-new-label' }, 'What’s new'),
      el('div', { class: 'whats-new-text' }, bullets(whatsNew, jargon))));
  }

  /* "Helps with" chips — what this paper specifically advances */
  const helps = probe(item, ['helps_with', 'helps', 'advances']);
  if (Array.isArray(helps)) {
    const chips = helps.filter(present).map((h) => el('span', { class: 'chip chip-help' }, String(h)));
    if (chips.length > 0) {
      card.append(el('div', { class: 'helps-row' },
        el('span', { class: 'helps-label' }, 'Helps with'),
        chips));
    }
  }

  /* what it is — the lead */
  const what = probe(item, ['what_it_is', 'what', 'description']);
  if (typeof what === 'string' && what.trim()) {
    card.append(el('div', { class: 'paper-lead' }, bullets(what, jargon)));
  }

  /* why it matters */
  const why = probe(item, ['why_it_matters', 'why_it_matters_to_us', 'why_matters', 'why']);
  if (typeof why === 'string' && why.trim()) {
    card.append(el('section', { class: 'paper-section' },
      el('h4', null, 'Why it matters'),
      bullets(why, jargon)));
  }

  /* how to try it — collapsed by default */
  const how = probe(item, ['how_to_try', 'how_to_try_it', 'how_to_apply', 'how']);
  if (typeof how === 'string' && how.trim()) {
    card.append(el('details', { class: 'paper-fold' },
      el('summary', null, 'How to try it'),
      el('div', { class: 'fold-body' }, bullets(how, jargon))));
  }

  /* optional abstract — collapsed */
  const abstract = pick(paper, ['abstract']) || pick(item, ['abstract']);
  if (typeof abstract === 'string' && abstract.trim()) {
    card.append(el('details', { class: 'paper-fold' },
      el('summary', null, 'Abstract'),
      el('div', { class: 'fold-body' }, prose(abstract))));
  }

  /* evidence — collapsed by default */
  const evidence = probe(item, ['evidence', 'why_suggested', 'why_this_was_suggested', 'triage_reason', 'reasons']);
  if (present(evidence)) {
    const body = el('div', { class: 'fold-body evidence' });
    if (Array.isArray(evidence)) {
      body.append(el('ul', { class: 'bullet-list' }, evidence.filter(present).map((line) => el('li', null, String(line)))));
    } else {
      body.append(bullets(String(evidence)));
    }
    card.append(el('details', { class: 'paper-fold' },
      el('summary', null, 'Why this was suggested'),
      body));
  }

  /* footer: links + compact rating */
  const links = [
    ['Abstract', absUrl],
    ['PDF', pdfUrl],
    ['Code', codeUrl],
    ['Project page', projectUrl],
  ].filter(([, url]) => url);
  const foot = el('div', { class: 'paper-foot' });
  if (links.length > 0) {
    foot.append(el('div', { class: 'paper-links' },
      links.map(([label, url]) =>
        el('a', { class: 'btn-link', href: url, target: '_blank', rel: 'noopener noreferrer' }, label))));
  }
  const rating = el('div', { class: 'rating' });
  renderRating(rating, arxivId ? String(arxivId) : null);
  foot.append(rating);
  card.append(foot);

  return card;
}

function meterMini(label, value) {
  const pct = Math.round((value / 10) * 100);
  const fill = el('div', { class: 'meter-fill' });
  fill.style.width = pct + '%';
  return el('div', {
    class: 'meter meter-mini',
    role: 'img',
    'aria-label': label + ': ' + fmtScore(value) + ' out of 10',
  },
    el('span', { class: 'meter-label' }, label),
    el('div', { class: 'meter-track' }, fill),
    el('span', { class: 'meter-value' }, fmtScore(value)));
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
    const remove = el('button', {
      class: 'btn btn-ghost btn-small', type: 'button',
      title: 'Remove this rating — the paper goes back to unrated',
    }, 'Remove');
    remove.addEventListener('click', async () => {
      remove.disabled = true;
      try {
        await api('/api/rate', { json: { arxiv_id: arxivId, verdict: 'clear' } });
        clearRating(arxivId);
        renderRating(host, arxivId);
        toast('Rating removed', 'info');
        if (state.loaded.settings) loadMemory();
      } catch (err) {
        remove.disabled = false;
        toast('Could not remove rating: ' + err.message, 'error');
      }
    });
    host.append(recorded);
    if (existing.note) host.append(el('span', { class: 'rating-note', title: existing.note }, '“' + existing.note + '”'));
    host.append(change);
    host.append(remove);
    return;
  }

  host.append(el('span', { class: 'rating-prompt' }, 'Rate'));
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
 * Run (button lives on the digest page; bar shows a passive status dot)
 * ==================================================================== */

const RUN_POLL_MS = 1500;
let pollTimer = null;
let pollFailures = 0;
let lastRunLogData = null; // most recent /api/run/log payload (for topbar text)

function setRunningUI(running) {
  state.running = running;
  const barStatus = $('#topbar-status');
  if (barStatus) barStatus.hidden = !running;
  const runBtn = $('#run-today');
  if (runBtn) {
    runBtn.disabled = running;
    runBtn.textContent = running ? 'Running…' : 'Run today’s digest';
  }
  const status = $('#run-status');
  if (status) status.hidden = !running;
  const statusText = $('#run-status-text');
  if (statusText) {
    statusText.textContent = state.runKind === 'profile'
      ? 'Rebuilding the project profile…'
      : 'Pipeline is running…';
  }
  const stopBtn = $('#run-stop');
  if (stopBtn) stopBtn.hidden = !running;
  if (!running) setStoppingUI(false);
  const logWrap = $('#run-log-wrap');
  if (logWrap && running) {
    logWrap.hidden = false;
    logWrap.open = true;
  }
  const rebuild = $('#profile-rebuild');
  if (rebuild) rebuild.disabled = running;
}

/** Stop requested (via our button OR seen as stopping:true from the poller) —
 * disable the Stop button and flip the status texts until the run ends. */
function setStoppingUI(stopping) {
  state.stopping = !!stopping;
  const stopBtn = $('#run-stop');
  if (stopBtn) {
    stopBtn.disabled = state.stopping;
    stopBtn.textContent = state.stopping ? 'Stopping…' : 'Stop';
  }
  if (state.stopping) {
    const statusText = $('#run-status-text');
    if (statusText) statusText.textContent = 'Stopping — finishing the current stage…';
  }
  if (state.running) setBarStatusText(lastRunLogData);
}

function setBarStatusText(data) {
  const textEl = $('#topbar-status-text');
  if (!textEl) return;
  const verb = state.stopping || (data && data.stopping) ? 'stopping' : 'running';
  const proj = data && present(data.project) ? String(data.project) : null;
  const mine = activeName();
  textEl.textContent = proj && mine && proj !== mine ? verb + ' ' + proj + '…' : verb + '…';
}

/** Stop button — the run halts at the next stage boundary (in-flight LLM
 * batch finishes first); nothing is written, nothing is marked seen. */
async function stopRun() {
  if (state.stopping) return;
  const stopBtn = $('#run-stop');
  if (stopBtn) stopBtn.disabled = true; // no double POST while in flight
  try {
    await api('/api/run/stop', { method: 'POST' }); // project-scoped like /api/run
  } catch (err) {
    if (err.status === 409) {
      toast('no run in progress', 'error');
      if (state.running) {
        // UI thought a run was live — resync from /api/run/log right now
        clearTimeout(pollTimer);
        pollRunLog();
      } else {
        loadStatus();
      }
    } else {
      toast('Could not stop the run: ' + err.message, 'error');
    }
    if (stopBtn && !state.stopping) stopBtn.disabled = false;
    return;
  }
  setStoppingUI(true); // 202 — the poller's stopping:true may also arrive first
}

async function startRun(kind) {
  if (state.running) {
    toast('A run is already in progress', 'info');
    if (state.view !== 'digest') showView('digest');
    return;
  }
  if (!(await haveConsent())) {
    openConsentDialog(() => startRun(kind));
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
    if (isConsentError(err)) {
      // race: consent was missing or revoked server-side after our check
      state.consentGranted = false;
      openConsentDialog(() => startRun(kind));
    } else if (err.status === 409) {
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

/* Polling only happens while a run is live (started here or discovered via
 * /api/status on load) — it stops as soon as /api/run/log reports idle. */
function beginPolling(kind) {
  state.runKind = kind || 'run';
  setRunningUI(true);
  setStoppingUI(false); // fresh attach — the first poll re-flags stopping runs
  const result = $('#run-result');
  if (result) result.hidden = true;
  const usageLine = $('#run-usage-line');
  if (usageLine) usageLine.hidden = true;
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
  lastRunLogData = data || null;
  renderRunLog(data && data.lines);
  // escalate only — never flip Stopping… back to Stop while the run is live
  // (our 202 handler may have set it before this poll response arrived)
  if (data && data.running && data.stopping) setStoppingUI(true);
  setBarStatusText(data);
  if (data && data.running) {
    pollTimer = setTimeout(pollRunLog, RUN_POLL_MS);
  } else {
    finishRun(data ? data.result : null, data ? data.usage : null);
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
  if (atBottom) box.scrollTop = box.scrollHeight;
}

function finishRun(result, usage) {
  const kind = state.runKind || 'run';
  state.runKind = null;
  setRunningUI(false);

  const text = typeof result === 'string' ? result.trim() : '';
  // "cancelled:" results (run stopped on request) are neutral, never errors —
  // check the prefix first so keywords inside the message can't misclassify
  const isCancelled = /^cancelled\b/i.test(text);
  const isError = !isCancelled
    && /\b(error|errored|fail|failed|failure|exception|traceback|aborted)\b/i.test(text);
  renderRunResult(kind, text, isCancelled ? 'stopped' : (isError ? 'error' : 'success'));
  renderRunUsage(usage);

  loadStatus();

  if (kind === 'profile') {
    state.loaded.profile = false;
    if (state.view === 'profile') loadProfile();
  } else if (state.view === 'digest') {
    loadTimeline(); // new papers appear at the top of the timeline
  } else {
    state.digestsStale = true;
  }
  if (state.view === 'settings') loadUsage(); // reflect this run's consumption immediately

  if (isCancelled) toast(kind === 'profile' ? 'Profile rebuild stopped' : 'Run stopped', 'info');
  else if (isError) toast(kind === 'profile' ? 'Profile rebuild failed' : 'Run finished with an error', 'error');
  else toast(kind === 'profile' ? 'Profile rebuilt' : 'Digest run finished', 'success');
}

/** status: 'success' | 'error' | 'stopped' (neutral — run cancelled on request). */
function renderRunResult(kind, text, status) {
  const box = $('#run-result');
  if (!box) return;
  box.replaceChildren();
  box.className = 'run-result ' + status;
  if (status === 'stopped') {
    box.append(el('span', { class: 'result-msg' },
      'Run stopped — nothing was written; papers will be retried next run.'));
    const detail = text.replace(/^cancelled:?\s*/i, '').trim();
    if (detail) box.append(el('span', { class: 'result-detail' }, detail));
    box.hidden = false;
    return;
  }
  const fallback = kind === 'profile' ? 'Profile rebuild complete.' : 'Run complete.';
  box.append(el('span', { class: 'result-msg' }, text || fallback));
  box.hidden = false;
}

/** Per-run consumption line under the run result — calls + tokens lead,
 * API-equivalent cost is a demoted aside. Hidden for null AND all-zero
 * usage (the backend sends all-zeros when the log exists but the run
 * appended nothing). */
function renderRunUsage(usage) {
  const line = $('#run-usage-line');
  if (!line) return;
  const agg = usageAgg(usage);
  if (!usage || typeof usage !== 'object'
      || (agg.calls === 0 && agg.tokens === 0 && agg.cost === 0)) {
    line.hidden = true;
    line.replaceChildren();
    return;
  }
  line.replaceChildren(
    el('span', { class: 'run-usage-main' },
      'This run: ' + agg.calls + (agg.calls === 1 ? ' call' : ' calls')
      + ' · ' + fmtTokens(agg.tokens) + ' tokens'),
    el('span', { class: 'usage-cost' }, fmtCost(agg.cost) + ' API-equivalent'));
  line.hidden = false;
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
    if (state.running) toast('Follow progress on the Digest page', 'info');
  }, 600);
}

/* ======================================================================
 * Settings view
 * ==================================================================== */

async function loadSettings() {
  state.loaded.settings = true;
  loadTuning();
  loadGithubCli();
  loadGithubToken();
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

/* ---------- tuning panel: the day-to-day knobs as real controls ---------- */

const TUNABLES = [
  { key: 'filter.triage_threshold', label: 'Triage threshold', type: 'range', min: 0, max: 10 },
  { key: 'filter.min_relevance', label: 'Min relevance', type: 'range', min: 0, max: 10 },
  { key: 'filter.min_actionability', label: 'Min actionability', type: 'range', min: 0, max: 10 },
  { key: 'arxiv.lookback_days', label: 'Lookback (days)', type: 'range', min: 1, max: 14 },
  { key: 'filter.max_items', label: 'Papers per digest', type: 'number', min: 1, max: 20 },
  { key: 'arxiv.max_results', label: 'Fetch cap per run', type: 'number', min: 50, max: 2000 },
  { key: 'profile.max_age_hours', label: 'Profile max age (h)', type: 'number', min: 1, max: 168 },
  { key: 'models.backend', label: 'Claude backend', type: 'select',
    options: [['auto', 'Auto'], ['claude-code', 'Claude login'], ['api', 'API key']] },
  { key: 'sources.hf_daily_papers', label: 'HF daily-papers feed', type: 'toggle' },
  { key: 'profile.pull_repos', label: 'Git-pull repos before profiling', type: 'toggle' },
];

function renderTuning(values) {
  const grid = $('#tuning-grid');
  if (!grid) return; // stale cached index.html
  grid.replaceChildren();
  for (const spec of TUNABLES) {
    const value = values[spec.key];
    const id = 'tune-' + spec.key.replace(/\./g, '-');
    if (spec.type === 'range') {
      const out = el('output', { class: 'tune-val' }, String(value));
      const slider = el('input', { type: 'range', id, min: spec.min, max: spec.max, step: 1 });
      slider.value = value;
      slider.dataset.key = spec.key;
      slider.addEventListener('input', () => { out.textContent = slider.value; });
      grid.append(el('div', { class: 'tune-row' },
        el('label', { for: id }, spec.label),
        el('div', { class: 'tune-inline' }, slider, out)));
      continue;
    }
    if (spec.type === 'toggle') {
      const box = el('input', { type: 'checkbox', id });
      box.checked = Boolean(value);
      box.dataset.key = spec.key;
      grid.append(el('label', { class: 'tune-row tune-toggle', for: id },
        box, el('span', null, spec.label)));
      continue;
    }
    let control;
    if (spec.type === 'number') {
      control = el('input', { type: 'number', id, min: spec.min, max: spec.max, step: 1, class: 'tune-num' });
      control.value = value;
    } else if (spec.type === 'time') {
      control = el('input', { type: 'time', id, class: 'tune-num' });
      control.value = value || '';
    } else { // select
      control = el('select', { id, class: 'tune-num' },
        spec.options.map(([v, label]) => {
          const opt = el('option', { value: v }, label);
          if (v === value) opt.selected = true;
          return opt;
        }));
    }
    control.dataset.key = spec.key;
    grid.append(el('div', { class: 'tune-row' }, el('label', { for: id }, spec.label), control));
  }
  renderScheduleControls(grid, values);
}

const WEEKDAY_LABELS = [
  ['monday', 'Monday'], ['tuesday', 'Tuesday'], ['wednesday', 'Wednesday'],
  ['thursday', 'Thursday'], ['friday', 'Friday'], ['saturday', 'Saturday'],
  ['sunday', 'Sunday'],
];

/** Schedule = three linked controls: Off / Every day / Once a week, the run
 * time, and (for weekly) the day. Collected by saveTuning, not data-key. */
function renderScheduleControls(grid, values) {
  const time = values['schedule.daily_at'];
  const mode = !time ? 'off' : (values['schedule.frequency'] === 'weekly' ? 'weekly' : 'daily');

  const modeSel = el('select', { id: 'tune-schedule-mode', class: 'tune-num' },
    [['off', 'Off'], ['daily', 'Every day'], ['weekly', 'Once a week']].map(([v, label]) => {
      const opt = el('option', { value: v }, label);
      if (v === mode) opt.selected = true;
      return opt;
    }));

  const timeInput = el('input', { type: 'time', id: 'tune-schedule-time', class: 'tune-num' });
  timeInput.value = time || '07:30';

  const daySel = el('select', { id: 'tune-schedule-day', class: 'tune-num' },
    WEEKDAY_LABELS.map(([v, label]) => {
      const opt = el('option', { value: v }, label);
      if (v === (values['schedule.weekday'] || 'monday')) opt.selected = true;
      return opt;
    }));

  const sync = () => {
    timeInput.disabled = modeSel.value === 'off';
    daySel.disabled = modeSel.value !== 'weekly';
  };
  modeSel.addEventListener('change', sync);
  sync();

  grid.append(
    el('div', { class: 'tune-row' }, el('label', { for: 'tune-schedule-mode' }, 'Scheduled runs'), modeSel),
    el('div', { class: 'tune-row' }, el('label', { for: 'tune-schedule-time' }, 'Run time'), timeInput),
    el('div', { class: 'tune-row' }, el('label', { for: 'tune-schedule-day' }, 'Day of week'), daySel),
  );
}

/* ---------- GitHub access token (settings) ---------- */

async function loadGithubToken() {
  const statusEl = $('#gh-token-status');
  const removeBtn = $('#gh-token-remove');
  if (!statusEl) return; // stale cached index.html
  let data;
  try {
    data = await api('/api/github-token');
  } catch (err) {
    statusEl.textContent = 'Could not check token status: ' + err.message;
    return;
  }
  if (removeBtn) removeBtn.hidden = !(data && data.stored);
  const active = Boolean(data && data.set);
  statusEl.classList.toggle('gh-status-ok', active);
  if (!active) {
    statusEl.textContent =
      'No token set — public repos work at a low rate limit; private repos need a token.';
    return;
  }
  if (data.source === 'env') {
    statusEl.textContent =
      '✓ Using the ' + data.env_var + ' environment variable (' + data.masked + ')' +
      (data.stored ? ' — it overrides the token saved here.' : '.');
  } else {
    statusEl.textContent =
      '✓ Token saved (' + data.masked + ') — stored on this machine only and in use.';
  }
}

async function saveGithubToken() {
  const input = $('#gh-token-input');
  const errEl = $('#gh-token-error');
  const btn = $('#gh-token-save');
  if (!input) return;
  if (errEl) { errEl.hidden = true; errEl.textContent = ''; }
  const token = input.value.trim();
  if (!token) {
    if (errEl) { errEl.textContent = 'Paste a token first.'; errEl.hidden = false; }
    return;
  }
  if (btn) { btn.disabled = true; btn.textContent = 'Verifying…'; }
  try {
    const res = await api('/api/github-token', { method: 'PUT', json: { token } });
    input.value = '';
    toast('GitHub token ' + ((res && res.detail) || 'saved'), 'success', 6000);
    loadGithubToken();
  } catch (err) {
    if (errEl) { errEl.textContent = err.message; errEl.hidden = false; }
    else toast('Could not save token: ' + err.message, 'error');
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Save token'; }
  }
}

async function removeGithubToken() {
  try {
    await api('/api/github-token', { method: 'DELETE' });
    toast('GitHub token removed', 'info');
    loadGithubToken();
  } catch (err) {
    toast('Could not remove token: ' + err.message, 'error');
  }
}

async function loadTuning() {
  const grid = $('#tuning-grid');
  if (!grid) return;
  try {
    const data = await api('/api/config/values');
    renderTuning(data && data.values ? data.values : {});
  } catch (err) {
    grid.replaceChildren(el('p', { class: 'muted' }, 'Could not load settings: ' + err.message));
  }
}

async function saveTuning() {
  const grid = $('#tuning-grid');
  const errEl = $('#tuning-error');
  const btn = $('#tuning-save');
  if (!grid) return;
  if (errEl) { errEl.hidden = true; errEl.textContent = ''; }
  const values = {};
  for (const node of grid.querySelectorAll('[data-key]')) {
    const key = node.dataset.key;
    if (node.type === 'checkbox') values[key] = node.checked;
    else if (node.type === 'range' || node.type === 'number') values[key] = Number(node.value);
    else if (node.type === 'time') values[key] = node.value || null;
    else values[key] = node.value;
  }
  const modeSel = $('#tune-schedule-mode');
  if (modeSel) {
    if (modeSel.value === 'off') {
      values['schedule.daily_at'] = null;
    } else {
      const timeInput = $('#tune-schedule-time');
      values['schedule.daily_at'] = (timeInput && timeInput.value) || '07:30';
      values['schedule.frequency'] = modeSel.value;
      if (modeSel.value === 'weekly') {
        const daySel = $('#tune-schedule-day');
        values['schedule.weekday'] = daySel ? daySel.value : 'monday';
      }
    }
  }
  if (btn) { btn.disabled = true; btn.textContent = 'Saving…'; }
  try {
    await api('/api/config/values', { json: { values }, method: 'PATCH' });
    toast('Settings saved', 'success');
    state.loaded.settings = false; // the yaml underneath changed
    loadSettings();
    loadStatus(); // the schedule may have changed
  } catch (err) {
    if (errEl) { errEl.textContent = err.message; errEl.hidden = false; }
    else toast('Could not save settings: ' + err.message, 'error');
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Save tuning'; }
  }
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

/* ---------- Claude usage panel ---------- */

/** Human token count: 950 → "950", 142000 → "142k", 2340000 → "2.3M". */
function fmtTokens(value) {
  const num = Number(value);
  if (!Number.isFinite(num) || num <= 0) return '0';
  const scaled = (v, suffix) =>
    (v >= 100 ? String(Math.round(v)) : v.toFixed(1).replace(/\.0$/, '')) + suffix;
  if (num < 1000) return String(Math.round(num));
  if (num < 1000000) return scaled(num / 1000, 'k');
  return scaled(num / 1000000, 'M');
}

/** API-equivalent cost estimate: 1.234 → "~$1.23". */
function fmtCost(value) {
  const num = Number(value);
  return '~$' + (Number.isFinite(num) ? num : 0).toFixed(2);
}

/** Normalize an AGG object ({calls, input_tokens, output_tokens, cost_usd, by_model}). */
function usageAgg(raw) {
  const obj = raw && typeof raw === 'object' ? raw : {};
  return {
    calls: Number(obj.calls) || 0,
    tokens: (Number(obj.input_tokens) || 0) + (Number(obj.output_tokens) || 0),
    cost: Number(obj.cost_usd) || 0,
    byModel: obj.by_model && typeof obj.by_model === 'object' ? obj.by_model : {},
  };
}

async function loadUsage() {
  const host = $('#usage-body');
  if (!host) return;
  let data;
  try {
    data = await api('/api/usage'); // global endpoint — deliberately never project-scoped
  } catch (err) {
    host.replaceChildren(el('p', { class: 'muted' }, 'Could not load usage: ' + err.message));
    return;
  }
  host.replaceChildren(renderUsage(data || {}));
}

function renderUsage(data) {
  const windowAgg = usageAgg(data.window);
  const todayAgg = usageAgg(data.today);
  const allAgg = usageAgg(data.all_time);
  const note = present(data.note) ? String(data.note) : null;
  const wrap = el('div', { class: 'usage-wrap' });

  if (windowAgg.calls === 0 && todayAgg.calls === 0 && allAgg.calls === 0) {
    wrap.append(el('p', { class: 'usage-empty' }, 'No subscription calls recorded yet.'));
    if (note) wrap.append(el('p', { class: 'usage-note' }, note));
    return wrap;
  }

  const hours = Number(data.window_hours);
  const windowBlock = usageBlock(
    'Current ' + (Number.isFinite(hours) && hours > 0 ? hours : 5) + 'h window', windowAgg);
  const models = usageMiniTable('Model', windowAgg.byModel);
  if (models) windowBlock.append(models);

  wrap.append(el('div', { class: 'usage-grid' },
    windowBlock,
    usageBlock('Today', todayAgg),
    usageBlock('All time', allAgg)));

  const projects = data.by_project && typeof data.by_project === 'object' ? data.by_project : {};
  if (Object.keys(projects).length > 1) {
    const table = usageMiniTable('Project', projects);
    if (table) {
      table.classList.add('usage-project-table');
      wrap.append(el('div', { class: 'usage-projects' },
        el('h3', { class: 'usage-subhead' }, 'By project'),
        table));
    }
  }

  if (note) wrap.append(el('p', { class: 'usage-note' }, note));
  return wrap;
}

/** One stat block: calls + tokens are the primary figures (the user pays by
 * subscription, not tokens); the API-equivalent cost is a muted aside. */
function usageBlock(title, agg) {
  const figure = (value, label) => el('div', { class: 'stat usage-figure' },
    el('span', { class: 'stat-value' }, value),
    el('span', { class: 'stat-label' }, label));
  return el('div', { class: 'usage-block' },
    el('h3', { class: 'usage-block-title' }, title),
    el('div', { class: 'usage-figures' },
      figure(agg.calls.toLocaleString(), agg.calls === 1 ? 'call' : 'calls'),
      figure(fmtTokens(agg.tokens), 'tokens')),
    el('p', { class: 'usage-cost' }, fmtCost(agg.cost) + ' API-equivalent'));
}

/** Mini-table over {name: {calls, input_tokens, output_tokens, cost_usd}}.
 * Sorted by tokens (not cost — dollar figures never lead); ~$ column demoted. */
function usageMiniTable(nameHeader, entries) {
  const names = Object.keys(entries || {});
  if (names.length === 0) return null;
  const rows = names
    .map((name) => ({ name, agg: usageAgg(entries[name]) }))
    .sort((a, b) => (b.agg.tokens - a.agg.tokens) || (b.agg.calls - a.agg.calls) || (b.agg.cost - a.agg.cost));
  return el('table', { class: 'usage-model-table' },
    el('thead', null, el('tr', null,
      el('th', { class: 'usage-name-col' }, nameHeader),
      el('th', null, 'Calls'),
      el('th', null, 'Tokens'),
      el('th', { class: 'usage-cost-col' }, '~$'))),
    el('tbody', null, rows.map((row) =>
      el('tr', null,
        el('td', { class: 'usage-name-col' }, row.name),
        el('td', null, row.agg.calls.toLocaleString()),
        el('td', null, fmtTokens(row.agg.tokens)),
        el('td', { class: 'usage-cost-col' }, fmtCost(row.agg.cost))))));
}

/* ======================================================================
 * Global events + init
 * ==================================================================== */

function onDocumentClick(event) {
  const target = event ? event.target : null;
  const within = (node) => node && target && typeof node.contains === 'function' && node.contains(target);
  // jargon popover: clicks outside it (and outside its anchor term) dismiss it;
  // clicking the anchor itself is the toggle's job, not ours
  if (jargonPop && !within(jargonPop.node) && !within(jargonPop.anchor)) {
    closeJargonPopover(false);
  }
  if (!state.menuOpen) return;
  const menu = $('#project-menu');
  const btn = $('#project-menu-btn');
  if (within(menu) || within(btn) || target === menu || target === btn) return;
  closeProjectMenu();
}

function onDocumentKeydown(event) {
  if (event.key === 'Escape') {
    if (jargonPop) closeJargonPopover(true); // focus returns to the term
    else if (state.consentOpen) denyConsent();
    else if (picker.open) closeRepoPicker();
    else if (state.modalOpen) closeNewProjectModal();
    else if (state.menuOpen) closeProjectMenu();
  }
}

function init() {
  document.querySelectorAll('.tab').forEach((tab) => {
    tab.addEventListener('click', () => showView(tab.dataset.view));
  });
  window.addEventListener('hashchange', () => showView(location.hash.slice(1)));

  $('#run-today').addEventListener('click', () => startRun('run'));
  const stopBtn = $('#run-stop'); // guarded: a stale cached index.html may lack it
  if (stopBtn) stopBtn.addEventListener('click', stopRun);
  $('#config-save').addEventListener('click', saveConfig);
  const tuningSave = $('#tuning-save');
  if (tuningSave) tuningSave.addEventListener('click', saveTuning);

  /* GitHub token card (guarded: a stale cached index.html may lack it) */
  const ghSave = $('#gh-token-save');
  if (ghSave) ghSave.addEventListener('click', saveGithubToken);
  const ghRemove = $('#gh-token-remove');
  if (ghRemove) ghRemove.addEventListener('click', removeGithubToken);
  const ghInput = $('#gh-token-input');
  if (ghInput) {
    ghInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') saveGithubToken();
    });
  }

  /* project dropdown */
  $('#project-menu-btn').addEventListener('click', toggleProjectMenu);
  document.addEventListener('click', onDocumentClick);
  document.addEventListener('keydown', onDocumentKeydown);

  /* inline project rename (guarded: a stale cached index.html may lack it) */
  const renameBtn = $('#project-rename-btn');
  if (renameBtn) renameBtn.addEventListener('click', startRenameProject);
  const renameForm = $('#project-rename-form');
  if (renameForm) {
    renameForm.addEventListener('submit', (e) => {
      e.preventDefault();
      submitRenameProject();
    });
    const renameInput = $('#project-rename-input');
    renameInput.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') endRenameProject();
    });
    renameInput.addEventListener('blur', endRenameProject); // click-away cancels
  }

  /* jargon popover dismissal on any timeline/page scroll (capture: inner panes too) */
  document.addEventListener('scroll', onAnyScroll, true);

  /* new-project modal */
  const backdrop = $('#modal-backdrop');
  backdrop.addEventListener('click', (e) => { if (e.target === backdrop) closeNewProjectModal(); });
  backdrop.addEventListener('keydown', trapModalFocus);
  $('#new-project-form').addEventListener('submit', (e) => {
    e.preventDefault();
    submitNewProject();
  });
  $('#np-cancel').addEventListener('click', closeNewProjectModal);

  /* repo picker (guarded: a stale cached index.html may lack it) */
  const pickerBackdrop = $('#repo-picker-backdrop');
  if (pickerBackdrop) {
    pickerBackdrop.addEventListener('click', (e) => { if (e.target === pickerBackdrop) closeRepoPicker(); });
    pickerBackdrop.addEventListener('keydown', trapPickerFocus);
    $('#rp-search').addEventListener('input', renderPickerList);
    $('#rp-search').addEventListener('keydown', (e) => { if (e.key === 'Enter') e.preventDefault(); });
    $('#rp-manual-form').addEventListener('submit', (e) => { e.preventDefault(); addPickerManual(); });
    $('#rp-cancel').addEventListener('click', closeRepoPicker);
    $('#rp-save').addEventListener('click', savePicker);
    const editBtn = $('#repo-edit-btn');
    if (editBtn) editBtn.addEventListener('click', editProjectRepos);
    const npPick = $('#np-pick-repos');
    if (npPick) npPick.addEventListener('click', pickNewProjectRepos);
  }

  /* consent dialog */
  const consentBackdrop = $('#consent-backdrop');
  consentBackdrop.addEventListener('click', (e) => { if (e.target === consentBackdrop) denyConsent(); });
  consentBackdrop.addEventListener('keydown', trapConsentFocus);
  $('#consent-allow').addEventListener('click', allowConsent);
  $('#consent-deny').addEventListener('click', denyConsent);

  updateBrand();
  showView(location.hash.slice(1) || 'digest');
  loadProjects();
  loadStatus();
  loadTimeline();
}

document.addEventListener('DOMContentLoaded', init);
