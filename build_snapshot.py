"""Freeze the Research Digest web UI into one shareable, read-only HTML file.

Usage:
    .venv/bin/python build_snapshot.py                # uses ./config.yaml
    .venv/bin/python build_snapshot.py --config path/to/config.yaml --out snap.html

Captures the app's GET API responses in-process (FastAPI TestClient — no
server needs to be running, no LLM calls, no network), then assembles a
single self-contained HTML file: the app's own stylesheet and markup, the
captured data embedded as JSON, and app.js patched so every read serves from
the embedded data and every action (run, rate, save) fails with a polite
"read-only snapshot" message. The output opens from a double-click, an email
attachment, or any static host.

Needs the dev extras for TestClient:  pip install -e ".[dev]"
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

import research_digest
from research_digest.webapp import create_app

STATIC = Path(research_digest.__file__).parent / "static"

ENDPOINTS = [
    "/api/status", "/api/timeline", "/api/profile", "/api/memory",
    "/api/projects", "/api/consent", "/api/usage", "/api/run/log", "/api/config",
    "/api/config/values", "/api/github-token",
]


def capture(config_path: Path) -> dict:
    """All GET responses the UI renders from, keyed by API path."""
    client = TestClient(create_app(config_path, start_scheduler=False))
    snapshot: dict = {}
    for endpoint in ENDPOINTS:
        resp = client.get(endpoint)
        resp.raise_for_status()
        snapshot[endpoint] = resp.json()
    return snapshot


def _brace_block(text: str, open_idx: int) -> str:
    """Content between the brace at open_idx and its matching close brace."""
    assert text[open_idx] == "{"
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i]
    raise ValueError("unbalanced braces in style.css")


def _theme_bridge(style: str) -> str:
    """Duplicate the app's token blocks under [data-theme=…] selectors so a
    host page's explicit theme toggle (e.g. claude.ai artifacts) overrides
    the OS color scheme in both directions."""
    light = _brace_block(style, style.index("{", style.index(":root")))
    dark_media = style.index("@media (prefers-color-scheme: dark)")
    dark = _brace_block(style, style.index("{", style.index(":root", dark_media)))
    return f"""
/* ---- snapshot-only: an explicit data-theme wins over the OS scheme ---- */
:root[data-theme="light"] {{{light}}}
:root[data-theme="dark"] {{{dark}}}
:root[data-theme="light"] .btn-primary {{ color: #fff; }}
:root[data-theme="dark"] .btn-primary {{ color: #0b1524; }}
:root[data-theme="dark"] .btn-primary:hover {{ background: var(--accent-strong); }}

.snapshot-note {{
  display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap;
  margin: 0 0 18px;
  padding: 10px 14px;
  background: var(--warn-tint);
  color: var(--warn-text);
  border: 1px solid var(--border);
  border-radius: var(--radius-s);
  font-size: 13.5px;
}}
.snapshot-note strong {{ font-weight: 650; }}
"""


SNAPSHOT_API = """const __SNAPSHOT = window.__SNAPSHOT__ || {};
async function api(path, options) {
  const opts = Object.assign({}, options || {});
  const method = String(opts.method || (opts.json !== undefined ? 'POST' : 'GET')).toUpperCase();
  if (method !== 'GET') {
    throw new ApiError('Read-only snapshot — actions are disabled here.', 405, null);
  }
  const clean = String(path).split('?')[0];
  if (Object.prototype.hasOwnProperty.call(__SNAPSHOT, clean)) {
    return JSON.parse(JSON.stringify(__SNAPSHOT[clean]));
  }
  throw new ApiError('Read-only snapshot — this data was not captured.', 404, null);
}

"""

EXTRAS = """
document.addEventListener('DOMContentLoaded', function () {
  setTimeout(function () {
    ['run-today', 'run-stop', 'config-save', 'np-create', 'consent-allow'].forEach(function (id) {
      var b = document.getElementById(id);
      if (b) { b.disabled = true; b.title = 'Disabled in read-only snapshot'; }
    });
    var ta = document.getElementById('config-yaml');
    if (ta) ta.setAttribute('readonly', 'readonly');
  }, 500);
});
"""


def assemble(snapshot: dict, *, standalone: bool = True) -> str:
    """One HTML document (or, with standalone=False, a headless fragment for
    hosts that provide their own <html>/<head>/<body> skeleton)."""
    style = (STATIC / "style.css").read_text(encoding="utf-8")
    appjs = (STATIC / "app.js").read_text(encoding="utf-8")
    index = (STATIC / "index.html").read_text(encoding="utf-8")

    # Patch 1: api() serves GETs from the embedded snapshot, rejects writes.
    api_start = appjs.index("async function api(path, options) {")
    api_end = appjs.index("/**\n * toast(message", api_start)
    appjs = appjs[:api_start] + SNAPSHOT_API + appjs[api_end:]

    # Patch 2: history.replaceState can throw in sandboxed iframes.
    old_nav = "if (location.hash !== '#' + name) history.replaceState(null, '', '#' + name);"
    new_nav = ("if (location.hash !== '#' + name) { "
               "try { history.replaceState(null, '', '#' + name); } catch (err) { /* sandboxed */ } }")
    assert old_nav in appjs, "app.js navigation line moved; update build_snapshot.py"
    appjs = appjs.replace(old_nav, new_nav)

    # Body markup: everything inside <body> except the app.js script tag.
    body = index.split("<body>", 1)[1]
    body = body.split('<script src="/static/app.js" defer></script>', 1)[0]

    captured_at = datetime.now().strftime("%Y-%m-%d %H:%M ") + time.strftime("%Z")
    banner = (
        '\n    <div class="snapshot-note" role="note">\n'
        "      <strong>Read-only snapshot</strong>\n"
        f"      <span>Captured {captured_at} from the local Research Digest UI. "
        "Browsing and links work; runs, ratings, and saves are disabled.</span>\n"
        "    </div>\n"
    )
    marker = '<main class="container">'
    assert marker in body, "index.html main container moved; update build_snapshot.py"
    body = body.replace(marker, marker + banner, 1)

    # JSON inside <script>: neutralize '</' so '</script>' can't terminate it.
    data_js = "window.__SNAPSHOT__ = " + json.dumps(snapshot).replace("</", "<\\/") + ";"

    core = (
        "<title>Research Digest — Snapshot</title>\n"
        "<style>\n" + style + _theme_bridge(style) + "</style>\n\n"
        + body
        + "\n<script>\n" + data_js + "\n</script>\n"
        + "<script>\n" + appjs + EXTRAS + "</script>\n"
    )
    if not standalone:
        return core
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<meta name=\"color-scheme\" content=\"light dark\">\n"
        "</head>\n<body>\n" + core + "</body>\n</html>\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config.yaml", help="project config (default: ./config.yaml)")
    parser.add_argument("--out", default="digest-snapshot.html", help="output file (default: ./digest-snapshot.html)")
    parser.add_argument("--fragment", action="store_true",
                        help="omit the <html>/<head>/<body> skeleton (for hosts that add their own)")
    args = parser.parse_args()

    snapshot = capture(Path(args.config))
    out = Path(args.out)
    out.write_text(assemble(snapshot, standalone=not args.fragment), encoding="utf-8")
    days = snapshot["/api/timeline"].get("days", [])
    print(f"Captured {len(ENDPOINTS)} endpoints ({len(days)} timeline day(s)).")
    print(f"Wrote {out} ({out.stat().st_size:,} bytes) — open it in a browser or share the file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
