"""Peer-shareable one-day report: compact HTML, rendered to PDF when Chrome
is available. Fed by the same merged day dicts the timeline API serves."""
from __future__ import annotations

import html as html_lib
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "chromium",
    "chromium-browser",
    "chrome",
]

PDF_TIMEOUT = 60  # seconds; headless Chrome normally takes ~1s

_REPORT_CSS = """
  @page { size: letter; margin: 15mm 17mm 16mm; }
  :root {
    --ink: #131311; --ink-2: #55534e; --faint: #8b8983;
    --accent: #1c5cab; --hairline: #dddbd4;
  }
  * { box-sizing: border-box; margin: 0; }
  body {
    font: 10pt/1.5 system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
    color: var(--ink);
  }
  header { border-bottom: 2px solid var(--ink); padding-bottom: 9px; margin-bottom: 4px; }
  header h1 { font-size: 16pt; font-weight: 700; letter-spacing: -0.01em; }
  header .sub { color: var(--ink-2); margin-top: 3px; font-size: 9.5pt; }
  .paper { padding: 11px 0 12px; border-bottom: 1px solid var(--hairline); break-inside: avoid; }
  .paper:last-of-type { border-bottom: none; }
  h2 { font-size: 11.5pt; font-weight: 650; line-height: 1.3; text-wrap: balance; }
  h2 a { color: var(--ink); text-decoration: none; }
  h2 .n { color: var(--accent); font-variant-numeric: tabular-nums; padding-right: 8px; }
  .meta { color: var(--faint); font-size: 8.5pt; margin: 2px 0 6px; font-variant-numeric: tabular-nums; }
  .what { margin-bottom: 4px; }
  .line { color: var(--ink-2); margin-bottom: 4px; }
  .line strong { color: var(--ink); font-weight: 620; }
  .links { font-size: 9pt; margin-top: 1px; }
  .links a { color: var(--accent); text-decoration: none; font-weight: 550; }
  footer { margin-top: 14px; color: var(--faint); font-size: 8pt; }
"""


def _clean(text: str) -> str:
    """Strip [[jargon]] markers and squeeze whitespace."""
    return " ".join((text or "").replace("[[", "").replace("]]", "").split())


def _first_bullet(text: str) -> str:
    """First bullet of a '- …' list, or the whole (cleaned) text."""
    text = (text or "").strip()
    if text.startswith("- "):
        return _clean(text.splitlines()[0][2:])
    return _clean(text)


def _item_block(n: int, item: dict) -> str:
    paper = item.get("paper") or {}
    a = item.get("assessment") or {}
    esc = html_lib.escape

    authors = paper.get("authors") or []
    author_line = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
    published = str(paper.get("published") or "")[:10]
    arxiv_id = paper.get("arxiv_id") or ""
    abs_url = paper.get("abs_url") or (f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "")

    meta_bits = [bit for bit in (
        author_line,
        f"published {published}" if published else "",
        f"arXiv:{arxiv_id}" if arxiv_id else "",
        f"relevance {a.get('relevance')}/10" if a.get("relevance") else "",
    ) if bit]

    links = []
    if abs_url:
        links.append(f'<a href="{esc(abs_url)}">abstract</a>')
    if paper.get("pdf_url"):
        links.append(f'<a href="{esc(paper["pdf_url"])}">pdf</a>')
    if a.get("code_url"):
        links.append(f'<a href="{esc(a["code_url"])}">code</a>')
    if item.get("project_url"):
        links.append(f'<a href="{esc(item["project_url"])}">project</a>')

    lines = [
        '  <article class="paper">',
        f'    <h2><span class="n">{n}</span><a href="{esc(abs_url)}">'
        f"{esc(_clean(paper.get('title') or 'Untitled')) }</a></h2>",
        f'    <p class="meta">{esc(" · ".join(meta_bits))}</p>',
    ]
    if a.get("whats_new"):
        lines.append(
            f'    <p class="line"><strong>What’s new:</strong> {esc(_clean(a["whats_new"]))}</p>'
        )
    if a.get("what_it_is"):
        lines.append(f'    <p class="what">{esc(_clean(a["what_it_is"]))}</p>')
    if a.get("why_it_matters"):
        lines.append(
            f'    <p class="line"><strong>Why it matters:</strong> '
            f"{esc(_first_bullet(a['why_it_matters']))}</p>"
        )
    if links:
        lines.append(f'    <p class="links">{" &nbsp;·&nbsp; ".join(links)}</p>')
    lines.append("  </article>")
    return "\n".join(lines)


def render_report_html(day: dict, project_name: str) -> str:
    """Standalone printable HTML for one timeline day (merged reruns)."""
    items = day.get("items") or []
    items = sorted(
        items,
        key=lambda i: (
            -((i.get("assessment") or {}).get("relevance") or 0),
            (i.get("paper") or {}).get("title") or "",
        ),
    )
    date = day.get("date") or ""
    scanned = day.get("scanned")
    esc = html_lib.escape
    sub_bits = [esc(project_name)]
    count = f"{len(items)} recommended paper{'s' if len(items) != 1 else ''}"
    if scanned:
        count += f" out of {scanned} scanned"
    sub_bits += [count, "links are clickable"]

    blocks = "\n".join(_item_block(n, item) for n, item in enumerate(items, 1))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Research Digest — {esc(date)}</title>
<style>{_REPORT_CSS}</style></head><body>
<header>
  <h1>Research Digest — recommended papers, {esc(date)}</h1>
  <p class="sub">{" · ".join(sub_bits)}</p>
</header>
{blocks}
<footer>Generated by Codebase-Aware Research Digest — papers are scored for fit against the
team’s current codebase and roadmap, not general popularity.</footer>
</body></html>"""


def find_chrome() -> Optional[str]:
    """A Chrome/Chromium binary for headless PDF printing, or None."""
    for candidate in CHROME_CANDIDATES:
        if "/" in candidate:
            if Path(candidate).exists():
                return candidate
        elif shutil.which(candidate):
            return shutil.which(candidate)
    return None


def html_to_pdf(html_text: str) -> Optional[bytes]:
    """Print HTML to PDF via headless Chrome; None when unavailable/failed.
    Every failure is non-fatal — the caller falls back to serving the HTML."""
    chrome = find_chrome()
    if chrome is None:
        return None
    with tempfile.TemporaryDirectory(prefix="digest-report-") as tmp:
        src = Path(tmp) / "report.html"
        out = Path(tmp) / "report.pdf"
        src.write_text(html_text, encoding="utf-8")
        try:
            proc = subprocess.run(
                [chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                 f"--print-to-pdf={out}", src.as_uri()],
                capture_output=True, timeout=PDF_TIMEOUT,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.warning("PDF render failed (%s); serving HTML instead", exc)
            return None
        if proc.returncode != 0 or not out.exists():
            log.warning(
                "Chrome exited %s rendering the report; serving HTML instead",
                proc.returncode,
            )
            return None
        return out.read_bytes()
