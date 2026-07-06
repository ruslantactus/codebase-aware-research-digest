"""Stage 4 — render the digest as markdown."""
from __future__ import annotations

from .models import Digest, DigestItem


def _strip_markers(text: str) -> str:
    """Drop the [[ ]] jargon markers for the flat markdown file — the term
    itself stays. The JSON sibling keeps the raw markers plus the jargon list
    so the web UI can underline terms and show click-to-explain dialogs. A
    marked term with no matching jargon entry still renders (brackets gone)."""
    return (text or "").replace("[[", "").replace("]]", "")


def _section(label: str, text: str) -> list[str]:
    """One labeled section. The model emits '- ' bullet lines for the why/how
    fields; render those as a real markdown list under the bold label. Prose
    (or anything else) renders as-is after the label."""
    text = (text or "").strip()
    if text.startswith("- "):
        return [f"**{label}:**", "", text, ""]
    return [f"**{label}:** {text}", ""]


def _render_item(index: int, item: DigestItem) -> str:
    p, a = item.paper, item.assessment
    links = [f"[abstract]({p.abs_url})", f"[pdf]({p.pdf_url})"]
    if a.code_url:
        links.append(f"[code]({a.code_url})")
    if item.project_url:
        links.append(f"[project page]({item.project_url})")
    lines = [
        f"## {index}. {p.title} (arXiv:{p.arxiv_id})",
        "",
        f"**Published:** {p.published:%Y-%m-%d} · "
        f"**Scores:** relevance {a.relevance}/10 · actionability {a.actionability}/10 · "
        f"impact-vs-effort {a.impact_vs_effort}/10",
        "",
    ]
    if a.helps_with:
        lines.append("**Helps with:** " + " · ".join(_strip_markers(c) for c in a.helps_with))
        lines.append("")
    if a.whats_new:
        lines.append(f"**What's new:** {_strip_markers(a.whats_new)}")
        lines.append("")
    lines += _section("What it is", _strip_markers(a.what_it_is))
    lines += _section("Why it matters to us", _strip_markers(a.why_it_matters))
    lines += _section("How to try it", _strip_markers(a.how_to_try))
    if a.evidence:
        lines.append("**Why this was suggested:** " + "; ".join(_strip_markers(e) for e in a.evidence))
        lines.append("")
    lines.append("**Links:** " + " · ".join(links))
    if a.jargon:
        lines.append("")
        lines.append("**Terms:** " + " · ".join(
            f"{_strip_markers(j.term)} — {_strip_markers(j.explanation)}" for j in a.jargon
        ))
    return "\n".join(lines)


def render_digest(digest: Digest) -> str:
    # Prefer the pipeline's honest source label (e.g. mentions HF daily papers
    # when merged in); fall back to the arXiv categories for older callers.
    source = digest.source_label or (
        f"in {', '.join(digest.categories)}" if digest.categories else ""
    )
    header = [
        f"# Research Digest — {digest.run_date.isoformat()}",
        "",
        f"**Project:** {digest.project_name} — {digest.profile_summary}",
        "",
        f"**Scanned:** {digest.papers_scanned} new papers"
        + (f" {source}" if source else "")
        + f" · **Passed triage:** {digest.papers_triaged}"
        + f" · **Kept:** {len(digest.items)}",
        "",
        "---",
        "",
    ]
    if not digest.items:
        header.append(
            "**Nothing cleared the bar today.** "
            f"Scanned {digest.papers_scanned} new papers; {digest.papers_triaged} looked "
            "close enough for deep review; none had a concrete, near-term application to "
            "the current work. No filler — silence beats noise."
        )
        return "\n".join(header) + "\n"
    body = "\n\n---\n\n".join(
        _render_item(i, item) for i, item in enumerate(digest.items, 1)
    )
    return "\n".join(header) + body + "\n"
