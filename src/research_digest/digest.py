"""Stage 4 — render the digest as markdown."""
from __future__ import annotations

from .models import Digest, DigestItem


def _render_item(index: int, item: DigestItem) -> str:
    p, a = item.paper, item.assessment
    links = [f"[abstract]({p.abs_url})", f"[pdf]({p.pdf_url})"]
    if a.code_url:
        links.append(f"[code]({a.code_url})")
    lines = [
        f"## {index}. {p.title} (arXiv:{p.arxiv_id})",
        "",
        f"**Scores:** relevance {a.relevance}/10 · actionability {a.actionability}/10 · "
        f"impact-vs-effort {a.impact_vs_effort}/10",
        "",
        f"**What it is:** {a.what_it_is}",
        "",
        f"**Why it matters to us:** {a.why_it_matters}",
        "",
        f"**How to try it:** {a.how_to_try}",
        "",
    ]
    if a.evidence:
        lines.append("**Why this was suggested:** " + "; ".join(a.evidence))
        lines.append("")
    lines.append("**Links:** " + " · ".join(links))
    return "\n".join(lines)


def render_digest(digest: Digest) -> str:
    header = [
        f"# Research Digest — {digest.run_date.isoformat()}",
        "",
        f"**Project:** {digest.project_name} — {digest.profile_summary}",
        "",
        f"**Scanned:** {digest.papers_scanned} new papers"
        + (f" in {', '.join(digest.categories)}" if digest.categories else "")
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
