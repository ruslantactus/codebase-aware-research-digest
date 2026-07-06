"""Stage 3b/4 — deep per-paper assessment and code-aware annotation."""
from __future__ import annotations

import logging

from .config import FilterConfig
from .llm import ADAPTIVE_THINKING, parse_structured
from .models import DigestItem, Paper, PaperAssessment, ProjectProfile

log = logging.getLogger(__name__)

ANALYSIS_SYSTEM = """You are a senior engineer who knows this team's codebase intimately (via the \
project state profile) and reads research papers, deciding whether a paper is worth the team's \
time TODAY — and if so, exactly how to use it.

Be strict about inclusion: include a paper only when there is a concrete, near-term application to \
the team's current focus or a named pain point. If in doubt, exclude — a digest with zero items is \
a good outcome when nothing clears the bar. Generic relevance to the field is NOT enough.

When including a paper, write for an engineer on this team:
- what_it_is: 2-3 plain-language sentences on the paper's core idea and result.
- why_it_matters: tie it to specific parts of THIS system — name the pain point, issue, or focus \
area it addresses. No generic claims.
- how_to_try: the minimal concrete experiment — which file/module to touch (use real paths from the \
profile when they fit), the steps, the expected effect, and a rough effort estimate. State explicitly \
whether the method drops cleanly into the team's existing stack — name the relevant framework or \
dependency from the profile — or what would block or complicate integration.
- evidence: list the profile items (pain points, issues, file paths, focus areas) that drove this \
recommendation, so the team can see why it was suggested.
- code_url: if the abstract or comment mentions released code, put the URL here; otherwise null.

Score honestly, 0-10 each: relevance (fit to current focus), actionability (is there a concrete \
technique/code to adopt), impact_vs_effort (expected metric movement relative to integration cost).
When excluding, set include=false, score honestly, and leave the text fields empty."""


def _paper_block(paper: Paper) -> str:
    lines = [
        f"arxiv_id: {paper.arxiv_id}",
        f"Title: {paper.title}",
        f"Authors: {', '.join(paper.authors[:8])}",
        f"Categories: {', '.join(paper.categories)}",
    ]
    if paper.comment:
        lines.append(f"Comment: {paper.comment}")
    lines.append(f"Abstract: {paper.abstract}")
    return "\n".join(lines)


def assess_paper(
    client,
    *,
    model: str,
    profile: ProjectProfile,
    paper: Paper,
    feedback: str = "",
) -> PaperAssessment:
    user = "The team's project state profile:\n\n" + profile.compact()
    if feedback:
        user += "\n\nTeam feedback on past recommendations:\n" + feedback
    user += "\n\nPaper under review:\n\n" + _paper_block(paper)
    return parse_structured(
        client,
        model=model,
        system=ANALYSIS_SYSTEM,
        user=user,
        output_type=PaperAssessment,
        thinking=ADAPTIVE_THINKING,
        max_tokens=8000,
    )


def analyze_papers(
    client,
    *,
    model: str,
    profile: ProjectProfile,
    papers: list[Paper],
    filter_cfg: FilterConfig,
    feedback: str = "",
) -> tuple[list[DigestItem], set[str]]:
    """Deep-assess each paper.

    Returns (items, failed_ids): items are the included papers (sorted and
    capped); failed_ids are the arxiv_ids whose assessment call errored and
    therefore got no verdict. Raises RuntimeError if every paper failed —
    a systemic failure must not masquerade as an empty digest.
    """
    items: list[DigestItem] = []
    failed_ids: set[str] = set()
    for paper in papers:
        try:
            assessment = assess_paper(
                client, model=model, profile=profile, paper=paper, feedback=feedback
            )
        except Exception as exc:
            failed_ids.add(paper.arxiv_id)
            log.warning("Skipping %s after analysis error: %s", paper.arxiv_id, exc)
            continue
        if not assessment.include:
            log.info("Excluded %s (%s)", paper.arxiv_id, paper.title[:60])
            continue
        if (
            assessment.relevance < filter_cfg.min_relevance
            or assessment.actionability < filter_cfg.min_actionability
        ):
            log.info("Below score bar: %s", paper.arxiv_id)
            continue
        items.append(DigestItem(paper=paper, assessment=assessment))
    if papers and len(failed_ids) == len(papers):
        raise RuntimeError(
            f"Analysis failed for all {len(papers)} paper(s); aborting the run"
        )
    items.sort(key=lambda i: i.assessment.total_score, reverse=True)
    return items[: filter_cfg.max_items], failed_ids
