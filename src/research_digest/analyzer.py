"""Stage 3b/4 — deep per-paper assessment and code-aware annotation."""
from __future__ import annotations

import logging

from .config import FilterConfig
from .llm import ADAPTIVE_THINKING
from .models import DigestItem, Paper, PaperAssessment, ProjectProfile

log = logging.getLogger(__name__)

ANALYSIS_SYSTEM = """You are a senior engineer who knows this team's codebase intimately (via the \
project state profile) and reads research papers, deciding whether a paper is worth the team's \
time TODAY — and if so, exactly how to use it.

Judge each paper against the WHOLE roadmap, not just this week's sprint: the profile's mission, \
its component areas (each with a status and stated needs), and its inferred next steps all count. \
Be strict about inclusion: include a paper only when there is a concrete application to the team's \
current focus, a named pain point, a component's stated needs, or an inferred next step. If in \
doubt, exclude — a digest with zero items is a good outcome when nothing clears the bar. Generic \
relevance to the field is NOT enough.

When including a paper, write for an engineer on this team. Be concise and scannable — short \
bullets, not prose paragraphs:
- whats_new: 1-2 short sentences stating specifically what this paper did that nobody did before, \
written so a smart engineer OUTSIDE this subfield gets it instantly — everyday words, no acronyms, \
no method names. Instead of "proposes a consistency-distilled diffusion policy head", say "found a \
way to make the robot decide its next movements in a single step instead of dozens, so it reacts \
much faster".
- what_it_is: at most 2 short sentences on the paper's core idea and result.
- why_it_matters: 2-4 bullet lines, each starting with "- ", each tying the paper to exactly ONE \
named profile item — the pain point, issue, focus area, component need, or next step it addresses. \
No generic claims, no paragraphs. When the paper serves an upcoming need rather than a current \
pain, say so in that bullet (e.g. "your roadmap points at X next; this gets you there").
- how_to_try: 2-4 bullet lines, each starting with "- ", covering: where it goes — which \
file/module to touch (use real paths from the profile when they fit) — the minimal concrete \
experiment, the expected effect, and a rough effort estimate. One of these bullets must state \
whether the method drops cleanly into the team's existing stack — name the relevant framework or \
dependency from the profile — or what would block or complicate integration.
- helps_with: 2-5 short chips (2-6 words each), each naming the specific component, pain point, or \
next step this paper advances (e.g. "IL training loop", "camera-shift robustness"). Chips must \
reference actual profile items, not generic topics.
- evidence: list the profile items (pain points, issues, file paths, focus areas, component needs, \
next steps) that drove this recommendation, so the team can see why it was suggested.
- code_url: if the abstract or comment mentions released code, put the URL here; otherwise null.

Plain language everywhere: write every prose field (whats_new, what_it_is, the why_it_matters \
bullets, the how_to_try bullets) with everyday words; expand acronyms on first use. If a technical \
term is genuinely unavoidable, wrap it in double square brackets like [[inverse kinematics]] and \
add an entry to `jargon` — every marked term MUST have a jargon entry, with an explanation of 1-2 \
plain sentences grounded in what the paper/abstract actually means by the term, never a circular \
definition. Do not mark more than ~5 terms per paper, and do not mark common words.

When the prompt lists papers the team has ADOPTED (in active use in the codebase), treat them as \
lineage: if a candidate paper extends, improves on, or builds on an adopted paper, say so explicitly \
in why_it_matters (e.g. "builds on <adopted title>, which you already use"), and weigh that \
continuity in scoring where it is genuinely relevant — without inflating unrelated papers.

Score honestly, 0-10 each: relevance (fit to the current focus or the roadmap), actionability (is \
there a concrete technique/code to adopt), impact_vs_effort (expected metric movement relative to \
integration cost).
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
    backend,
    *,
    model: str,
    profile: ProjectProfile,
    paper: Paper,
    feedback: str = "",
    adopted: list[str] | None = None,
) -> PaperAssessment:
    user = "The team's project state profile:\n\n" + profile.compact()
    if feedback:
        user += "\n\nTeam feedback on past recommendations:\n" + feedback
    if adopted:
        user += (
            "\n\nPapers the team has ADOPTED (in active use in the codebase):\n"
            + "\n".join(adopted)
        )
    user += "\n\nPaper under review:\n\n" + _paper_block(paper)
    return backend.parse(
        model=model,
        system=ANALYSIS_SYSTEM,
        user=user,
        output_type=PaperAssessment,
        thinking=ADAPTIVE_THINKING,
        max_tokens=8000,
    )


def analyze_papers(
    backend,
    *,
    model: str,
    profile: ProjectProfile,
    papers: list[Paper],
    filter_cfg: FilterConfig,
    feedback: str = "",
    adopted: list[str] | None = None,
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
                backend, model=model, profile=profile, paper=paper,
                feedback=feedback, adopted=adopted,
            )
        except Exception as exc:
            failed_ids.add(paper.arxiv_id)
            log.warning("Skipping %s after analysis error: %s", paper.arxiv_id, exc)
            continue
        # Source-verified code link (e.g. HF daily papers) beats the
        # LLM-extracted one; keep the LLM extraction as the fallback.
        assessment.code_url = paper.code_url or assessment.code_url
        if not assessment.include:
            log.info("Excluded %s (%s)", paper.arxiv_id, paper.title[:60])
            continue
        if (
            assessment.relevance < filter_cfg.min_relevance
            or assessment.actionability < filter_cfg.min_actionability
        ):
            log.info("Below score bar: %s", paper.arxiv_id)
            continue
        items.append(
            DigestItem(
                paper=paper, assessment=assessment, project_url=paper.project_url,
                helps_with=assessment.helps_with, whats_new=assessment.whats_new,
                jargon=assessment.jargon,
            )
        )
    if papers and len(failed_ids) == len(papers):
        raise RuntimeError(
            f"Analysis failed for all {len(papers)} paper(s); aborting the run"
        )
    items.sort(key=lambda i: i.assessment.total_score, reverse=True)
    return items[: filter_cfg.max_items], failed_ids
