"""Stage 3a — cheap batch pre-rank of papers against the project profile."""
from __future__ import annotations

import logging

from .models import Paper, ProjectProfile, TriageBatch, TriageResult
from .llm import parse_structured

log = logging.getLogger(__name__)

CHUNK_SIZE = 20

TRIAGE_SYSTEM = """You triage new arXiv papers for ONE engineering team. Score each paper 0-10 \
for fit to the team's CURRENT problems — not for general topical similarity.

Scoring guide:
- 9-10: directly addresses a named pain point or current-focus item with an adoptable technique.
- 7-8: strong fit — clearly useful for the current focus, or a cross-domain technique that plausibly \
solves a stated pain point.
- 4-6: same broad area, but no concrete connection to what the team is doing right now.
- 0-3: unrelated, purely theoretical for this team, or generic surveys/benchmarks.

Cross-domain papers that plausibly solve a stated pain point deserve HIGH scores even when they come \
from a different field than the team's. Return a result for every paper, using its exact arxiv_id."""


def _papers_block(papers: list[Paper]) -> str:
    blocks = []
    for i, p in enumerate(papers, 1):
        blocks.append(
            f"{i}. arxiv_id: {p.arxiv_id}\n"
            f"   Title: {p.title}\n"
            f"   Categories: {', '.join(p.categories)}\n"
            f"   Abstract: {p.abstract[:1200]}"
        )
    return "\n\n".join(blocks)


def triage_papers(
    client,
    *,
    model: str,
    profile: ProjectProfile,
    papers: list[Paper],
    threshold: int,
    feedback: str = "",
) -> list[tuple[Paper, TriageResult]]:
    by_id = {p.arxiv_id: p for p in papers}
    kept: list[tuple[Paper, TriageResult]] = []
    matched: set[str] = set()
    for start in range(0, len(papers), CHUNK_SIZE):
        chunk = papers[start : start + CHUNK_SIZE]
        user = "The team's project state profile:\n\n" + profile.compact()
        if feedback:
            user += "\n\nTeam feedback on past recommendations:\n" + feedback
        user += "\n\nNew papers to triage:\n\n" + _papers_block(chunk)
        batch = parse_structured(
            client,
            model=model,
            system=TRIAGE_SYSTEM,
            user=user,
            output_type=TriageBatch,
            max_tokens=4000,
        )
        for result in batch.results:
            paper = by_id.get(result.arxiv_id)
            if paper is None or result.arxiv_id in matched:
                continue
            matched.add(result.arxiv_id)
            if result.score >= threshold:
                kept.append((paper, result))
    log.info("Triage kept %d of %d papers (threshold %d)", len(kept), len(papers), threshold)
    return kept
