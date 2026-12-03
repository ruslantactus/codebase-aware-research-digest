"""Stage 3a — cheap batch pre-rank of papers against the project profile."""
from __future__ import annotations

import logging

from .models import Paper, ProjectProfile, TriageBatch, TriageResult

log = logging.getLogger(__name__)

CHUNK_SIZE = 20

TRIAGE_SYSTEM = """You triage new arXiv papers for ONE engineering team. Score each paper 0-10 \
for fit to the team's problems and roadmap — not for general topical similarity.

The profile describes the whole project: its mission, the component areas that mission requires \
(each with a status and stated needs), and the inferred next steps. A paper that advances a \
component's stated needs or an inferred next step deserves a HIGH score even when it is unrelated \
to this week's sprint focus — the roadmap counts as much as the current sprint.

Scoring guide:
- 9-10: directly addresses a named pain point, a current-focus item, a component's stated needs, or \
an inferred next step with an adoptable technique.
- 7-8: strong fit — clearly useful for the current focus or the roadmap, or a cross-domain \
technique that plausibly solves a stated pain point or component need.
- 4-6: same broad area, but no concrete connection to the team's problems or roadmap.
- 0-3: unrelated, purely theoretical for this team, or generic surveys/benchmarks.

Cross-domain papers that plausibly solve a stated pain point or component need deserve HIGH scores \
even when they come from a different field than the team's.

Reliability and adoptability gate the score: this team will spend real engineering time on what \
you pass through, and they can only spend it on things they can actually reproduce.
- Reproducibility first. Favor papers whose abstracts describe the method concretely enough to \
reimplement: clear steps, ablations, comparisons against strong baselines, standard benchmarks or \
real systems. Released code or other open-source artifacts are a major plus.
- Affordability matters. The team must be able to try the idea at realistic cost. A cheap trick \
that measurably improves an established method — say, a data-augmentation or training recipe that \
makes an older policy architecture like ACT more accurate, or an inference-time trick for an \
existing VLA model — deserves a HIGH score, because it can be tested right away. Results that \
only exist at massive scale (giant proprietary models, robot fleets, industrial compute budgets) \
score LOW no matter how impressive: the team cannot realistically try them.
- See past the headline. Judge the honest, demonstrated capability, not the hype. Be skeptical of \
sweeping claims with no reported evaluation. Author and institution track record you recognize \
adds confidence, but strong evidence from unknown authors beats weak evidence from famous ones — \
never score on affiliation alone. A paper whose claims cannot be substantiated from its abstract \
should score no higher than 5 regardless of topical fit.

Return a result for every paper, using its exact arxiv_id."""


def _papers_block(papers: list[Paper]) -> str:
    blocks = []
    for i, p in enumerate(papers, 1):
        authors = ", ".join(p.authors[:6]) + (" et al." if len(p.authors) > 6 else "")
        blocks.append(
            f"{i}. arxiv_id: {p.arxiv_id}\n"
            f"   Title: {p.title}\n"
            f"   Authors: {authors}\n"
            f"   Categories: {', '.join(p.categories)}\n"
            f"   Abstract: {p.abstract[:1200]}"
        )
    return "\n\n".join(blocks)


def triage_papers(
    backend,
    *,
    model: str,
    profile: ProjectProfile,
    papers: list[Paper],
    threshold: int,
    feedback: str = "",
) -> tuple[list[tuple[Paper, TriageResult]], set[str]]:
    """Triage papers in chunks.

    Returns (kept, scored_ids): kept are the (paper, result) pairs at or above
    the threshold; scored_ids are the arxiv_ids that actually received a
    verdict from the model. Papers not in scored_ids (chunk failure, or the
    model omitted them) got no verdict and should be retried on a later run.
    """
    kept: list[tuple[Paper, TriageResult]] = []
    scored_ids: set[str] = set()
    chunks = [papers[start : start + CHUNK_SIZE] for start in range(0, len(papers), CHUNK_SIZE)]
    failed_chunks = 0
    for chunk in chunks:
        # Build the id map per chunk so hallucinated ids from other chunks
        # cannot steal a verdict from a paper the model never saw here.
        by_id = {p.arxiv_id: p for p in chunk}
        user = "The team's project state profile:\n\n" + profile.compact()
        if feedback:
            user += "\n\nTeam feedback on past recommendations:\n" + feedback
        user += "\n\nNew papers to triage:\n\n" + _papers_block(chunk)
        try:
            batch = backend.parse(
                model=model,
                system=TRIAGE_SYSTEM,
                user=user,
                output_type=TriageBatch,
                # Room for thinking (on by default on current Haiku) plus 20 verdicts.
                max_tokens=8000,
            )
        except Exception as exc:
            failed_chunks += 1
            log.warning(
                "Triage chunk failed; %d paper(s) get no verdict this run: %s",
                len(chunk), exc,
            )
            continue
        for result in batch.results:
            paper = by_id.get(result.arxiv_id)
            if paper is None or result.arxiv_id in scored_ids:
                continue
            scored_ids.add(result.arxiv_id)
            if result.score >= threshold:
                kept.append((paper, result))
        omitted = [p.arxiv_id for p in chunk if p.arxiv_id not in scored_ids]
        if omitted:
            log.warning(
                "Triage model omitted %d paper(s) (no verdict): %s",
                len(omitted), ", ".join(omitted),
            )
    if chunks and failed_chunks == len(chunks):
        # Every chunk failed — a systemic failure (bad credentials, outage,
        # schema drift) must not masquerade as "no relevant papers today".
        raise RuntimeError(
            f"Triage failed for all {len(chunks)} chunk(s); aborting the run"
        )
    log.info("Triage kept %d of %d papers (threshold %d)", len(kept), len(papers), threshold)
    return kept, scored_ids
