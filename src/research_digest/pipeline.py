"""Orchestrates one full digest run (Stages 1-4)."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import llm
from .analyzer import analyze_papers
from .arxiv_client import fetch_recent_papers
from .config import Config
from .deliver import deliver
from .digest import render_digest
from .memory import Memory
from .models import Digest
from .profiler import get_profile, load_cached_profile
from .repo_reader import read_repos
from .triage import triage_papers

log = logging.getLogger(__name__)


def run_pipeline(
    config: Config,
    *,
    refresh_profile: bool = False,
    dry_run: bool = False,
    backend=None,
    now: Optional[datetime] = None,
) -> Optional[Path]:
    """Run Stage 1-4 once. Returns the digest path, or None on dry runs."""
    now = now or datetime.now(timezone.utc)
    run_date = now.date()
    memory = Memory.load(config.state_dir)

    log.info("Stage 1 — fetching new papers from arXiv…")
    papers = fetch_recent_papers(
        config.arxiv.categories,
        config.arxiv.lookback_days,
        config.arxiv.max_results,
        now=now,
    )
    unseen = memory.filter_unseen(papers)
    log.info(
        "%d fetched, %d unseen (%d already in memory)",
        len(papers), len(unseen), len(papers) - len(unseen),
    )

    if dry_run:
        cached = load_cached_profile(config.state_dir)
        if cached:
            age_h = (now - cached.generated_at).total_seconds() / 3600
            status = f"{age_h:.1f}h old ({'fresh' if age_h < config.profile.max_age_hours else 'stale'})"
        else:
            status = "missing (will be built on the first real run)"
        log.info(
            "Dry run: profile cache %s; %d papers would enter triage. Stopping before LLM stages.",
            status, len(unseen),
        )
        return None

    if not unseen:
        # Nothing new since the last run. Never clobber an existing digest for
        # today with an empty one, and skip the LLM stages entirely.
        existing = Path(config.delivery.output_dir) / f"{run_date.isoformat()}.md"
        if existing.exists():
            log.info("No new papers; keeping today's existing digest %s", existing)
            return existing
        cached = load_cached_profile(config.state_dir)
        digest = Digest(
            run_date=run_date,
            project_name=config.project.name,
            profile_summary=cached.summary if cached else "",
            categories=config.arxiv.categories,
            papers_scanned=0,
            papers_triaged=0,
            items=[],
        )
        return deliver(render_digest(digest), digest, config)

    if backend is None:
        backend = llm.get_backend(config)

    log.info("Stage 2 — project state profile…")
    profile = get_profile(
        backend,
        config,
        lambda: read_repos(config.repos, config.github_token()),
        force_refresh=refresh_profile,
    )

    feedback = memory.recent_feedback()

    triaged = []
    scored_ids: set = set()
    if unseen:
        log.info("Stage 3 — triaging %d papers…", len(unseen))
        triaged, scored_ids = triage_papers(
            backend,
            model=config.models.triage,
            profile=profile,
            papers=unseen,
            threshold=config.filter.triage_threshold,
            feedback=feedback,
        )

    items = []
    failed_ids: set = set()
    if triaged:
        log.info("Stage 4 — deep-assessing %d candidate(s)…", len(triaged))
        items, failed_ids = analyze_papers(
            backend,
            model=config.models.analysis,
            profile=profile,
            papers=[p for p, _ in triaged],
            filter_cfg=config.filter,
            feedback=feedback,
        )

    digest = Digest(
        run_date=run_date,
        project_name=config.project.name,
        profile_summary=profile.summary,
        categories=config.arxiv.categories,
        papers_scanned=len(unseen),
        papers_triaged=len(triaged),
        items=items,
    )
    path = deliver(render_digest(digest), digest, config)

    # Mark seen ONLY papers that actually got a verdict (triage scored them
    # and, if they reached analysis, the assessment call didn't error).
    # Anything unjudged stays unseen so it is retried on the next run.
    judged = scored_ids - failed_ids
    memory.record_run(
        run_date,
        [p for p in unseen if p.arxiv_id in judged],
        {i.paper.arxiv_id for i in items},
    )
    memory.save()
    log.info("Done: %d recommendation(s) → %s", len(items), path)
    return path
