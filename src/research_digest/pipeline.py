"""Orchestrates one full digest run (Stages 1-4)."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from . import llm
from .analyzer import analyze_papers
from .arxiv_client import fetch_recent_papers
from .config import Config
from .deliver import deliver
from .digest import render_digest
from .hf_papers import fetch_daily_papers
from .memory import Memory
from .models import Digest, Paper
from .profiler import get_profile, is_fresh, load_cached_profile
from . import github_accounts
from .repo_reader import read_repos
from .triage import triage_papers

log = logging.getLogger(__name__)


class RunCancelled(Exception):
    """A stop was requested mid-run; raised at the next stage boundary.

    Cancellation is cooperative: whatever is currently in flight (one fetch
    or one batch of LLM calls) completes, then the run aborts before the next
    stage starts. A cancelled run writes no digest and marks nothing as seen,
    so every unjudged paper is retried in full on the next run.
    """


def _merge_papers(arxiv_papers: list[Paper], hf_papers: list[Paper]) -> list[Paper]:
    """Union of both sources. On duplicate ids the arXiv copy wins, but inherits
    the HF code_url/project_url when it has none of its own."""
    by_id = {p.arxiv_id: p for p in arxiv_papers}
    merged = list(arxiv_papers)
    for paper in hf_papers:
        kept = by_id.get(paper.arxiv_id)
        if kept is None:
            by_id[paper.arxiv_id] = paper
            merged.append(paper)
        else:
            if paper.code_url and not kept.code_url:
                kept.code_url = paper.code_url
            if paper.project_url and not kept.project_url:
                kept.project_url = paper.project_url
    return merged


def _source_label(categories: list[str], hf_merged: bool) -> str:
    """Header label for where the scanned papers actually came from."""
    cats = ", ".join(categories)
    if hf_merged:
        return f"(arXiv: {cats} + HF daily papers)" if cats else "(HF daily papers)"
    return f"in {cats}" if cats else ""


def run_pipeline(
    config: Config,
    *,
    refresh_profile: bool = False,
    dry_run: bool = False,
    backend=None,
    now: Optional[datetime] = None,
    stop_requested: Optional[Callable[[], bool]] = None,
) -> Optional[Path]:
    """Run Stage 1-4 once. Returns the digest path, or None on dry runs.

    `stop_requested` (e.g. the UI's stop button) is polled at each stage
    boundary; when it returns True the run raises RunCancelled instead of
    starting the next stage.
    """

    def _check_stop(stage: str) -> None:
        if stop_requested is not None and stop_requested():
            log.info("Stop requested — aborting before %s", stage)
            raise RunCancelled(f"stopped before {stage}")

    now = now or datetime.now(timezone.utc)
    run_date = now.date()
    memory = Memory.load(config.state_dir)

    log.info("Stage 1 — fetching new papers…")
    papers = fetch_recent_papers(
        config.arxiv.categories,
        config.arxiv.lookback_days,
        config.arxiv.max_results,
        now=now,
    )
    hf_merged = False
    if config.sources.hf_daily_papers:
        # Secondary source; any failure degrades the run to arXiv-only.
        try:
            hf_papers = fetch_daily_papers(
                lookback_days=config.arxiv.lookback_days, now=now
            )
        except Exception as exc:
            log.warning("HF daily papers fetch failed (%s); continuing with arXiv only", exc)
        else:
            papers = _merge_papers(papers, hf_papers)
            hf_merged = True
    source_label = _source_label(config.arxiv.categories, hf_merged)
    unseen = memory.filter_unseen(papers)
    log.info(
        "%d fetched, %d unseen (%d already in memory)",
        len(papers), len(unseen), len(papers) - len(unseen),
    )

    if dry_run:
        cached = load_cached_profile(config.state_dir)
        if cached:
            age_h = (now - cached.generated_at).total_seconds() / 3600
            # Same freshness test the real run uses (age AND repo list).
            if is_fresh(cached, config.profile.max_age_hours, config.repos, now=now):
                verdict = "fresh"
            elif age_h < config.profile.max_age_hours:
                verdict = "stale (repo list changed)"
            else:
                verdict = "stale"
            status = f"{age_h:.1f}h old, {verdict}"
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
            source_label=source_label,
            papers_scanned=0,
            papers_triaged=0,
            items=[],
        )
        return deliver(render_digest(digest), digest, config)

    _check_stop("Stage 2 (project profile)")
    if backend is None:
        backend = llm.get_backend(config)

    log.info("Stage 2 — project state profile…")
    profile = get_profile(
        backend,
        config,
        lambda: read_repos(
            config.repos, config.github_token(), pull=config.profile.pull_repos,
            token_for=github_accounts.token_for_repo,
        ),
        force_refresh=refresh_profile,
    )

    feedback = memory.recent_feedback()
    adopted = memory.adopted_papers()

    triaged = []
    scored_ids: set = set()
    if unseen:
        _check_stop("Stage 3 (triage)")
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
        _check_stop("Stage 4 (deep assessment)")
        log.info("Stage 4 — deep-assessing %d candidate(s)…", len(triaged))
        items, failed_ids = analyze_papers(
            backend,
            model=config.models.analysis,
            profile=profile,
            papers=[p for p, _ in triaged],
            filter_cfg=config.filter,
            feedback=feedback,
            adopted=adopted,
        )

    digest = Digest(
        run_date=run_date,
        project_name=config.project.name,
        profile_summary=profile.summary,
        categories=config.arxiv.categories,
        source_label=source_label,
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
