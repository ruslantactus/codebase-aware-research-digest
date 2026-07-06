"""Stage 2 — distill repo signals into a cached project state profile."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Union

from .config import Config
from .llm import ADAPTIVE_THINKING
from .models import ProfileDraft, ProjectProfile, RepoSignals

log = logging.getLogger(__name__)

PROFILE_FILENAME = "profile.json"

PROFILE_SYSTEM = """You are a senior engineer producing a "project state profile": a compact \
picture of a team's WHOLE project — the mission behind the repositories, how far along it is, the \
technical pillars that mission requires, and where the work is headed next — distilled from their \
repositories.

Read the signals for what they are:
- README/docs = intent (what the project is trying to do)
- recent commits and open PRs = motion (what is actively changing, and the direction of travel — \
weight this over the README when they disagree)
- open issues and TODO/FIXME comments = pain (the specific problems they are stuck on)
- code, configs, and file tree = approach (architectures, algorithms, hyperparameters in use)
- dependency manifests = stack

Produce:
- summary: 3-5 sentences on what the project is and where the work stands today.
- mission: the end goal — what the team is ultimately building and why the project exists. INFER it \
from ALL the signals together (code, dependencies, issues, the arc of the commits), even when no \
README states it, and go beyond the team's own seed description when the repos tell a bigger story.
- progress: 2-4 sentences narrating the arc so far — what is already built and working, what is \
mid-flight, what has not been started, and the overall maturity.
- components: decompose the mission into the technical pillars it REQUIRES — perception/cameras, \
policy/models, data collection/augmentation, sim-to-real, deployment, safety, etc. as applicable — \
INCLUDING pillars the mission implies but the repos have barely touched or not started. Example: a \
team building vision-language-action models for robotic arms on assembly lines needs cameras and \
perception, VLA policy models, data collection and augmentation, VLM scene understanding, \
sim-to-real transfer, deployment, and safety — list each as a component even when the repos only \
show work on one or two of them. For each component give: name; status (one of: mature, \
in-progress, struggling, not-started); needs (what would concretely advance this pillar, phrased so \
a research paper could be matched against it).
- next_steps: 3-7 inferred near-term next moves in the project's arc. Recent commits and open PRs \
show the direction of motion — project forward from there to what the team will need to tackle next.
- current_focus: 3-7 short phrases describing what is actively being worked on this week/sprint.
- pain_points: 3-10 concrete problems or bottlenecks. Be specific; cite file paths or issue numbers when visible.
- stack: frameworks, libraries and tools actually in use (with versions when visible).
- keywords: 10-20 search terms useful for finding relevant research papers.
- cross_domain_hints: 3-8 research areas OUTSIDE the project's obvious field whose techniques could \
address the pain points (e.g. an inference-latency problem suggests distillation or consistency-model \
literature even for a robotics project)."""


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "\n…[truncated]"


def signals_block(signals: list[RepoSignals]) -> str:
    parts: list[str] = []
    for s in signals:
        sec = [f"=== Repository: {s.name} ({s.source}) ==="]
        if s.description:
            sec.append(f"Description: {s.description}")
        if s.languages:
            sec.append(f"Languages: {', '.join(s.languages)}")
        if s.readme:
            sec.append("--- README ---\n" + _clip(s.readme, 8000))
        for name, content in s.docs.items():
            sec.append(f"--- Doc/design note: {name} ---\n" + _clip(content, 4000))
        if s.recent_commits:
            sec.append("--- Recent commits ---\n" + "\n".join(s.recent_commits))
        if s.pull_requests:
            sec.append("--- Open pull requests ---\n" + "\n".join(s.pull_requests))
        if s.open_issues:
            sec.append("--- Open issues ---\n" + "\n".join(s.open_issues))
        if s.todos:
            sec.append("--- TODO/FIXME markers ---\n" + "\n".join(s.todos))
        for name, content in s.manifests.items():
            sec.append(f"--- Manifest: {name} ---\n" + _clip(content, 3000))
        for name, content in s.interesting_files.items():
            sec.append(f"--- File: {name} ---\n" + _clip(content, 4000))
        if s.tree:
            sec.append("--- File tree (sample) ---\n" + "\n".join(s.tree[:150]))
        parts.append("\n\n".join(sec))
    return "\n\n\n".join(parts)


def build_profile(backend, config: Config, signals: list[RepoSignals]) -> ProjectProfile:
    user = (
        f"Project name: {config.project.name}\n"
        f"Team's own description (seed): {config.project.description or '(none provided)'}\n\n"
        f"Repository signals:\n\n{signals_block(signals) or '(no repositories configured)'}"
    )
    draft = backend.parse(
        model=config.models.analysis,
        system=PROFILE_SYSTEM,
        user=user,
        output_type=ProfileDraft,
        thinking=ADAPTIVE_THINKING,
        max_tokens=8000,
    )
    return ProjectProfile(
        **draft.model_dump(),
        generated_at=datetime.now(timezone.utc),
        sources=[s.source for s in signals],
        repos=list(config.repos),
    )


def profile_path(state_dir: Union[str, Path]) -> Path:
    return Path(state_dir) / PROFILE_FILENAME


def save_profile(profile: ProjectProfile, state_dir: Union[str, Path]) -> None:
    path = profile_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(profile.model_dump_json(indent=2))


def is_fresh(
    profile: ProjectProfile,
    max_age_hours: float,
    repos: list[str],
    now: Optional[datetime] = None,
) -> bool:
    """True when the profile was generated within the last max_age_hours AND
    was built from the same configured repo list (order-insensitive). Old
    caches without a repo list count as stale once repos are configured.
    `now` overrides the clock for callers with an injected run time."""
    if sorted(profile.repos) != sorted(repos):
        return False
    age_hours = (
        (now or datetime.now(timezone.utc)) - profile.generated_at
    ).total_seconds() / 3600
    return age_hours < max_age_hours


def load_cached_profile(state_dir: Union[str, Path]) -> Optional[ProjectProfile]:
    path = profile_path(state_dir)
    if not path.exists():
        return None
    try:
        return ProjectProfile.model_validate_json(path.read_text())
    except Exception as exc:
        log.warning("Ignoring corrupt profile cache at %s: %s", path, exc)
        return None


def get_profile(
    backend,
    config: Config,
    signals_loader: Callable[[], list[RepoSignals]],
    *,
    force_refresh: bool = False,
) -> ProjectProfile:
    """Return a fresh-enough profile, rebuilding from repo signals when stale."""
    cached = load_cached_profile(config.state_dir)
    if cached and not force_refresh and is_fresh(
        cached, config.profile.max_age_hours, config.repos
    ):
        log.info(
            "Using cached profile (generated %s UTC)",
            f"{cached.generated_at:%Y-%m-%d %H:%M}",
        )
        return cached
    signals = signals_loader()
    if not signals and cached and config.repos:
        # Repos are configured but signal loading failed: a stale profile
        # beats none. With NO repos configured, fall through instead — the
        # cache may still reflect a since-removed repo, and build_profile
        # handles the seed-description-only mode.
        log.warning("No repo signals available; keeping stale cached profile")
        return cached
    profile = build_profile(backend, config, signals)
    save_profile(profile, config.state_dir)
    log.info("Rebuilt project profile from %d repo(s)", len(signals))
    return profile
