import json
from datetime import datetime, timedelta, timezone

from research_digest.config import Config
from research_digest.models import ComponentArea, ProfileDraft, ProjectProfile, RepoSignals
from research_digest.profiler import (
    PROFILE_SYSTEM,
    build_profile,
    get_profile,
    is_fresh,
    load_cached_profile,
    save_profile,
    signals_block,
)

DRAFT = ProfileDraft(
    summary="ACT imitation learning on a 6-DoF arm.",
    mission="Autonomous pick-and-place on a production line.",
    progress="Training loop works; deployment has not started.",
    current_focus=["chunk stability"],
    pain_points=["slow sampling in act_head.py"],
    components=[
        ComponentArea(name="policy", status="in-progress", needs="faster action sampling")
    ],
    next_steps=["deploy the policy on the real arm"],
    stack=["PyTorch"],
    keywords=["action chunking"],
    cross_domain_hints=["consistency models"],
)

SIGNALS = [RepoSignals(name="o/r", source="https://github.com/o/r", readme="# Robo")]


def test_signals_block_renders_prs_and_docs():
    block = signals_block([RepoSignals(
        name="o/r",
        source="s",
        recent_commits=["abc1234 2026-07-01 fix sampler"],
        pull_requests=["#7 Faster sampler — vectorize the loop"],
        docs={"DESIGN.md": "chunking design notes"},
    )])
    assert "Open pull requests" in block
    assert "#7 Faster sampler" in block
    assert "DESIGN.md" in block
    assert "chunking design notes" in block


def test_signals_block_omits_empty_prs():
    block = signals_block([RepoSignals(name="o/r", source="s")])
    assert "Open pull requests" not in block


def test_build_profile(fake_backend_factory):
    backend = fake_backend_factory([DRAFT])
    cfg = Config.model_validate({"project": {"name": "robo", "description": "arm"}})
    profile = build_profile(backend, cfg, SIGNALS)
    assert isinstance(profile, ProjectProfile)
    assert profile.summary == DRAFT.summary
    assert profile.sources == ["https://github.com/o/r"]
    assert profile.generated_at.tzinfo is not None
    user_msg = backend.calls[0]["user"]
    assert "# Robo" in user_msg
    assert "arm" in user_msg


def test_profile_system_demands_inferred_mission_and_progress_arc():
    # (a) infer the mission even when no README states it
    assert "even when no README states it" in PROFILE_SYSTEM
    assert "go beyond the team's own seed description" in PROFILE_SYSTEM
    # (b) narrate the progress arc
    assert "what is already built and working" in PROFILE_SYSTEM
    assert "what has not been started" in PROFILE_SYSTEM


def test_profile_system_demands_pillar_decomposition_with_status_and_needs():
    # (c) decompose the mission into required pillars, including absent ones,
    # with the canonical assembly-line VLA illustration
    assert "technical pillars it REQUIRES" in PROFILE_SYSTEM
    assert "pillars the mission implies but the repos have barely touched or not started" in PROFILE_SYSTEM
    assert "vision-language-action models for robotic arms on assembly lines" in PROFILE_SYSTEM
    assert "mature, in-progress, struggling, not-started" in PROFILE_SYSTEM
    assert "phrased so a research paper could be matched against it" in PROFILE_SYSTEM


def test_profile_system_demands_next_steps_from_trajectory():
    # (d) recent commits/PRs = direction of motion -> inferred next steps
    assert "direction of motion" in PROFILE_SYSTEM
    assert "near-term next moves" in PROFILE_SYSTEM
    # evidence grounding stays intact
    assert "cite file paths or issue numbers when visible" in PROFILE_SYSTEM


def test_build_profile_sends_profile_system(fake_backend_factory):
    backend = fake_backend_factory([DRAFT])
    cfg = Config.model_validate({"project": {"name": "robo"}})
    build_profile(backend, cfg, SIGNALS)
    assert backend.calls[0]["system"] is PROFILE_SYSTEM


def test_profile_cache_roundtrip(tmp_path):
    profile = ProjectProfile(
        **DRAFT.model_dump(),
        generated_at=datetime.now(timezone.utc),
        sources=["x"],
    )
    save_profile(profile, tmp_path)
    loaded = load_cached_profile(tmp_path)
    assert loaded == profile
    assert load_cached_profile(tmp_path / "missing") is None


def test_get_profile_uses_fresh_cache(tmp_path, fake_backend_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path)})
    profile = ProjectProfile(
        **DRAFT.model_dump(), generated_at=datetime.now(timezone.utc), sources=["x"]
    )
    save_profile(profile, tmp_path)
    backend = fake_backend_factory([])  # any LLM call would fail

    def loader():
        raise AssertionError("loader should not be called for fresh cache")

    got = get_profile(backend, cfg, loader)
    assert got == profile


def test_get_profile_rebuilds_stale_cache(tmp_path, fake_backend_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path)})
    old = ProjectProfile(
        **DRAFT.model_dump(),
        generated_at=datetime.now(timezone.utc) - timedelta(hours=48),
        sources=["x"],
    )
    save_profile(old, tmp_path)
    backend = fake_backend_factory([DRAFT])
    calls = []

    def loader():
        calls.append(1)
        return SIGNALS

    got = get_profile(backend, cfg, loader)
    assert calls == [1]
    assert got.generated_at > old.generated_at
    # rebuilt profile is persisted
    assert load_cached_profile(tmp_path).generated_at == got.generated_at


def test_get_profile_cache_hit_with_same_repos(tmp_path, fake_backend_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path), "repos": ["b", "a"]})
    profile = ProjectProfile(
        **DRAFT.model_dump(), generated_at=datetime.now(timezone.utc),
        sources=["x"], repos=["a", "b"],  # order must not matter
    )
    save_profile(profile, tmp_path)
    backend = fake_backend_factory([])

    def loader():
        raise AssertionError("loader should not be called for a matching cache")

    assert get_profile(backend, cfg, loader) == profile


def test_get_profile_rebuilds_when_repo_list_changes(tmp_path, fake_backend_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path), "repos": ["a"]})
    profile = ProjectProfile(
        **DRAFT.model_dump(), generated_at=datetime.now(timezone.utc),
        sources=["x"], repos=["a", "removed"],
    )
    save_profile(profile, tmp_path)
    backend = fake_backend_factory([DRAFT])
    calls = []

    def loader():
        calls.append(1)
        return SIGNALS

    got = get_profile(backend, cfg, loader)
    assert calls == [1]
    assert got.repos == ["a"]
    assert load_cached_profile(tmp_path).repos == ["a"]


def test_is_fresh_accepts_injected_clock():
    profile = ProjectProfile(
        **DRAFT.model_dump(),
        generated_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
        sources=["x"],
    )
    assert is_fresh(profile, 24, [], now=datetime(2026, 7, 1, 12, tzinfo=timezone.utc))
    assert not is_fresh(profile, 24, [], now=datetime(2026, 7, 3, tzinfo=timezone.utc))


def test_get_profile_rebuilds_when_repos_removed_entirely(tmp_path, fake_backend_factory):
    # The cache was built from a repo that has since been removed from the
    # config. An empty repo list yields no signals, but that must NOT trigger
    # the keep-stale-cache guard — the profile is rebuilt in
    # seed-description-only mode instead of resurrecting the removed repo.
    cfg = Config.model_validate({"state_dir": str(tmp_path)})  # repos: []
    stale = ProjectProfile(
        **DRAFT.model_dump(), generated_at=datetime.now(timezone.utc),
        sources=["x"], repos=["removed"],
    )
    save_profile(stale, tmp_path)
    backend = fake_backend_factory([DRAFT])
    got = get_profile(backend, cfg, lambda: [])  # no repos -> no signals
    assert backend.calls  # rebuilt via the LLM, not served from the stale cache
    assert got.repos == []
    assert load_cached_profile(tmp_path).repos == []


def test_get_profile_keeps_stale_cache_when_repo_signals_fail(tmp_path, fake_backend_factory):
    # Repos ARE configured but signal loading came back empty (e.g. GitHub
    # outage): a stale profile still beats none.
    cfg = Config.model_validate({"state_dir": str(tmp_path), "repos": ["a"]})
    stale = ProjectProfile(
        **DRAFT.model_dump(),
        generated_at=datetime.now(timezone.utc) - timedelta(hours=48),
        sources=["x"], repos=["a"],
    )
    save_profile(stale, tmp_path)
    backend = fake_backend_factory([])  # any LLM call would fail
    got = get_profile(backend, cfg, lambda: [])
    assert got == stale


def _write_legacy_profile(state_dir):
    # A cache written before ProjectProfile grew the repos field.
    profile = ProjectProfile(
        **DRAFT.model_dump(), generated_at=datetime.now(timezone.utc), sources=["x"]
    )
    data = json.loads(profile.model_dump_json())
    del data["repos"]
    path = state_dir / "profile.json"
    path.write_text(json.dumps(data))


def test_legacy_cache_is_stale_when_repos_configured(tmp_path, fake_backend_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path), "repos": ["a"]})
    _write_legacy_profile(tmp_path)
    backend = fake_backend_factory([DRAFT])
    got = get_profile(backend, cfg, lambda: SIGNALS)
    assert got.repos == ["a"]  # rebuilt, not the legacy cache


def test_legacy_cache_still_used_when_no_repos_configured(tmp_path, fake_backend_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path)})  # seed-description-only
    _write_legacy_profile(tmp_path)
    backend = fake_backend_factory([])  # any LLM call would fail

    def loader():
        raise AssertionError("loader should not be called for a matching cache")

    got = get_profile(backend, cfg, loader)
    assert got.summary == DRAFT.summary
    assert got.repos == []


def _write_pre_roadmap_profile(state_dir):
    # A cache written before the profile grew mission/progress/components/
    # next_steps. It must fail validation and count as no-cache, not crash.
    profile = ProjectProfile(
        **DRAFT.model_dump(), generated_at=datetime.now(timezone.utc), sources=["x"]
    )
    data = json.loads(profile.model_dump_json())
    for field in ("mission", "progress", "components", "next_steps"):
        del data[field]
    (state_dir / "profile.json").write_text(json.dumps(data))


def test_pre_roadmap_cache_is_treated_as_no_cache(tmp_path):
    _write_pre_roadmap_profile(tmp_path)
    assert load_cached_profile(tmp_path) is None


def test_get_profile_rebuilds_pre_roadmap_cache(tmp_path, fake_backend_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path)})
    _write_pre_roadmap_profile(tmp_path)
    backend = fake_backend_factory([DRAFT])
    got = get_profile(backend, cfg, lambda: SIGNALS)
    assert backend.calls  # rebuilt via the LLM, not served from the old cache
    assert got.mission == DRAFT.mission
    assert load_cached_profile(tmp_path).mission == DRAFT.mission
