from datetime import datetime, timezone

import pytest

from research_digest import pipeline
from research_digest.config import Config
from research_digest.memory import Memory
from research_digest.models import (
    PaperAssessment,
    ProjectProfile,
    TriageBatch,
    TriageResult,
)
from research_digest.profiler import save_profile

PROFILE_FIELDS = dict(
    summary="ACT imitation learning.",
    mission="Assembly-line manipulation with VLA policies.",
    progress="Policy training works; sim-to-real not started.",
    current_focus=["chunk stability"],
    pain_points=["slow sampling"],
    components=[
        dict(name="sim-to-real", status="not-started",
             needs="domain randomization for contact-rich tasks")
    ],
    next_steps=["stand up a sim-to-real pipeline"],
    stack=["PyTorch"],
    keywords=["action chunking"],
    cross_domain_hints=["consistency models"],
)


def _config(tmp_path):
    return Config.model_validate(
        {
            "project": {"name": "robo"},
            "arxiv": {"categories": ["cs.RO"], "lookback_days": 2},
            "state_dir": str(tmp_path / "state"),
            "delivery": {"output_dir": str(tmp_path / "digests")},
        }
    )


def _fresh_profile():
    return ProjectProfile(
        **PROFILE_FIELDS, generated_at=datetime.now(timezone.utc), sources=["x"]
    )


def _seed(tmp_path, monkeypatch, make_paper):
    cfg = _config(tmp_path)
    save_profile(_fresh_profile(), cfg.state_dir)
    papers = [
        make_paper("2507.00001", title="Winner"),
        make_paper("2507.00002", title="Loser"),
    ]
    monkeypatch.setattr(pipeline, "fetch_recent_papers", lambda *a, **k: papers)
    monkeypatch.setattr(pipeline, "fetch_daily_papers", lambda *a, **k: [])
    return cfg


def test_full_run_writes_digest_and_memory(tmp_path, monkeypatch, fake_backend_factory, make_paper):
    cfg = _seed(tmp_path, monkeypatch, make_paper)
    seeded = Memory.load(cfg.state_dir)
    seeded.add_rating("2506.99999", "adopted", note="already shipped")
    seeded.save()
    backend = fake_backend_factory(
        [
            TriageBatch(
                results=[
                    TriageResult(arxiv_id="2507.00001", score=9, reason="hit"),
                    TriageResult(arxiv_id="2507.00002", score=2, reason="miss"),
                ]
            ),
            PaperAssessment(
                include=True, relevance=9, actionability=8, impact_vs_effort=7,
                what_it_is="w", why_it_matters="y", how_to_try="h",
            ),
        ]
    )
    path = pipeline.run_pipeline(cfg, backend=backend)
    assert path is not None and path.exists()
    text = path.read_text()
    assert "Winner" in text
    assert "Loser" not in text
    mem = Memory.load(cfg.state_dir)
    assert mem.seen_count == 2
    assert mem.data["seen"]["2507.00001"]["included"] is True
    assert mem.data["seen"]["2507.00002"]["included"] is False
    # Adopted papers flow from memory into the analysis prompt.
    analysis_call = backend.calls[-1]
    assert "Papers the team has ADOPTED (in active use in the codebase):" in analysis_call["user"]
    assert "2506.99999" in analysis_call["user"]
    assert "already shipped" in analysis_call["user"]


def test_second_run_keeps_existing_digest(tmp_path, monkeypatch, fake_backend_factory, make_paper):
    cfg = _seed(tmp_path, monkeypatch, make_paper)
    first = fake_backend_factory(
        [
            TriageBatch(
                results=[
                    TriageResult(arxiv_id="2507.00001", score=9, reason="r"),
                    TriageResult(arxiv_id="2507.00002", score=2, reason="miss"),
                ]
            ),
            PaperAssessment(include=True, relevance=9, actionability=8, impact_vs_effort=7),
        ]
    )
    pipeline.run_pipeline(cfg, backend=first)
    # Second run: same fetched papers, all already seen. A backend with no queued
    # outputs proves no triage/analysis calls happen — and the real digest from
    # the first run must NOT be clobbered by an empty one.
    empty_backend = fake_backend_factory([])
    path = pipeline.run_pipeline(cfg, backend=empty_backend)
    assert path is not None
    assert "Winner" in path.read_text()


def test_no_new_papers_and_no_existing_digest_writes_honest_empty(
    tmp_path, monkeypatch, fake_backend_factory, make_paper
):
    cfg = _config(tmp_path)
    save_profile(_fresh_profile(), cfg.state_dir)
    monkeypatch.setattr(pipeline, "fetch_recent_papers", lambda *a, **k: [])
    monkeypatch.setattr(pipeline, "fetch_daily_papers", lambda *a, **k: [])
    path = pipeline.run_pipeline(cfg, backend=fake_backend_factory([]))
    assert path is not None
    text = path.read_text()
    assert "Nothing cleared the bar" in text
    assert "ACT imitation learning." in text  # profile summary from cache


def test_dry_run_makes_no_llm_calls_and_writes_nothing(tmp_path, monkeypatch, fake_backend_factory, make_paper):
    cfg = _seed(tmp_path, monkeypatch, make_paper)
    path = pipeline.run_pipeline(cfg, dry_run=True, backend=fake_backend_factory([]))
    assert path is None
    assert not (tmp_path / "digests").exists()
    assert Memory.load(cfg.state_dir).seen_count == 0


def test_dry_run_reports_stale_when_repo_list_changed(
    tmp_path, monkeypatch, fake_backend_factory, make_paper, caplog
):
    # The cache is fresh by age but was built from a different repo list; the
    # real run would rebuild, so the dry-run label must not claim "fresh".
    cfg = _seed(tmp_path, monkeypatch, make_paper)  # cached profile has repos=[]
    cfg.repos = ["https://github.com/o/r"]
    with caplog.at_level("INFO"):
        path = pipeline.run_pipeline(cfg, dry_run=True, backend=fake_backend_factory([]))
    assert path is None
    messages = [r.getMessage() for r in caplog.records]
    assert any("stale (repo list changed)" in m for m in messages)
    assert not any("fresh" in m for m in messages)


def test_dry_run_reports_fresh_when_age_and_repos_match(
    tmp_path, monkeypatch, fake_backend_factory, make_paper, caplog
):
    cfg = _seed(tmp_path, monkeypatch, make_paper)  # repos=[] on both sides
    with caplog.at_level("INFO"):
        pipeline.run_pipeline(cfg, dry_run=True, backend=fake_backend_factory([]))
    assert any("fresh" in r.getMessage() for r in caplog.records)


def test_paper_omitted_by_triage_stays_unseen(tmp_path, monkeypatch, fake_backend_factory, make_paper):
    # Triage returns a verdict for only one of two papers; the omitted one
    # must NOT be marked seen so the next run retries it.
    cfg = _seed(tmp_path, monkeypatch, make_paper)
    backend = fake_backend_factory(
        [
            TriageBatch(results=[TriageResult(arxiv_id="2507.00001", score=9, reason="hit")]),
            PaperAssessment(include=True, relevance=9, actionability=8, impact_vs_effort=7),
        ]
    )
    pipeline.run_pipeline(cfg, backend=backend)
    mem = Memory.load(cfg.state_dir)
    assert "2507.00001" in mem.data["seen"]
    assert "2507.00002" not in mem.data["seen"]  # no verdict -> retried next run


def test_paper_with_failed_analysis_stays_unseen(tmp_path, monkeypatch, fake_backend_factory, make_paper):
    # Both papers get triage verdicts and both are kept, but the analysis call
    # errors for one of them — that one must stay unseen.
    cfg = _seed(tmp_path, monkeypatch, make_paper)
    backend = fake_backend_factory(
        [
            TriageBatch(
                results=[
                    TriageResult(arxiv_id="2507.00001", score=9, reason="hit"),
                    TriageResult(arxiv_id="2507.00002", score=8, reason="hit"),
                ]
            ),
            PaperAssessment(include=True, relevance=9, actionability=8, impact_vs_effort=7),
            RuntimeError("analysis api error"),
        ]
    )
    path = pipeline.run_pipeline(cfg, backend=backend)
    assert path is not None
    mem = Memory.load(cfg.state_dir)
    assert "2507.00001" in mem.data["seen"]
    assert "2507.00002" not in mem.data["seen"]  # failed analysis -> retried


def test_hf_merge_keeps_arxiv_copy_and_enriches_code_url(
    tmp_path, monkeypatch, fake_backend_factory, make_paper
):
    cfg = _config(tmp_path)
    save_profile(_fresh_profile(), cfg.state_dir)
    arxiv_papers = [
        make_paper("2507.00001", title="Winner"),
        make_paper("2507.00002", title="Loser"),
    ]
    hf_papers = [
        # Overlaps an arXiv paper: HF metadata must lose, but its code and
        # project-page links win.
        make_paper(
            "2507.00001", title="HF Duplicate",
            code_url="https://github.com/x/y",
            project_url="https://x.github.io/y",
        ),
        make_paper("2507.00099", title="HF Gem", code_url="https://github.com/x/gem"),
    ]
    monkeypatch.setattr(pipeline, "fetch_recent_papers", lambda *a, **k: arxiv_papers)
    monkeypatch.setattr(pipeline, "fetch_daily_papers", lambda *a, **k: hf_papers)
    captured = {}
    real_triage = pipeline.triage_papers
    def spy(*args, **kwargs):
        captured["papers"] = kwargs["papers"]
        return real_triage(*args, **kwargs)
    monkeypatch.setattr(pipeline, "triage_papers", spy)
    backend = fake_backend_factory(
        [
            TriageBatch(
                results=[
                    TriageResult(arxiv_id="2507.00001", score=9, reason="hit"),
                    TriageResult(arxiv_id="2507.00002", score=2, reason="miss"),
                    TriageResult(arxiv_id="2507.00099", score=8, reason="hit"),
                ]
            ),
            PaperAssessment(
                include=True, relevance=9, actionability=8, impact_vs_effort=7,
                what_it_is="w", why_it_matters="y", how_to_try="h",
            ),
            PaperAssessment(
                include=True, relevance=8, actionability=7, impact_vs_effort=7,
                what_it_is="w", why_it_matters="y", how_to_try="h",
            ),
        ]
    )
    path = pipeline.run_pipeline(cfg, backend=backend)
    by_id = {p.arxiv_id: p for p in captured["papers"]}
    assert set(by_id) == {"2507.00001", "2507.00002", "2507.00099"}
    assert by_id["2507.00001"].title == "Winner"  # arXiv copy kept
    assert by_id["2507.00001"].code_url == "https://github.com/x/y"  # HF enrichment
    assert by_id["2507.00001"].project_url == "https://x.github.io/y"  # ditto
    text = path.read_text()
    # Merged total, honestly counted AND honestly attributed to both sources.
    assert "**Scanned:** 3 new papers (arXiv: cs.RO + HF daily papers)" in text
    assert "HF Gem" in text  # HF-only paper flows through triage + analysis


def test_hf_fetch_failure_degrades_to_arxiv_only(
    tmp_path, monkeypatch, fake_backend_factory, make_paper, caplog
):
    cfg = _seed(tmp_path, monkeypatch, make_paper)
    def boom(*a, **k):
        raise RuntimeError("hf outage")
    monkeypatch.setattr(pipeline, "fetch_daily_papers", boom)
    backend = fake_backend_factory(
        [
            TriageBatch(
                results=[
                    TriageResult(arxiv_id="2507.00001", score=9, reason="hit"),
                    TriageResult(arxiv_id="2507.00002", score=2, reason="miss"),
                ]
            ),
            PaperAssessment(
                include=True, relevance=9, actionability=8, impact_vs_effort=7,
                what_it_is="w", why_it_matters="y", how_to_try="h",
            ),
        ]
    )
    with caplog.at_level("WARNING"):
        path = pipeline.run_pipeline(cfg, backend=backend)
    assert path is not None
    text = path.read_text()
    assert "Winner" in text
    # HF never made it into the run, so the header must not claim it did.
    assert "**Scanned:** 2 new papers in cs.RO" in text
    assert any("HF daily papers fetch failed" in r.message for r in caplog.records)


def test_hf_source_disabled_skips_fetch(tmp_path, monkeypatch, fake_backend_factory, make_paper):
    cfg = _seed(tmp_path, monkeypatch, make_paper)
    cfg.sources.hf_daily_papers = False
    def fail(*a, **k):
        raise AssertionError("fetch_daily_papers must not be called when disabled")
    monkeypatch.setattr(pipeline, "fetch_daily_papers", fail)
    path = pipeline.run_pipeline(cfg, dry_run=True, backend=fake_backend_factory([]))
    assert path is None


def test_stop_requested_cancels_before_llm_stages(
    tmp_path, monkeypatch, fake_backend_factory, make_paper
):
    cfg = _seed(tmp_path, monkeypatch, make_paper)
    # An empty backend proves no LLM call happens before the cancellation.
    with pytest.raises(pipeline.RunCancelled, match="Stage 2"):
        pipeline.run_pipeline(
            cfg, backend=fake_backend_factory([]), stop_requested=lambda: True
        )
    assert not (tmp_path / "digests").exists()  # no digest written
    assert Memory.load(cfg.state_dir).seen_count == 0  # nothing marked seen


def test_stop_between_stages_skips_remaining_llm_calls(
    tmp_path, monkeypatch, fake_backend_factory, make_paper
):
    # Stop flips true after triage: the run aborts before deep assessment,
    # writes nothing, and leaves every paper unseen for a full retry.
    cfg = _seed(tmp_path, monkeypatch, make_paper)
    backend = fake_backend_factory(
        [
            TriageBatch(
                results=[
                    TriageResult(arxiv_id="2507.00001", score=9, reason="hit"),
                    TriageResult(arxiv_id="2507.00002", score=2, reason="miss"),
                ]
            ),
            # no assessment queued: reaching Stage 4 would exhaust the backend
        ]
    )
    answers = iter([False, False, True])  # stage-2, stage-3, stage-4 checkpoints
    with pytest.raises(pipeline.RunCancelled, match="Stage 4"):
        pipeline.run_pipeline(
            cfg, backend=backend, stop_requested=lambda: next(answers)
        )
    assert not (tmp_path / "digests").exists()
    assert Memory.load(cfg.state_dir).seen_count == 0  # triaged papers retried too


def test_same_day_rerun_with_new_papers_writes_suffixed_digest(
    tmp_path, monkeypatch, fake_backend_factory, make_paper
):
    cfg = _seed(tmp_path, monkeypatch, make_paper)
    first_backend = fake_backend_factory(
        [
            TriageBatch(
                results=[
                    TriageResult(arxiv_id="2507.00001", score=9, reason="hit"),
                    TriageResult(arxiv_id="2507.00002", score=2, reason="miss"),
                ]
            ),
            PaperAssessment(
                include=True, relevance=9, actionability=8, impact_vs_effort=7,
                what_it_is="w", why_it_matters="y", how_to_try="h",
            ),
        ]
    )
    first = pipeline.run_pipeline(cfg, backend=first_backend)

    # Later the same day, a new paper appears.
    new_papers = [make_paper("2507.00003", title="Late Arrival")]
    monkeypatch.setattr(pipeline, "fetch_recent_papers", lambda *a, **k: new_papers)
    second_backend = fake_backend_factory(
        [
            TriageBatch(results=[TriageResult(arxiv_id="2507.00003", score=9, reason="hit")]),
            PaperAssessment(
                include=True, relevance=9, actionability=8, impact_vs_effort=7,
                what_it_is="w", why_it_matters="y", how_to_try="h",
            ),
        ]
    )
    second = pipeline.run_pipeline(cfg, backend=second_backend)

    assert first is not None and second is not None
    assert second != first
    assert second.name == f"{first.stem}-2.md"
    assert "Winner" in first.read_text()          # morning digest intact
    assert "Late Arrival" in second.read_text()
