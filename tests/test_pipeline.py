from datetime import datetime, timezone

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
    current_focus=["chunk stability"],
    pain_points=["slow sampling"],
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
    return cfg


def test_full_run_writes_digest_and_memory(tmp_path, monkeypatch, fake_backend_factory, make_paper):
    cfg = _seed(tmp_path, monkeypatch, make_paper)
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
