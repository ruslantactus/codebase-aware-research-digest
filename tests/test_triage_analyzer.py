from datetime import datetime, timezone

from research_digest.analyzer import analyze_papers
from research_digest.config import FilterConfig
from research_digest.models import (
    PaperAssessment,
    ProjectProfile,
    TriageBatch,
    TriageResult,
)
from research_digest.triage import CHUNK_SIZE, triage_papers

PROFILE = ProjectProfile(
    summary="ACT imitation learning.",
    current_focus=["chunk stability"],
    pain_points=["slow sampling"],
    stack=["PyTorch"],
    keywords=["action chunking"],
    cross_domain_hints=["consistency models"],
    generated_at=datetime(2026, 7, 5, tzinfo=timezone.utc),
    sources=["x"],
)


def _assessment(**kwargs):
    defaults = dict(
        include=True, relevance=8, actionability=7, impact_vs_effort=6,
        what_it_is="w", why_it_matters="y", how_to_try="h",
        evidence=["pain point: slow sampling"], code_url=None,
    )
    defaults.update(kwargs)
    return PaperAssessment(**defaults)


def test_triage_keeps_only_above_threshold(fake_client_factory, make_paper):
    papers = [make_paper("2507.00001"), make_paper("2507.00002"), make_paper("2507.00003")]
    batch = TriageBatch(results=[
        TriageResult(arxiv_id="2507.00001", score=9, reason="direct hit"),
        TriageResult(arxiv_id="2507.00002", score=3, reason="unrelated"),
        TriageResult(arxiv_id="2507.00003", score=6, reason="borderline"),
        TriageResult(arxiv_id="9999.99999", score=10, reason="hallucinated id"),
    ])
    client = fake_client_factory([batch])
    kept = triage_papers(
        client, model="claude-haiku-4-5", profile=PROFILE, papers=papers, threshold=6
    )
    assert [p.arxiv_id for p, _ in kept] == ["2507.00001", "2507.00003"]
    assert kept[0][1].score == 9
    # prompt contains profile and paper ids
    user = client.messages.calls[0]["messages"][0]["content"]
    assert "chunk stability" in user
    assert "2507.00002" in user


def test_triage_chunks_large_batches(fake_client_factory, make_paper):
    papers = [make_paper(f"2507.{i:05d}") for i in range(CHUNK_SIZE + 5)]
    batches = [TriageBatch(results=[]), TriageBatch(results=[])]
    client = fake_client_factory(batches)
    triage_papers(client, model="m", profile=PROFILE, papers=papers, threshold=6)
    assert len(client.messages.calls) == 2


def test_analyze_filters_sorts_and_caps(fake_client_factory, make_paper):
    papers = [make_paper(f"2507.0000{i}", title=f"P{i}") for i in range(1, 5)]
    outputs = [
        _assessment(relevance=7, actionability=6, impact_vs_effort=5),   # keep (18)
        _assessment(include=False),                                       # excluded by model
        _assessment(relevance=9, actionability=9, impact_vs_effort=8),   # keep (26)
        _assessment(relevance=8, actionability=3),                        # below min_actionability
    ]
    client = fake_client_factory(outputs)
    cfg = FilterConfig(min_relevance=6, min_actionability=5, max_items=5)
    items = analyze_papers(
        client, model="claude-opus-4-8", profile=PROFILE, papers=papers, filter_cfg=cfg
    )
    assert [i.paper.title for i in items] == ["P3", "P1"]  # sorted by total score


def test_analyze_caps_max_items(fake_client_factory, make_paper):
    papers = [make_paper(f"2507.0000{i}") for i in range(1, 4)]
    client = fake_client_factory([_assessment(), _assessment(), _assessment()])
    cfg = FilterConfig(max_items=2)
    items = analyze_papers(client, model="m", profile=PROFILE, papers=papers, filter_cfg=cfg)
    assert len(items) == 2


def test_analyze_skips_failed_calls(fake_client_factory, make_paper):
    papers = [make_paper("2507.00001"), make_paper("2507.00002")]
    client = fake_client_factory([RuntimeError("api down"), _assessment()])
    cfg = FilterConfig()
    items = analyze_papers(client, model="m", profile=PROFILE, papers=papers, filter_cfg=cfg)
    assert len(items) == 1
    assert items[0].paper.arxiv_id == "2507.00002"
