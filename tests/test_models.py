from datetime import datetime, timezone

from research_digest.models import (
    Digest,
    DigestItem,
    PaperAssessment,
    ProjectProfile,
)


def test_assessment_total_score():
    a = PaperAssessment(include=True, relevance=8, actionability=7, impact_vs_effort=6)
    assert a.total_score == 21


def test_profile_compact_mentions_focus_and_pain():
    p = ProjectProfile(
        summary="ACT-style imitation learning on a 6-DoF arm.",
        current_focus=["action-chunk stability"],
        pain_points=["slow inference in policy/act_head.py"],
        stack=["PyTorch"],
        keywords=["action chunking"],
        cross_domain_hints=["consistency models"],
        generated_at=datetime(2026, 7, 5, tzinfo=timezone.utc),
        sources=["https://github.com/x/y"],
    )
    text = p.compact()
    assert "action-chunk stability" in text
    assert "slow inference in policy/act_head.py" in text
    assert "consistency models" in text


def test_paper_roundtrip(make_paper):
    p = make_paper()
    from research_digest.models import Paper

    restored = Paper.model_validate_json(p.model_dump_json())
    assert restored == p


def test_digest_holds_items(make_paper):
    item = DigestItem(
        paper=make_paper(),
        assessment=PaperAssessment(include=True, relevance=9, actionability=8, impact_vs_effort=7),
    )
    d = Digest(
        run_date=datetime(2026, 7, 5, tzinfo=timezone.utc).date(),
        project_name="robo",
        profile_summary="s",
        items=[item],
    )
    assert d.items[0].assessment.total_score == 24
