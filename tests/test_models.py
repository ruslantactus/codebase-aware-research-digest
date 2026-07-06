from datetime import datetime, timezone

from research_digest.models import (
    ComponentArea,
    Digest,
    DigestItem,
    JargonTerm,
    PaperAssessment,
    ProjectProfile,
)


def _profile(**kwargs):
    defaults = dict(
        summary="ACT-style imitation learning on a 6-DoF arm.",
        mission="Autonomous assembly-line manipulation with VLA policies.",
        progress="Policy training is solid; perception is mid-flight; sim-to-real untouched.",
        current_focus=["action-chunk stability"],
        pain_points=["slow inference in policy/act_head.py"],
        components=[
            ComponentArea(
                name="perception",
                status="in-progress",
                needs="robust 6-DoF pose estimation under occlusion",
            ),
            ComponentArea(
                name="sim-to-real",
                status="not-started",
                needs="domain randomization recipes for contact-rich tasks",
            ),
        ],
        next_steps=["stand up a sim-to-real pipeline"],
        stack=["PyTorch"],
        keywords=["action chunking"],
        cross_domain_hints=["consistency models"],
        generated_at=datetime(2026, 7, 5, tzinfo=timezone.utc),
        sources=["https://github.com/x/y"],
    )
    defaults.update(kwargs)
    return ProjectProfile(**defaults)


def test_assessment_total_score():
    a = PaperAssessment(include=True, relevance=8, actionability=7, impact_vs_effort=6)
    assert a.total_score == 21


def test_assessment_helps_with_defaults_empty():
    a = PaperAssessment(include=True, relevance=8, actionability=7, impact_vs_effort=6)
    assert a.helps_with == []


def test_assessment_holds_helps_with_chips():
    a = PaperAssessment(
        include=True, relevance=8, actionability=7, impact_vs_effort=6,
        helps_with=["IL training loop", "camera-shift robustness"],
    )
    assert a.helps_with == ["IL training loop", "camera-shift robustness"]


def test_digest_item_carries_helps_with(make_paper):
    chips = ["sim-to-real pipeline", "slow sampling"]
    item = DigestItem(
        paper=make_paper(),
        assessment=PaperAssessment(
            include=True, relevance=9, actionability=8, impact_vs_effort=7,
            helps_with=chips,
        ),
        helps_with=chips,
    )
    assert item.helps_with == chips
    assert item.assessment.helps_with == chips


def test_digest_item_helps_with_defaults_empty(make_paper):
    item = DigestItem(
        paper=make_paper(),
        assessment=PaperAssessment(include=True, relevance=9, actionability=8, impact_vs_effort=7),
    )
    assert item.helps_with == []


def test_jargon_term_holds_term_and_explanation():
    j = JargonTerm(
        term="inverse kinematics",
        explanation="Working backwards from where the hand should be to the joint angles.",
    )
    assert j.term == "inverse kinematics"
    assert j.explanation.startswith("Working backwards")


def test_assessment_whats_new_and_jargon_default_empty():
    a = PaperAssessment(include=True, relevance=8, actionability=7, impact_vs_effort=6)
    assert a.whats_new == ""
    assert a.jargon == []


def test_assessment_holds_whats_new_and_jargon():
    a = PaperAssessment(
        include=True, relevance=8, actionability=7, impact_vs_effort=6,
        whats_new="Made the robot decide its next moves in one step instead of dozens.",
        jargon=[JargonTerm(term="diffusion policy", explanation="A way to pick actions by refining noise.")],
    )
    assert a.whats_new.startswith("Made the robot")
    assert a.jargon[0].term == "diffusion policy"


def test_digest_item_carries_whats_new_and_jargon(make_paper):
    whats_new = "First to run the whole thing in one step."
    jargon = [JargonTerm(term="distillation", explanation="Training a small fast model to copy a slow one.")]
    item = DigestItem(
        paper=make_paper(),
        assessment=PaperAssessment(
            include=True, relevance=9, actionability=8, impact_vs_effort=7,
            whats_new=whats_new, jargon=jargon,
        ),
        whats_new=whats_new,
        jargon=jargon,
    )
    assert item.whats_new == whats_new
    assert item.jargon == jargon
    assert item.assessment.whats_new == whats_new
    assert item.assessment.jargon == jargon


def test_digest_item_whats_new_and_jargon_default_empty(make_paper):
    item = DigestItem(
        paper=make_paper(),
        assessment=PaperAssessment(include=True, relevance=9, actionability=8, impact_vs_effort=7),
    )
    assert item.whats_new == ""
    assert item.jargon == []


def test_component_area_holds_status_and_needs():
    c = ComponentArea(name="safety", status="not-started", needs="collision avoidance guarantees")
    assert c.name == "safety"
    assert c.status == "not-started"
    assert c.needs == "collision avoidance guarantees"


def test_profile_compact_mentions_focus_and_pain():
    text = _profile().compact()
    assert "action-chunk stability" in text
    assert "slow inference in policy/act_head.py" in text
    assert "consistency models" in text


def test_profile_compact_renders_mission_progress_components_next_steps():
    text = _profile().compact()
    assert "Mission: Autonomous assembly-line manipulation with VLA policies." in text
    assert "Progress: Policy training is solid" in text
    # components render one line each: "name [status]: needs"
    assert "- perception [in-progress]: robust 6-DoF pose estimation under occlusion" in text
    assert "- sim-to-real [not-started]: domain randomization recipes for contact-rich tasks" in text
    assert "Inferred next steps:" in text
    assert "- stand up a sim-to-real pipeline" in text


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
