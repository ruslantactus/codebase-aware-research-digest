from datetime import datetime, timezone

import pytest

from research_digest.analyzer import analyze_papers
from research_digest.config import FilterConfig
from research_digest.models import (
    ComponentArea,
    JargonTerm,
    PaperAssessment,
    ProjectProfile,
    TriageBatch,
    TriageResult,
)
from research_digest.triage import CHUNK_SIZE, triage_papers

PROFILE = ProjectProfile(
    summary="ACT imitation learning.",
    mission="Assembly-line manipulation with VLA policies.",
    progress="Policy training works; sim-to-real not started.",
    current_focus=["chunk stability"],
    pain_points=["slow sampling"],
    components=[
        ComponentArea(
            name="sim-to-real", status="not-started",
            needs="domain randomization for contact-rich tasks",
        )
    ],
    next_steps=["stand up a sim-to-real pipeline"],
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


def test_triage_keeps_only_above_threshold(fake_backend_factory, make_paper):
    papers = [make_paper("2507.00001"), make_paper("2507.00002"), make_paper("2507.00003")]
    batch = TriageBatch(results=[
        TriageResult(arxiv_id="2507.00001", score=9, reason="direct hit"),
        TriageResult(arxiv_id="2507.00002", score=3, reason="unrelated"),
        TriageResult(arxiv_id="2507.00003", score=6, reason="borderline"),
        TriageResult(arxiv_id="9999.99999", score=10, reason="hallucinated id"),
    ])
    backend = fake_backend_factory([batch])
    kept, scored = triage_papers(
        backend, model="claude-haiku-4-5", profile=PROFILE, papers=papers, threshold=6
    )
    assert [p.arxiv_id for p, _ in kept] == ["2507.00001", "2507.00003"]
    assert kept[0][1].score == 9
    # every real paper got a verdict; the hallucinated id is not counted
    assert scored == {"2507.00001", "2507.00002", "2507.00003"}
    # prompt contains profile and paper ids
    user = backend.calls[0]["user"]
    assert "chunk stability" in user
    assert "2507.00002" in user


def test_triage_system_prompt_scores_roadmap_fit(fake_backend_factory, make_paper):
    backend = fake_backend_factory([TriageBatch(results=[])])
    triage_papers(
        backend, model="m", profile=PROFILE, papers=[make_paper()], threshold=6
    )
    system = backend.calls[0]["system"]
    # roadmap matching: component needs and next steps score high even when
    # unrelated to this week's sprint focus
    assert "component's stated needs or an inferred next step" in system
    assert "unrelated to this week's sprint focus" in system
    # fit-not-similarity and cross-domain instructions survive
    assert "not for general topical similarity" in system
    assert "different field than the team's" in system


def test_triage_prompt_carries_components_and_next_steps(fake_backend_factory, make_paper):
    backend = fake_backend_factory([TriageBatch(results=[])])
    triage_papers(
        backend, model="m", profile=PROFILE, papers=[make_paper()], threshold=6
    )
    user = backend.calls[0]["user"]
    assert "sim-to-real [not-started]: domain randomization for contact-rich tasks" in user
    assert "stand up a sim-to-real pipeline" in user
    assert "Mission: Assembly-line manipulation with VLA policies." in user


def test_triage_weighs_reliability_and_sees_authors(fake_backend_factory, make_paper):
    backend = fake_backend_factory([TriageBatch(results=[])])
    many_authors = [f"Author {i}" for i in range(9)]
    triage_papers(
        backend, model="m", profile=PROFILE,
        papers=[make_paper(authors=many_authors)], threshold=6,
    )
    system = backend.calls[0]["system"]
    # reproducibility: concrete steps and open source weigh in
    assert "Reliability and adoptability gate the score" in system
    assert "concretely enough to reimplement" in system
    assert "Released code or other open-source artifacts are a major plus" in system
    # affordability: cheap tricks on established methods win, mega-scale loses
    assert "older policy architecture like ACT" in system
    assert "can be tested right away" in system
    assert "cannot realistically try them" in system
    # anti-hype: honest capability over headlines, affiliation never decisive
    assert "not the hype" in system
    assert "never score on affiliation alone" in system
    assert "score no higher than 5" in system
    # authors are shown (capped) so track record can inform the judgment
    user = backend.calls[0]["user"]
    assert "Authors: Author 0, Author 1, Author 2, Author 3, Author 4, Author 5 et al." in user


def test_triage_chunks_large_batches(fake_backend_factory, make_paper):
    papers = [make_paper(f"2507.{i:05d}") for i in range(CHUNK_SIZE + 5)]
    batches = [TriageBatch(results=[]), TriageBatch(results=[])]
    backend = fake_backend_factory(batches)
    kept, scored = triage_papers(
        backend, model="m", profile=PROFILE, papers=papers, threshold=6
    )
    assert len(backend.calls) == 2
    assert kept == []
    assert scored == set()  # the model omitted every paper


def test_triage_cross_chunk_hallucination_cannot_steal_score(
    fake_backend_factory, make_paper
):
    # Paper in chunk 2; chunk 1's response hallucinates its id with a top
    # score. The per-chunk id map must ignore it — it only counts if chunk 2
    # scores it itself.
    papers = [make_paper(f"2507.{i:05d}") for i in range(CHUNK_SIZE + 1)]
    stolen_id = papers[-1].arxiv_id  # lives in chunk 2
    batches = [
        TriageBatch(results=[TriageResult(arxiv_id=stolen_id, score=10, reason="fake")]),
        TriageBatch(results=[TriageResult(arxiv_id=stolen_id, score=2, reason="real")]),
    ]
    backend = fake_backend_factory(batches)
    kept, scored = triage_papers(
        backend, model="m", profile=PROFILE, papers=papers, threshold=6
    )
    assert kept == []  # the real verdict (2) is below threshold
    assert scored == {stolen_id}


def test_triage_one_chunk_fails_other_survives(fake_backend_factory, make_paper):
    papers = [make_paper(f"2507.{i:05d}") for i in range(CHUNK_SIZE + 2)]
    survivor = papers[-1].arxiv_id  # chunk 2
    other = papers[-2].arxiv_id     # chunk 2
    outputs = [
        RuntimeError("api down"),  # chunk 1 fails entirely
        TriageBatch(results=[
            TriageResult(arxiv_id=survivor, score=9, reason="hit"),
            TriageResult(arxiv_id=other, score=1, reason="miss"),
        ]),
    ]
    backend = fake_backend_factory(outputs)
    kept, scored = triage_papers(
        backend, model="m", profile=PROFILE, papers=papers, threshold=6
    )
    assert [p.arxiv_id for p, _ in kept] == [survivor]
    assert scored == {survivor, other}
    # chunk-1 papers got no verdict at all
    assert all(p.arxiv_id not in scored for p in papers[:CHUNK_SIZE])


def test_triage_raises_when_every_chunk_fails(fake_backend_factory, make_paper):
    papers = [make_paper(f"2507.{i:05d}") for i in range(CHUNK_SIZE + 2)]
    backend = fake_backend_factory([RuntimeError("down"), RuntimeError("down")])
    with pytest.raises(RuntimeError):
        triage_papers(backend, model="m", profile=PROFILE, papers=papers, threshold=6)


def test_analyze_filters_sorts_and_caps(fake_backend_factory, make_paper):
    papers = [make_paper(f"2507.0000{i}", title=f"P{i}") for i in range(1, 5)]
    outputs = [
        _assessment(relevance=7, actionability=6, impact_vs_effort=5),   # keep (18)
        _assessment(include=False),                                       # excluded by model
        _assessment(relevance=9, actionability=9, impact_vs_effort=8),   # keep (26)
        _assessment(relevance=8, actionability=3),                        # below min_actionability
    ]
    backend = fake_backend_factory(outputs)
    cfg = FilterConfig(min_relevance=6, min_actionability=5, max_items=5)
    items, failed = analyze_papers(
        backend, model="claude-opus-4-8", profile=PROFILE, papers=papers, filter_cfg=cfg
    )
    assert [i.paper.title for i in items] == ["P3", "P1"]  # sorted by total score
    assert failed == set()  # excluded/below-bar papers still got verdicts


def test_analyze_caps_max_items(fake_backend_factory, make_paper):
    papers = [make_paper(f"2507.0000{i}") for i in range(1, 4)]
    backend = fake_backend_factory([_assessment(), _assessment(), _assessment()])
    cfg = FilterConfig(max_items=2)
    items, failed = analyze_papers(
        backend, model="m", profile=PROFILE, papers=papers, filter_cfg=cfg
    )
    assert len(items) == 2
    assert failed == set()


def test_analyze_skips_failed_calls_and_reports_them(fake_backend_factory, make_paper):
    papers = [make_paper("2507.00001"), make_paper("2507.00002")]
    backend = fake_backend_factory([RuntimeError("api down"), _assessment()])
    cfg = FilterConfig()
    items, failed = analyze_papers(
        backend, model="m", profile=PROFILE, papers=papers, filter_cfg=cfg
    )
    assert len(items) == 1
    assert items[0].paper.arxiv_id == "2507.00002"
    assert failed == {"2507.00001"}


def test_analysis_prompt_asks_for_stack_compatibility_judgment(
    fake_backend_factory, make_paper
):
    backend = fake_backend_factory([_assessment()])
    analyze_papers(
        backend, model="m", profile=PROFILE, papers=[make_paper()], filter_cfg=FilterConfig()
    )
    system = backend.calls[0]["system"]
    assert "drops cleanly into the team's existing stack" in system
    assert "block or complicate integration" in system


def test_analysis_system_prompt_pins_bullet_format(fake_backend_factory, make_paper):
    backend = fake_backend_factory([_assessment()])
    analyze_papers(
        backend, model="m", profile=PROFILE, papers=[make_paper()], filter_cfg=FilterConfig()
    )
    system = backend.calls[0]["system"]
    # concise, scannable output: short what_it_is, bulleted why/how
    assert "at most 2 short sentences" in system
    assert '2-4 bullet lines, each starting with "- "' in system
    assert "exactly ONE" in system and "named profile item" in system
    assert "not prose paragraphs" in system


def test_analysis_system_prompt_pins_helps_with_chips(fake_backend_factory, make_paper):
    backend = fake_backend_factory([_assessment()])
    analyze_papers(
        backend, model="m", profile=PROFILE, papers=[make_paper()], filter_cfg=FilterConfig()
    )
    system = backend.calls[0]["system"]
    assert "helps_with: 2-5 short chips (2-6 words each)" in system
    assert "component, pain point, or" in system
    assert "reference actual profile items, not generic topics" in system


def test_analyze_threads_helps_with_onto_digest_item(fake_backend_factory, make_paper):
    papers = [make_paper("2507.00001"), make_paper("2507.00002")]
    backend = fake_backend_factory([
        _assessment(helps_with=["sim-to-real pipeline", "slow sampling"]),
        _assessment(),  # model returned no chips
    ])
    items, _ = analyze_papers(
        backend, model="m", profile=PROFILE, papers=papers, filter_cfg=FilterConfig()
    )
    by_id = {i.paper.arxiv_id: i.helps_with for i in items}
    assert by_id["2507.00001"] == ["sim-to-real pipeline", "slow sampling"]
    assert by_id["2507.00002"] == []


def test_analysis_system_prompt_pins_whats_new_instruction(fake_backend_factory, make_paper):
    backend = fake_backend_factory([_assessment()])
    analyze_papers(
        backend, model="m", profile=PROFILE, papers=[make_paper()], filter_cfg=FilterConfig()
    )
    system = backend.calls[0]["system"]
    assert "whats_new: 1-2 short sentences" in system
    assert "what this paper did that nobody did before" in system
    assert "smart engineer OUTSIDE this subfield gets it instantly" in system
    assert "everyday words, no acronyms" in system
    # the style example survives verbatim
    assert "consistency-distilled diffusion policy head" in system
    assert "in a single step instead of dozens" in system


def test_analysis_system_prompt_pins_jargon_marking_rules(fake_backend_factory, make_paper):
    backend = fake_backend_factory([_assessment()])
    analyze_papers(
        backend, model="m", profile=PROFILE, papers=[make_paper()], filter_cfg=FilterConfig()
    )
    system = backend.calls[0]["system"]
    # plain-language mandate covers every prose field
    assert "whats_new, what_it_is, the why_it_matters" in system
    assert "expand acronyms on first use" in system
    # double-bracket marking rule
    assert "wrap it in double square brackets like [[inverse kinematics]]" in system
    # every marked term needs a grounded, non-circular jargon entry
    assert "every marked term MUST have a jargon entry" in system
    assert "grounded in what the paper/abstract actually means" in system
    assert "never a circular definition" in system
    assert "not mark more than ~5 terms per paper" in system


def test_analyze_threads_whats_new_and_jargon_onto_digest_item(fake_backend_factory, make_paper):
    papers = [make_paper("2507.00001"), make_paper("2507.00002")]
    jargon = [JargonTerm(term="consistency model", explanation="A model that jumps to the answer in one step.")]
    backend = fake_backend_factory([
        _assessment(whats_new="Cut decision time from dozens of steps to one.", jargon=jargon),
        _assessment(),  # model returned neither
    ])
    items, _ = analyze_papers(
        backend, model="m", profile=PROFILE, papers=papers, filter_cfg=FilterConfig()
    )
    by_id = {i.paper.arxiv_id: i for i in items}
    assert by_id["2507.00001"].whats_new == "Cut decision time from dozens of steps to one."
    assert by_id["2507.00001"].jargon == jargon
    assert by_id["2507.00002"].whats_new == ""
    assert by_id["2507.00002"].jargon == []


def test_analysis_system_prompt_judges_against_roadmap(fake_backend_factory, make_paper):
    backend = fake_backend_factory([_assessment()])
    analyze_papers(
        backend, model="m", profile=PROFILE, papers=[make_paper()], filter_cfg=FilterConfig()
    )
    system = backend.calls[0]["system"]
    assert "Judge each paper against the WHOLE roadmap" in system
    assert "inferred next steps" in system
    # upcoming-need papers must say so explicitly in why_it_matters
    assert "serves an upcoming need rather than a current pain" in system
    assert "your roadmap points at X next; this gets you there" in system


def test_analysis_prompt_carries_components_and_next_steps(fake_backend_factory, make_paper):
    backend = fake_backend_factory([_assessment()])
    analyze_papers(
        backend, model="m", profile=PROFILE, papers=[make_paper()], filter_cfg=FilterConfig()
    )
    user = backend.calls[0]["user"]
    assert "sim-to-real [not-started]: domain randomization for contact-rich tasks" in user
    assert "stand up a sim-to-real pipeline" in user
    assert "Mission: Assembly-line manipulation with VLA policies." in user


def test_analysis_prompt_includes_adopted_block_when_present(fake_backend_factory, make_paper):
    backend = fake_backend_factory([_assessment()])
    adopted = ["- Consistency Policies (2506.11111) — merged into act_head"]
    analyze_papers(
        backend, model="m", profile=PROFILE, papers=[make_paper()],
        filter_cfg=FilterConfig(), adopted=adopted,
    )
    user = backend.calls[0]["user"]
    assert "Papers the team has ADOPTED (in active use in the codebase):" in user
    assert "Consistency Policies (2506.11111) — merged into act_head" in user


def test_analysis_prompt_omits_adopted_block_when_empty(fake_backend_factory, make_paper):
    backend = fake_backend_factory([_assessment(), _assessment()])
    analyze_papers(
        backend, model="m", profile=PROFILE, papers=[make_paper()], filter_cfg=FilterConfig()
    )
    analyze_papers(
        backend, model="m", profile=PROFILE, papers=[make_paper()],
        filter_cfg=FilterConfig(), adopted=[],
    )
    assert "ADOPTED" not in backend.calls[0]["user"]  # default
    assert "ADOPTED" not in backend.calls[1]["user"]  # explicit empty list


def test_analysis_system_prompt_pins_adopted_lineage_instruction(fake_backend_factory, make_paper):
    backend = fake_backend_factory([_assessment()])
    analyze_papers(
        backend, model="m", profile=PROFILE, papers=[make_paper()], filter_cfg=FilterConfig()
    )
    system = backend.calls[0]["system"]
    assert "extends, improves on, or builds on an adopted paper" in system
    assert "which you already use" in system
    assert "without inflating unrelated papers" in system


def test_analyze_prefers_source_verified_code_url(fake_backend_factory, make_paper):
    papers = [
        make_paper("2507.00001", code_url="https://github.com/source/verified"),
        make_paper("2507.00002"),  # no source-verified link
    ]
    backend = fake_backend_factory([
        _assessment(code_url="https://github.com/llm/guess"),
        _assessment(code_url="https://github.com/llm/fallback"),
    ])
    items, _ = analyze_papers(
        backend, model="m", profile=PROFILE, papers=papers, filter_cfg=FilterConfig()
    )
    by_id = {i.paper.arxiv_id: i.assessment.code_url for i in items}
    assert by_id["2507.00001"] == "https://github.com/source/verified"  # source wins
    assert by_id["2507.00002"] == "https://github.com/llm/fallback"     # LLM fallback


def test_analyze_threads_project_url_onto_digest_item(fake_backend_factory, make_paper):
    papers = [
        make_paper("2507.00001", project_url="https://x.github.io/y"),
        make_paper("2507.00002"),
    ]
    backend = fake_backend_factory([_assessment(), _assessment()])
    items, _ = analyze_papers(
        backend, model="m", profile=PROFILE, papers=papers, filter_cfg=FilterConfig()
    )
    by_id = {i.paper.arxiv_id: i.project_url for i in items}
    assert by_id["2507.00001"] == "https://x.github.io/y"
    assert by_id["2507.00002"] is None


def test_analyze_raises_when_every_paper_fails(fake_backend_factory, make_paper):
    papers = [make_paper("2507.00001"), make_paper("2507.00002")]
    backend = fake_backend_factory([RuntimeError("down"), RuntimeError("down")])
    with pytest.raises(RuntimeError):
        analyze_papers(
            backend, model="m", profile=PROFILE, papers=papers, filter_cfg=FilterConfig()
        )
