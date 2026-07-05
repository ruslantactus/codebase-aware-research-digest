from datetime import date

from research_digest.config import Config
from research_digest.deliver import deliver, write_digest
from research_digest.digest import render_digest
from research_digest.memory import Memory
from research_digest.models import Digest, DigestItem, PaperAssessment


def test_memory_roundtrip_and_filtering(tmp_path, make_paper):
    mem = Memory.load(tmp_path)
    papers = [make_paper("2507.00001", title="Kept"), make_paper("2507.00002")]
    assert mem.filter_unseen(papers) == papers
    mem.record_run(date(2026, 7, 5), papers, included_ids={"2507.00001"})
    mem.save()

    mem2 = Memory.load(tmp_path)
    assert mem2.filter_unseen(papers) == []
    assert mem2.seen_count == 2


def test_memory_ratings_and_feedback(tmp_path, make_paper):
    mem = Memory.load(tmp_path)
    mem.record_run(date(2026, 7, 5), [make_paper("2507.00001", title="Great Paper")], {"2507.00001"})
    mem.add_rating("2507.00001", "up", note="worked well")
    mem.add_rating("2507.00002", "down")
    mem.save()

    fb = Memory.load(tmp_path).recent_feedback()
    assert "[UP] Great Paper — worked well" in fb
    assert "[DOWN] 2507.00002" in fb
    assert Memory.load(tmp_path / "empty").recent_feedback() == ""


def _digest(items, make_paper=None):
    return Digest(
        run_date=date(2026, 7, 5),
        project_name="robo",
        profile_summary="ACT imitation learning on a 6-DoF arm.",
        categories=["cs.RO"],
        papers_scanned=100,
        papers_triaged=8,
        items=items,
    )


def test_render_digest_with_items(make_paper):
    item = DigestItem(
        paper=make_paper(title="Consistency Policies", comment="code at github.com/x/y"),
        assessment=PaperAssessment(
            include=True, relevance=9, actionability=8, impact_vs_effort=7,
            what_it_is="Replaces diffusion sampling.",
            why_it_matters="Targets the slow sampling loop.",
            how_to_try="Swap the loop in act_head.py.",
            evidence=["pain point: slow sampling"],
            code_url="https://github.com/x/y",
        ),
    )
    md = render_digest(_digest([item]))
    assert "# Research Digest — 2026-07-05" in md
    assert "Consistency Policies" in md
    assert "relevance 9/10" in md
    assert "**What it is:**" in md
    assert "**How to try it:**" in md
    assert "https://github.com/x/y" in md
    assert "pain point: slow sampling" in md


def test_render_empty_digest():
    md = render_digest(_digest([]))
    assert "Nothing cleared the bar today" in md
    assert "100" in md  # scanned count still reported


def test_write_digest(tmp_path):
    path = write_digest("# hello", date(2026, 7, 5), tmp_path / "out")
    assert path.name == "2026-07-05.md"
    assert path.read_text() == "# hello"


def test_deliver_writes_file_without_slack(tmp_path, monkeypatch):
    cfg = Config.model_validate({"delivery": {"output_dir": str(tmp_path / "d")}})
    d = _digest([])
    path = deliver("body", d, cfg)
    assert path.exists()
