import json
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


def test_render_helps_with_chips_after_scores(make_paper):
    item = DigestItem(
        paper=make_paper(title="Chunked Consistency"),
        assessment=PaperAssessment(
            include=True, relevance=9, actionability=8, impact_vs_effort=7,
            helps_with=["IL training loop", "camera-shift robustness"],
        ),
    )
    md = render_digest(_digest([item]))
    assert "**Helps with:** IL training loop · camera-shift robustness" in md
    # chips sit between the scores line and the what-it-is section
    assert md.index("**Scores:**") < md.index("**Helps with:**") < md.index("**What it is:**")


def test_render_omits_helps_with_when_empty(make_paper):
    item = DigestItem(
        paper=make_paper(),
        assessment=PaperAssessment(
            include=True, relevance=8, actionability=7, impact_vs_effort=6,
        ),
    )
    md = render_digest(_digest([item]))
    assert "**Helps with:**" not in md


def test_render_bullet_fields_become_markdown_lists(make_paper):
    item = DigestItem(
        paper=make_paper(title="Bulleted"),
        assessment=PaperAssessment(
            include=True, relevance=9, actionability=8, impact_vs_effort=7,
            what_it_is="Distills diffusion into one step.",
            why_it_matters=(
                "- Cuts the slow sampling pain point\n"
                "- Roadmap points at sim-to-real next"
            ),
            how_to_try=(
                "- Swap the sampler in policy/act_head.py\n"
                "- Drops into PyTorch; ~1 day"
            ),
        ),
    )
    md = render_digest(_digest([item]))
    # "- " model output renders as a real list under the bold label
    assert (
        "**Why it matters to us:**\n\n"
        "- Cuts the slow sampling pain point\n"
        "- Roadmap points at sim-to-real next"
    ) in md
    assert (
        "**How to try it:**\n\n"
        "- Swap the sampler in policy/act_head.py\n"
        "- Drops into PyTorch; ~1 day"
    ) in md
    # prose stays inline after its label
    assert "**What it is:** Distills diffusion into one step." in md


def test_render_prose_fields_stay_inline(make_paper):
    item = DigestItem(
        paper=make_paper(title="Prose"),
        assessment=PaperAssessment(
            include=True, relevance=8, actionability=7, impact_vs_effort=6,
            why_it_matters="Targets the slow sampling loop.",
            how_to_try="Swap the loop in act_head.py.",
        ),
    )
    md = render_digest(_digest([item]))
    assert "**Why it matters to us:** Targets the slow sampling loop." in md
    assert "**How to try it:** Swap the loop in act_head.py." in md


def test_render_item_links_project_page_separately_from_code(make_paper):
    item = DigestItem(
        paper=make_paper(title="With Demo Site"),
        assessment=PaperAssessment(
            include=True, relevance=8, actionability=7, impact_vs_effort=6,
            code_url="https://github.com/x/y",
        ),
        project_url="https://x.github.io/y",
    )
    md = render_digest(_digest([item]))
    assert "[code](https://github.com/x/y) · [project page](https://x.github.io/y)" in md


def test_render_item_project_page_without_code(make_paper):
    item = DigestItem(
        paper=make_paper(title="Demo Only"),
        assessment=PaperAssessment(
            include=True, relevance=8, actionability=7, impact_vs_effort=6,
        ),
        project_url="https://x.github.io/z",
    )
    md = render_digest(_digest([item]))
    assert "[project page](https://x.github.io/z)" in md
    assert "[code]" not in md  # a project page must not be dressed up as code


def test_render_header_uses_source_label_when_set():
    d = _digest([])
    d.source_label = "(arXiv: cs.RO + HF daily papers)"
    md = render_digest(d)
    assert "**Scanned:** 100 new papers (arXiv: cs.RO + HF daily papers)" in md
    assert " in cs.RO" not in md


def test_render_header_falls_back_to_categories():
    md = render_digest(_digest([]))  # no source_label set
    assert "**Scanned:** 100 new papers in cs.RO" in md


def test_render_empty_digest():
    md = render_digest(_digest([]))
    assert "Nothing cleared the bar today" in md
    assert "100" in md  # scanned count still reported


def test_memory_load_tolerates_non_dict_json(tmp_path):
    (tmp_path / "memory.json").write_text("[1, 2, 3]", encoding="utf-8")
    mem = Memory.load(tmp_path)
    assert mem.seen_count == 0
    assert mem.recent_feedback() == ""
    (tmp_path / "memory.json").write_text("null", encoding="utf-8")
    assert Memory.load(tmp_path).seen_count == 0


def test_memory_save_is_atomic_and_leaves_no_temp_files(tmp_path, make_paper):
    mem = Memory.load(tmp_path)
    mem.record_run(date(2026, 7, 5), [make_paper("2507.00001")], set())
    mem.save()
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ["memory.json"]
    assert Memory.load(tmp_path).seen_count == 1


def test_memory_merge_on_save_keeps_concurrent_writes(tmp_path, make_paper):
    # A `run` loads memory, then a concurrent `rate` (and another run's seen
    # entry) writes to the file before the first process saves. The save must
    # merge instead of clobbering.
    run_mem = Memory.load(tmp_path)
    run_mem.record_run(date(2026, 7, 5), [make_paper("2507.00001", title="Run Paper")], set())
    run_mem.add_rating("2507.00009", "up", note="from the run process")

    concurrent = Memory.load(tmp_path)  # loads the same (empty) file
    concurrent.record_run(date(2026, 7, 5), [make_paper("2507.00002", title="Other")], set())
    concurrent.add_rating("2507.00002", "down", note="concurrent rate")
    concurrent.save()  # lands on disk first

    run_mem.save()  # must not wipe the concurrent seen entry or rating

    final = Memory.load(tmp_path)
    assert set(final.data["seen"]) == {"2507.00001", "2507.00002"}
    ratings = [(r["arxiv_id"], r["rating"]) for r in final.data["ratings"]]
    assert ("2507.00002", "down") in ratings
    assert ("2507.00009", "up") in ratings
    assert len(ratings) == 2  # no duplicates from re-appending loaded ratings


def test_recent_feedback_shows_adopted_label(tmp_path, make_paper):
    mem = Memory.load(tmp_path)
    mem.record_run(date(2026, 7, 5), [make_paper("2507.00001", title="Shipped Paper")], set())
    mem.add_rating("2507.00001", "adopted", note="merged into act_head")
    assert "[ADOPTED] Shipped Paper — merged into act_head" in mem.recent_feedback()


def test_adopted_rating_survives_merge_on_save(tmp_path, make_paper):
    run_mem = Memory.load(tmp_path)
    run_mem.record_run(date(2026, 7, 5), [make_paper("2507.00001", title="Shipped")], set())
    run_mem.add_rating("2507.00001", "adopted", note="in prod")

    concurrent = Memory.load(tmp_path)  # loads the same (empty) file
    concurrent.add_rating("2507.00002", "up", note="concurrent rate")
    concurrent.save()  # lands on disk first

    run_mem.save()  # must not wipe the concurrent rating, nor lose the adoption
    final = Memory.load(tmp_path)
    ratings = [(r["arxiv_id"], r["rating"]) for r in final.data["ratings"]]
    assert ("2507.00001", "adopted") in ratings
    assert ("2507.00002", "up") in ratings
    assert final.adopted_papers() == ["- Shipped (2507.00001) — in prod"]


def test_adopted_papers_is_all_time_and_note_optional(tmp_path, make_paper):
    mem = Memory.load(tmp_path)
    mem.record_run(date(2026, 7, 5), [make_paper("2507.00001", title="Old Adopt")], set())
    mem.add_rating("2507.00001", "adopted")  # no note
    for i in range(25):  # push the adoption out of the recent-feedback window
        mem.add_rating(f"2507.1{i:04d}", "up")
    assert "[ADOPTED]" not in mem.recent_feedback()  # windowed view moved on
    assert mem.adopted_papers() == ["- Old Adopt (2507.00001)"]  # durable, no trailing note
    assert Memory.load(tmp_path / "empty").adopted_papers() == []


def test_adopted_papers_rerate_updates_single_line(tmp_path, make_paper):
    mem = Memory.load(tmp_path)
    mem.record_run(date(2026, 7, 5), [make_paper("2507.00001", title="Shipped")], set())
    mem.add_rating("2507.00001", "adopted", note="v1 in prod")
    mem.add_rating("2507.00001", "adopted", note="now also in the planner")
    assert mem.adopted_papers() == ["- Shipped (2507.00001) — now also in the planner"]


def test_adopted_papers_later_down_rating_retracts_adoption(tmp_path, make_paper):
    mem = Memory.load(tmp_path)
    mem.record_run(date(2026, 7, 5), [make_paper("2507.00001", title="Regretted")], set())
    mem.add_rating("2507.00001", "adopted", note="in prod")
    mem.add_rating("2507.00001", "down", note="ripped out, too slow")
    assert mem.adopted_papers() == []
    # ...and adopting it again afterwards restores it with the fresh note.
    mem.add_rating("2507.00001", "adopted", note="back in after the fix")
    assert mem.adopted_papers() == ["- Regretted (2507.00001) — back in after the fix"]


def test_adopted_papers_keeps_order_for_distinct_ids(tmp_path, make_paper):
    mem = Memory.load(tmp_path)
    mem.record_run(
        date(2026, 7, 5),
        [make_paper("2507.00001", title="First"), make_paper("2507.00002", title="Second")],
        set(),
    )
    mem.add_rating("2507.00001", "adopted")
    mem.add_rating("2507.00002", "adopted")
    assert mem.adopted_papers() == [
        "- First (2507.00001)",
        "- Second (2507.00002)",
    ]


def test_legacy_ratings_file_without_adopted_still_loads(tmp_path):
    (tmp_path / "memory.json").write_text(
        json.dumps({
            "seen": {},
            "ratings": [
                {"arxiv_id": "2507.00001", "rating": "up", "note": "",
                 "title": "Old Up", "date": "2026-07-01T00:00:00+00:00"},
                {"arxiv_id": "2507.00002", "rating": "down", "note": "meh",
                 "title": "Old Down", "date": "2026-07-02T00:00:00+00:00"},
            ],
        }),
        encoding="utf-8",
    )
    mem = Memory.load(tmp_path)
    fb = mem.recent_feedback()
    assert "[UP] Old Up" in fb
    assert "[DOWN] Old Down — meh" in fb
    assert mem.adopted_papers() == []


def test_add_rating_normalizes_version_suffix(tmp_path, make_paper):
    mem = Memory.load(tmp_path)
    mem.record_run(date(2026, 7, 5), [make_paper("2507.00001", title="Great Paper")], set())
    mem.add_rating("2507.00001v2", "up")
    mem.save()
    ratings = Memory.load(tmp_path).data["ratings"]
    assert ratings[0]["arxiv_id"] == "2507.00001"
    assert ratings[0]["title"] == "Great Paper"  # base-id lookup found the title


def test_write_digest(tmp_path):
    path = write_digest("# hello", _digest([]), tmp_path / "out")
    assert path.name == "2026-07-05.md"
    assert path.read_text(encoding="utf-8") == "# hello"


def test_write_digest_writes_json_sibling(tmp_path):
    d = _digest([])
    path = write_digest("# hello", d, tmp_path / "out")
    data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert data == d.model_dump(mode="json")
    assert data["run_date"] == "2026-07-05"
    assert data["papers_scanned"] == 100


def test_write_digest_never_clobbers_same_day(tmp_path):
    d = _digest([])
    first = write_digest("# morning", d, tmp_path / "out")
    second = write_digest("# midday rerun", d, tmp_path / "out")
    third = write_digest("# evening rerun", d, tmp_path / "out")
    assert first.name == "2026-07-05.md"
    assert second.name == "2026-07-05-2.md"
    assert third.name == "2026-07-05-3.md"
    assert first.read_text(encoding="utf-8") == "# morning"
    assert second.read_text(encoding="utf-8") == "# midday rerun"
    assert third.read_text(encoding="utf-8") == "# evening rerun"
    # each markdown file got a json sibling on the SAME stem
    for p in (first, second, third):
        assert p.with_suffix(".json").exists()


def test_write_digest_stem_skips_orphan_json(tmp_path):
    # A leftover .json without its .md still claims the stem: one decision
    # covers both files, so neither is ever half-overwritten.
    out = tmp_path / "out"
    out.mkdir()
    (out / "2026-07-05.json").write_text("{}", encoding="utf-8")
    path = write_digest("# rerun", _digest([]), out)
    assert path.name == "2026-07-05-2.md"
    assert (out / "2026-07-05.json").read_text(encoding="utf-8") == "{}"


def test_deliver_writes_file_without_slack(tmp_path, monkeypatch):
    cfg = Config.model_validate({"delivery": {"output_dir": str(tmp_path / "d")}})
    d = _digest([])
    path = deliver("body", d, cfg)
    assert path.exists()
    assert path.with_suffix(".json").exists()
