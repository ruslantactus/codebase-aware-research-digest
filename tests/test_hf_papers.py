from datetime import datetime, timezone
from types import SimpleNamespace

import requests

from research_digest.hf_papers import API_URL, fetch_daily_papers

NOW = datetime(2026, 7, 5, 12, 0, tzinfo=timezone.utc)


def _entry(arxiv_id, title="An HF Paper", **paper_fields):
    paper = {
        "id": arxiv_id,
        "title": title,
        "summary": "We ship code with our\n paper.",
        "authors": [{"name": "Jane Doe"}, {"name": "John Roe"}],
        "publishedAt": "2026-07-04T01:23:45.000Z",
        "upvotes": 12,
    }
    paper.update(paper_fields)
    return {"paper": paper, "publishedAt": "2026-07-05T00:00:00.000Z", "title": title}


class FakeSession:
    """One queued payload per call; the last payload repeats when exhausted.

    An Exception payload raises from get(); a str payload is a non-JSON body.
    """

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append((url, params))
        payload = self.payloads[min(len(self.calls) - 1, len(self.payloads) - 1)]
        if isinstance(payload, Exception):
            raise payload

        def json():
            if isinstance(payload, str):
                raise ValueError("not JSON")
            return payload

        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=json)


def test_happy_path_maps_entries_and_code_urls():
    session = FakeSession(
        [
            [
                _entry(
                    "2607.00001",
                    githubRepo="https://github.com/x/y",
                    projectPage="https://x.github.io/y",
                ),
                _entry("2607.00002", projectPage="https://x.github.io/z"),
                _entry("2607.00003", githubRepo=None),
            ]
        ]
    )
    papers = fetch_daily_papers(lookback_days=0, now=NOW, session=session, delay=0)
    assert [p.arxiv_id for p in papers] == ["2607.00001", "2607.00002", "2607.00003"]
    p = papers[0]
    assert p.title == "An HF Paper"
    assert p.abstract == "We ship code with our paper."
    assert p.authors == ["Jane Doe", "John Roe"]
    assert p.published == datetime(2026, 7, 4, 1, 23, 45, tzinfo=timezone.utc)
    assert p.abs_url == "https://arxiv.org/abs/2607.00001"
    assert p.pdf_url == "https://arxiv.org/pdf/2607.00001"
    # githubRepo is the code link; projectPage is kept separate — a project
    # page (often a demo/marketing site) must never masquerade as code.
    assert p.code_url == "https://github.com/x/y"
    assert p.project_url == "https://x.github.io/y"
    assert papers[1].code_url is None
    assert papers[1].project_url == "https://x.github.io/z"
    assert papers[2].code_url is None
    assert papers[2].project_url is None
    url, params = session.calls[0]
    assert url == API_URL
    assert params == {"date": "2026-07-05", "limit": 100}


def test_requests_one_batch_per_lookback_date():
    session = FakeSession([[]])
    fetch_daily_papers(lookback_days=2, now=NOW, session=session, delay=0)
    assert [params["date"] for _, params in session.calls] == [
        "2026-07-05", "2026-07-04", "2026-07-03",
    ]


def test_malformed_entries_are_skipped_with_warning(caplog):
    session = FakeSession(
        [
            [
                "not-a-dict",
                {"paper": None},
                _entry(None),  # missing paper.id
                _entry("2607.00009", publishedAt=None),  # missing publishedAt
                _entry("2607.00001"),
            ]
        ]
    )
    with caplog.at_level("WARNING"):
        papers = fetch_daily_papers(lookback_days=0, now=NOW, session=session, delay=0)
    assert [p.arxiv_id for p in papers] == ["2607.00001"]
    assert sum("malformed" in r.message for r in caplog.records) == 4


def test_request_failure_warns_and_returns_partial_results(caplog):
    session = FakeSession(
        [[_entry("2607.00001")], requests.ConnectionError("boom")]
    )
    with caplog.at_level("WARNING"):
        papers = fetch_daily_papers(lookback_days=3, now=NOW, session=session, delay=0)
    assert [p.arxiv_id for p in papers] == ["2607.00001"]
    assert len(session.calls) == 2  # gave up after the failure
    assert any("request failed" in r.message for r in caplog.records)


def test_non_json_response_warns_and_returns_partial_results(caplog):
    session = FakeSession([[_entry("2607.00001")], "<html>rate limited</html>"])
    with caplog.at_level("WARNING"):
        papers = fetch_daily_papers(lookback_days=1, now=NOW, session=session, delay=0)
    assert [p.arxiv_id for p in papers] == ["2607.00001"]


def test_non_list_json_warns_and_returns_what_we_have(caplog):
    session = FakeSession([{"error": "unexpected wrapper"}])
    with caplog.at_level("WARNING"):
        papers = fetch_daily_papers(lookback_days=1, now=NOW, session=session, delay=0)
    assert papers == []
    assert any("not a list" in r.message for r in caplog.records)


def test_dedup_across_dates():
    session = FakeSession(
        [
            [_entry("2607.00001"), _entry("2607.00002")],
            [_entry("2607.00001")],  # re-featured the next day
        ]
    )
    papers = fetch_daily_papers(lookback_days=1, now=NOW, session=session, delay=0)
    assert [p.arxiv_id for p in papers] == ["2607.00001", "2607.00002"]
    assert len(session.calls) == 2


def test_strip_version_applied_to_ids():
    session = FakeSession([[_entry("2607.00001v3")]])
    papers = fetch_daily_papers(lookback_days=0, now=NOW, session=session, delay=0)
    assert papers[0].arxiv_id == "2607.00001"
    assert papers[0].abs_url == "https://arxiv.org/abs/2607.00001"
