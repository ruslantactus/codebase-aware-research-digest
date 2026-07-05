from datetime import datetime, timezone
from types import SimpleNamespace

from research_digest.arxiv_client import fetch_recent_papers, strip_version

ATOM_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2507.00001v1</id>
    <updated>2026-07-04T17:00:00Z</updated>
    <published>2026-07-04T17:00:00Z</published>
    <title>Consistency Policies for Faster
 Action Chunking</title>
    <summary>We replace diffusion sampling with a consistency objective.</summary>
    <author><name>Jane Doe</name></author>
    <author><name>John Roe</name></author>
    <arxiv:comment>Code at https://github.com/x/y</arxiv:comment>
    <link href="http://arxiv.org/abs/2507.00001v1" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2507.00001v1" rel="related" type="application/pdf"/>
    <arxiv:primary_category term="cs.RO" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.RO" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.LG" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2506.09999v2</id>
    <updated>2026-06-01T10:00:00Z</updated>
    <published>2026-06-01T10:00:00Z</published>
    <title>Old Paper</title>
    <summary>Too old to include.</summary>
    <author><name>Someone Else</name></author>
    <link href="http://arxiv.org/abs/2506.09999v2" rel="alternate" type="text/html"/>
    <category term="cs.LG" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
</feed>
"""


class FakeSession:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append((url, params))
        return SimpleNamespace(
            text=self.text, status_code=200, raise_for_status=lambda: None
        )


def test_strip_version():
    assert strip_version("2501.01234v2") == "2501.01234"
    assert strip_version("2501.01234") == "2501.01234"


def test_fetch_parses_entries_and_applies_cutoff():
    session = FakeSession(ATOM_FEED)
    now = datetime(2026, 7, 5, 12, 0, tzinfo=timezone.utc)
    papers = fetch_recent_papers(
        ["cs.RO", "cs.LG"], lookback_days=3, max_results=100,
        now=now, delay=0, session=session,
    )
    assert len(papers) == 1  # old entry filtered by cutoff
    p = papers[0]
    assert p.arxiv_id == "2507.00001"
    assert p.title == "Consistency Policies for Faster Action Chunking"
    assert p.authors == ["Jane Doe", "John Roe"]
    assert p.primary_category == "cs.RO"
    assert set(p.categories) == {"cs.RO", "cs.LG"}
    assert p.comment == "Code at https://github.com/x/y"
    assert p.pdf_url.endswith("2507.00001v1")
    # old entry stops pagination: only one HTTP call made
    assert len(session.calls) == 1
    url, params = session.calls[0]
    assert "cat:cs.RO OR cat:cs.LG" in params["search_query"]


def test_fetch_dedupes_by_versionless_id():
    doubled = ATOM_FEED.replace(
        "<id>http://arxiv.org/abs/2506.09999v2</id>",
        "<id>http://arxiv.org/abs/2507.00001v2</id>",
    ).replace("2026-06-01T10:00:00Z", "2026-07-04T18:00:00Z")
    session = FakeSession(doubled)
    now = datetime(2026, 7, 5, 12, 0, tzinfo=timezone.utc)
    papers = fetch_recent_papers(
        ["cs.RO"], lookback_days=3, max_results=2, now=now, delay=0, session=session
    )
    assert len(papers) == 1
