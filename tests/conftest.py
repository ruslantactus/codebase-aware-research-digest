from datetime import datetime, timezone

import pytest


class FakeBackend:
    """Stands in for an llm backend; .parse() returns queued outputs in order."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if not self.outputs:
            raise AssertionError("FakeBackend ran out of queued outputs")
        result = self.outputs.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def fake_backend_factory():
    return FakeBackend


@pytest.fixture
def make_paper():
    from research_digest.models import Paper

    def _make(arxiv_id="2507.00001", title="A Paper", **kwargs):
        defaults = dict(
            arxiv_id=arxiv_id,
            title=title,
            abstract="An abstract about action chunking.",
            authors=["Jane Doe"],
            categories=["cs.RO"],
            primary_category="cs.RO",
            published=datetime(2026, 7, 4, 12, 0, tzinfo=timezone.utc),
            abs_url=f"https://arxiv.org/abs/{arxiv_id}",
            pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
        )
        defaults.update(kwargs)
        return Paper(**defaults)

    return _make
