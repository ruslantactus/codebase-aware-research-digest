"""Stage 1 — Ingest: pull recent submissions from the arXiv API."""
from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import feedparser
import requests

from .models import Paper

log = logging.getLogger(__name__)

API_URL = "https://export.arxiv.org/api/query"
PAGE_SIZE = 100
USER_AGENT = "codebase-aware-research-digest/0.1"


def strip_version(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_id)


def _entry_to_paper(entry) -> Paper:
    raw_id = entry.id.rsplit("/", 1)[-1]
    arxiv_id = strip_version(raw_id)
    categories = [t.get("term", "") for t in entry.get("tags", [])]
    primary = ""
    prim = entry.get("arxiv_primary_category")
    if isinstance(prim, dict):
        primary = prim.get("term", "")
    if not primary and categories:
        primary = categories[0]
    published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
    updated = None
    if entry.get("updated_parsed"):
        updated = datetime(*entry.updated_parsed[:6], tzinfo=timezone.utc)
    pdf_url = next(
        (l.get("href", "") for l in entry.get("links", []) if l.get("title") == "pdf"),
        f"https://arxiv.org/pdf/{arxiv_id}",
    )
    return Paper(
        arxiv_id=arxiv_id,
        title=" ".join(entry.title.split()),
        abstract=" ".join(entry.summary.split()),
        authors=[a.get("name", "") for a in entry.get("authors", [])],
        categories=categories,
        primary_category=primary,
        published=published,
        updated=updated,
        abs_url=entry.get("link", "") or f"https://arxiv.org/abs/{arxiv_id}",
        pdf_url=pdf_url,
        comment=entry.get("arxiv_comment"),
    )


def fetch_recent_papers(
    categories: list[str],
    lookback_days: int = 2,
    max_results: int = 300,
    *,
    now: Optional[datetime] = None,
    delay: float = 3.0,
    session: Optional[requests.Session] = None,
) -> list[Paper]:
    """Fetch papers submitted within the lookback window, newest first."""
    if not categories:
        return []
    if session is None:
        session = requests.Session()
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=lookback_days)
    query = " OR ".join(f"cat:{c}" for c in categories)

    papers: list[Paper] = []
    seen_ids: set[str] = set()
    start = 0
    while len(papers) < max_results:
        params = {
            "search_query": query,
            "start": start,
            "max_results": PAGE_SIZE,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        resp = session.get(
            API_URL, params=params, timeout=60, headers={"User-Agent": USER_AGENT}
        )
        resp.raise_for_status()
        feed = feedparser.parse(resp.text)
        if not feed.entries:
            break
        hit_cutoff = False
        for entry in feed.entries:
            paper = _entry_to_paper(entry)
            if paper.published < cutoff:
                hit_cutoff = True  # results are sorted desc; everything after is older
                break
            if paper.arxiv_id in seen_ids:
                continue
            seen_ids.add(paper.arxiv_id)
            papers.append(paper)
            if len(papers) >= max_results:
                break
        if hit_cutoff or len(papers) >= max_results:
            break
        if len(feed.entries) < PAGE_SIZE:
            break  # short page means we reached the end of the results
        start += PAGE_SIZE
        if delay:
            time.sleep(delay)  # arXiv API politeness
    log.info("Fetched %d papers from arXiv (%s)", len(papers), ", ".join(categories))
    return papers
