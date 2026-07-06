"""Stage 1 (secondary) — Hugging Face daily papers (Papers with Code successor).

Unofficial, undocumented JSON API: parse defensively and fail soft — the
pipeline must still run on arXiv alone.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

from .arxiv_client import USER_AGENT, _build_session, strip_version
from .models import Paper

log = logging.getLogger(__name__)

API_URL = "https://huggingface.co/api/daily_papers"
PAGE_LIMIT = 100


def _parse_published(value) -> Optional[datetime]:
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _first_url(*values) -> Optional[str]:
    return next((v for v in values if isinstance(v, str) and v), None)


def _entry_to_paper(entry) -> Optional[Paper]:
    """Map one daily_papers entry to a Paper; None if it can't be salvaged."""
    if not isinstance(entry, dict):
        return None
    info = entry.get("paper")
    if not isinstance(info, dict):
        return None
    raw_id = info.get("id")
    if not isinstance(raw_id, str) or not raw_id:
        return None
    published = _parse_published(info.get("publishedAt"))
    if published is None:
        return None
    arxiv_id = strip_version(raw_id)
    authors = info.get("authors")
    return Paper(
        arxiv_id=arxiv_id,
        title=" ".join(str(info.get("title") or entry.get("title") or "").split()),
        abstract=" ".join(str(info.get("summary") or entry.get("summary") or "").split()),
        authors=[
            a["name"]
            for a in (authors if isinstance(authors, list) else [])
            if isinstance(a, dict) and isinstance(a.get("name"), str)
        ],
        published=published,
        abs_url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
        # githubRepo is genuinely code; projectPage is often a demo/marketing
        # page, so keep it separate instead of passing it off as a code link.
        code_url=_first_url(info.get("githubRepo")),
        project_url=_first_url(info.get("projectPage")),
    )


def fetch_daily_papers(
    *,
    lookback_days: int,
    now: Optional[datetime] = None,
    session: Optional[requests.Session] = None,
    delay: float = 0.5,
) -> list[Paper]:
    """Fetch the curated batches for each UTC date in the lookback window."""
    if session is None:
        session = _build_session()
    end = (now or datetime.now(timezone.utc)).date()

    papers: list[Paper] = []
    seen_ids: set[str] = set()
    for offset in range(lookback_days + 1):
        day = end - timedelta(days=offset)
        if offset and delay:
            time.sleep(delay)  # HF API politeness
        try:
            resp = session.get(
                API_URL,
                params={"date": day.isoformat(), "limit": PAGE_LIMIT},
                timeout=60,
                headers={"User-Agent": USER_AGENT},
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            log.warning("HF daily papers request failed for %s: %s", day, exc)
            break  # degrade gracefully: return what we have
        if not isinstance(data, list):
            log.warning("Unexpected HF daily papers response for %s (not a list)", day)
            break
        for entry in data:
            try:
                paper = _entry_to_paper(entry)
            except Exception:
                paper = None
            if paper is None:
                log.warning("Skipping malformed HF daily papers entry: %.120s", entry)
                continue
            if paper.arxiv_id in seen_ids:
                continue
            seen_ids.add(paper.arxiv_id)
            papers.append(paper)
    log.info("Fetched %d papers from HF daily papers", len(papers))
    return papers
