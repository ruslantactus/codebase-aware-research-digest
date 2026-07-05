# Codebase-Aware Research Digest — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the daily research-monitoring system from `codebase-aware-research-digest.md`: ingest new arXiv papers, model the team's repos into a "project state profile", LLM-filter papers by fit to current problems, and deliver an annotated code-aware markdown digest — as an installable Python CLI (`research-digest`) with commands covering build phases 1–4 (scheduled digest, live profile refresh, feedback loop, memory).

**Architecture:** A `src/`-layout Python package `research_digest` with one module per pipeline stage: `arxiv_client` (Stage 1 ingest), `repo_reader` + `profiler` (Stage 2 project-state modeling with cached profile), `triage` + `analyzer` (Stage 3 filter/rank: cheap Haiku pre-rank then deep Opus assessment), `digest` + `deliver` (Stage 4 annotate/deliver), plus `memory` (seen-papers + feedback ratings), `pipeline` (orchestrator), and `cli`. All LLM calls go through `llm.parse_structured()` (Anthropic SDK `messages.parse` + Pydantic structured output), so every LLM-dependent module is tested with a fake client. No live API key needed for tests.

**Tech Stack:** Python 3.12 (venv), `anthropic` (Claude API: `claude-opus-4-8` + adaptive thinking for profile/analysis, `claude-haiku-4-5` for triage pre-rank), `pydantic` v2, `requests`, `feedparser`, `PyYAML`, `pytest`.

**Working directory:** `/Users/ruslanamruddin/Desktop/Codebase-Aware Research Digest` (note the spaces — always quote paths). Venv at `.venv/` (Python 3.12 from `/opt/homebrew/bin/python3.12`). Run tests with `.venv/bin/python -m pytest`.

---

## File structure

```
├── pyproject.toml
├── README.md
├── config.example.yaml
├── .gitignore
├── src/research_digest/
│   ├── __init__.py        # version only
│   ├── models.py          # Paper, RepoSignals, ProjectProfile, TriageResult, PaperAssessment, Digest…
│   ├── config.py          # YAML config loading (pydantic)
│   ├── arxiv_client.py    # Stage 1: arXiv Atom API ingest
│   ├── repo_reader.py     # Stage 2 input: GitHub API / local-path repo signals
│   ├── llm.py             # Anthropic client + parse_structured wrapper
│   ├── profiler.py        # Stage 2: signals -> ProjectProfile (LLM), cache in state dir
│   ├── triage.py          # Stage 3a: cheap batch relevance pre-rank (Haiku)
│   ├── analyzer.py        # Stage 3b/4a: deep per-paper assessment + annotation (Opus)
│   ├── memory.py          # seen-paper store + feedback ratings (phases 3-4)
│   ├── digest.py          # markdown rendering
│   ├── deliver.py         # write file, optional Slack webhook
│   ├── pipeline.py        # orchestrates a full run
│   ├── templates.py       # config.yaml template text
│   └── cli.py             # argparse CLI: init/profile/run/rate/history/schedule
└── tests/
    ├── conftest.py
    ├── test_models.py
    ├── test_config.py
    ├── test_arxiv_client.py
    ├── test_repo_reader.py
    ├── test_llm_profiler.py
    ├── test_triage_analyzer.py
    ├── test_memory_digest_deliver.py
    ├── test_pipeline.py
    └── test_cli.py
```

Module ownership is disjoint per task, so Tasks 3–7 can be implemented in parallel once Tasks 0–2 are committed.

---

## Task 0: Project skeleton

**Files:**
- Create: `.gitignore`, `pyproject.toml`, `src/research_digest/__init__.py`, `tests/conftest.py`

- [ ] **Step 1: git init + venv + skeleton**

```bash
cd "/Users/ruslanamruddin/Desktop/Codebase-Aware Research Digest"
git init
/opt/homebrew/bin/python3.12 -m venv .venv
mkdir -p src/research_digest tests
```

- [ ] **Step 2: Write `.gitignore`**

```gitignore
.venv/
__pycache__/
*.pyc
*.egg-info/
.pytest_cache/
.DS_Store
.digest_state/
digests/
config.yaml
```

- [ ] **Step 3: Write `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "research-digest"
version = "0.1.0"
description = "Codebase-aware daily research digest: reads your repos, filters new arXiv papers by fit to your current problems, and delivers code-aware recommendations."
requires-python = ">=3.10"
dependencies = [
  "anthropic>=0.66",
  "pydantic>=2.5",
  "requests>=2.31",
  "feedparser>=6.0",
  "PyYAML>=6.0",
]

[project.optional-dependencies]
dev = ["pytest>=8"]

[project.scripts]
research-digest = "research_digest.cli:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 4: Write `src/research_digest/__init__.py`**

```python
"""Codebase-aware research digest."""

__version__ = "0.1.0"
```

- [ ] **Step 5: Write `tests/conftest.py`**

```python
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest


class FakeMessages:
    """Stands in for anthropic client.messages; returns queued parsed outputs."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if not self.outputs:
            raise AssertionError("FakeClient ran out of queued outputs")
        result = self.outputs.pop(0)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(parsed_output=result, stop_reason="end_turn")


class FakeClient:
    def __init__(self, outputs):
        self.messages = FakeMessages(outputs)


@pytest.fixture
def fake_client_factory():
    return FakeClient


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
```

- [ ] **Step 6: Install package editable + dev deps**

```bash
.venv/bin/pip install -e ".[dev]"
```
Expected: installs anthropic, pydantic, requests, feedparser, PyYAML, pytest without errors.

- [ ] **Step 7: Commit**

```bash
git add .gitignore pyproject.toml src tests docs codebase-aware-research-digest.md
git commit -m "chore: project skeleton, venv tooling, test fixtures"
```

---

## Task 1: `models.py`

**Files:**
- Create: `src/research_digest/models.py`
- Test: `tests/test_models.py`

- [ ] **Step 1: Write the failing tests** (`tests/test_models.py`)

```python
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
```

- [ ] **Step 2: Run tests, verify failure** — `.venv/bin/python -m pytest tests/test_models.py -q` → import error.

- [ ] **Step 3: Write `src/research_digest/models.py`**

```python
"""Core data models shared across the pipeline."""
from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, Field


class Paper(BaseModel):
    """One arXiv paper (Stage 1 output)."""

    arxiv_id: str  # versionless, e.g. "2501.01234"
    title: str
    abstract: str
    authors: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    primary_category: str = ""
    published: datetime
    updated: Optional[datetime] = None
    abs_url: str = ""
    pdf_url: str = ""
    comment: Optional[str] = None  # often mentions released code


class RepoSignals(BaseModel):
    """Raw signals extracted from one repository (Stage 2 input)."""

    name: str
    source: str  # URL or local path
    description: Optional[str] = None
    readme: str = ""
    languages: list[str] = Field(default_factory=list)
    recent_commits: list[str] = Field(default_factory=list)
    open_issues: list[str] = Field(default_factory=list)
    todos: list[str] = Field(default_factory=list)
    manifests: dict[str, str] = Field(default_factory=dict)
    interesting_files: dict[str, str] = Field(default_factory=dict)
    tree: list[str] = Field(default_factory=list)


class ProfileDraft(BaseModel):
    """The LLM-generated portion of the project profile."""

    summary: str
    current_focus: list[str] = Field(default_factory=list)
    pain_points: list[str] = Field(default_factory=list)
    stack: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    cross_domain_hints: list[str] = Field(default_factory=list)


class ProjectProfile(ProfileDraft):
    """Project state profile (Stage 2 output), cached between runs."""

    generated_at: datetime
    sources: list[str] = Field(default_factory=list)

    def compact(self) -> str:
        """Plain-text form injected into triage/analysis prompts."""
        lines = [f"Summary: {self.summary}", "", "Current focus:"]
        lines += [f"- {f}" for f in self.current_focus]
        lines.append("")
        lines.append("Pain points:")
        lines += [f"- {p}" for p in self.pain_points]
        lines.append("")
        lines.append(f"Stack: {', '.join(self.stack)}")
        lines.append(f"Keywords: {', '.join(self.keywords)}")
        lines.append(
            f"Adjacent research areas worth watching: {', '.join(self.cross_domain_hints)}"
        )
        return "\n".join(lines)


class TriageResult(BaseModel):
    arxiv_id: str
    score: int = Field(ge=0, le=10)
    reason: str = ""


class TriageBatch(BaseModel):
    results: list[TriageResult] = Field(default_factory=list)


class PaperAssessment(BaseModel):
    """Deep per-paper verdict + annotation (Stages 3-4)."""

    include: bool
    relevance: int = Field(ge=0, le=10)
    actionability: int = Field(ge=0, le=10)
    impact_vs_effort: int = Field(ge=0, le=10)
    what_it_is: str = ""
    why_it_matters: str = ""
    how_to_try: str = ""
    evidence: list[str] = Field(default_factory=list)
    code_url: Optional[str] = None

    @property
    def total_score(self) -> int:
        return self.relevance + self.actionability + self.impact_vs_effort


class DigestItem(BaseModel):
    paper: Paper
    assessment: PaperAssessment


class Digest(BaseModel):
    run_date: date
    project_name: str
    profile_summary: str
    categories: list[str] = Field(default_factory=list)
    papers_scanned: int = 0
    papers_triaged: int = 0
    items: list[DigestItem] = Field(default_factory=list)
```

- [ ] **Step 4: Run tests, verify pass** — `.venv/bin/python -m pytest tests/test_models.py -q`

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: core data models"`

---

## Task 2: `config.py`

**Files:**
- Create: `src/research_digest/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing tests** (`tests/test_config.py`)

```python
import pytest

from research_digest.config import Config, load_config


def test_defaults_from_minimal_yaml(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("project:\n  name: robo\n")
    cfg = load_config(p)
    assert cfg.project.name == "robo"
    assert cfg.arxiv.categories == ["cs.LG"]
    assert cfg.models.analysis == "claude-opus-4-8"
    assert cfg.models.triage == "claude-haiku-4-5"
    assert cfg.filter.max_items == 5


def test_full_yaml(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(
        """
project:
  name: robo-arm
  description: ACT imitation learning
repos:
  - https://github.com/x/y
  - /Users/me/code/thing
arxiv:
  categories: [cs.RO, cs.LG]
  lookback_days: 3
  max_results: 200
filter:
  triage_threshold: 7
  min_relevance: 7
  min_actionability: 6
  max_items: 3
delivery:
  output_dir: out
  slack_webhook_env: SLACK_HOOK
state_dir: .state
"""
    )
    cfg = load_config(p)
    assert cfg.repos == ["https://github.com/x/y", "/Users/me/code/thing"]
    assert cfg.arxiv.lookback_days == 3
    assert cfg.filter.triage_threshold == 7
    assert cfg.delivery.slack_webhook_env == "SLACK_HOOK"
    assert cfg.state_dir == ".state"


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_github_token_from_env(monkeypatch):
    cfg = Config()
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert cfg.github_token() is None
    monkeypatch.setenv("GITHUB_TOKEN", "tok123")
    assert cfg.github_token() == "tok123"


def test_slack_webhook_from_env(monkeypatch):
    cfg = Config.model_validate({"delivery": {"slack_webhook_env": "HOOK"}})
    monkeypatch.setenv("HOOK", "https://hooks.slack.com/xyz")
    assert cfg.slack_webhook() == "https://hooks.slack.com/xyz"
    assert Config().slack_webhook() is None
```

- [ ] **Step 2: Run, verify failure.**

- [ ] **Step 3: Write `src/research_digest/config.py`**

```python
"""Configuration loading (config.yaml)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    name: str = "My project"
    description: str = ""


class ArxivConfig(BaseModel):
    categories: list[str] = Field(default_factory=lambda: ["cs.LG"])
    lookback_days: int = 2
    max_results: int = 300


class FilterConfig(BaseModel):
    triage_threshold: int = 6
    min_relevance: int = 6
    min_actionability: int = 5
    max_items: int = 5


class ModelsConfig(BaseModel):
    triage: str = "claude-haiku-4-5"
    analysis: str = "claude-opus-4-8"


class ProfileConfig(BaseModel):
    max_age_hours: int = 24


class DeliveryConfig(BaseModel):
    output_dir: str = "digests"
    slack_webhook_env: Optional[str] = None


class Config(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    repos: list[str] = Field(default_factory=list)
    github_token_env: str = "GITHUB_TOKEN"
    arxiv: ArxivConfig = Field(default_factory=ArxivConfig)
    filter: FilterConfig = Field(default_factory=FilterConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    profile: ProfileConfig = Field(default_factory=ProfileConfig)
    delivery: DeliveryConfig = Field(default_factory=DeliveryConfig)
    state_dir: str = ".digest_state"

    def github_token(self) -> Optional[str]:
        return os.environ.get(self.github_token_env) or None

    def slack_webhook(self) -> Optional[str]:
        if self.delivery.slack_webhook_env:
            return os.environ.get(self.delivery.slack_webhook_env) or None
        return None


def load_config(path: Union[str, Path] = "config.yaml") -> Config:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Config file not found: {p}. Run `research-digest init` to create one."
        )
    data = yaml.safe_load(p.read_text()) or {}
    return Config.model_validate(data)
```

- [ ] **Step 4: Run tests, verify pass.**
- [ ] **Step 5: Commit** — `git commit -am "feat: config loading"`

---

## Task 3: `arxiv_client.py` (Stage 1 — Ingest)

**Files:**
- Create: `src/research_digest/arxiv_client.py`
- Test: `tests/test_arxiv_client.py`

- [ ] **Step 1: Write the failing tests** (`tests/test_arxiv_client.py`)

```python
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
```

- [ ] **Step 2: Run, verify failure.**

- [ ] **Step 3: Write `src/research_digest/arxiv_client.py`**

```python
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
        start += PAGE_SIZE
        if delay:
            time.sleep(delay)  # arXiv API politeness
    log.info("Fetched %d papers from arXiv (%s)", len(papers), ", ".join(categories))
    return papers
```

- [ ] **Step 4: Run tests, verify pass.**
- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: arXiv ingest client"`

---

## Task 4: `repo_reader.py` (Stage 2 input)

**Files:**
- Create: `src/research_digest/repo_reader.py`
- Test: `tests/test_repo_reader.py`

- [ ] **Step 1: Write the failing tests** (`tests/test_repo_reader.py`)

```python
import base64
import subprocess
from types import SimpleNamespace

from research_digest.repo_reader import parse_github_url, read_repo, read_repos


def _b64(text):
    return base64.b64encode(text.encode()).decode()


def test_parse_github_url():
    assert parse_github_url("https://github.com/owner/repo") == ("owner", "repo")
    assert parse_github_url("https://github.com/owner/repo.git") == ("owner", "repo")
    assert parse_github_url("https://github.com/owner/repo/") == ("owner", "repo")


class FakeGithubSession:
    """Routes GitHub REST URLs to canned JSON payloads."""

    def __init__(self):
        self.routes = {
            "/repos/o/r/readme": {"content": _b64("# Robo\nACT policy for a 6-DoF arm"), "encoding": "base64"},
            "/repos/o/r/languages": {"Python": 12345, "Shell": 10},
            "/repos/o/r/commits": [
                {"sha": "abcdef1234567", "commit": {"message": "fix sampler\n\nmore detail", "author": {"date": "2026-07-01T00:00:00Z"}}},
            ],
            "/repos/o/r/issues": [
                {"number": 42, "title": "Slow inference", "body": "sampling loop in act_head.py is slow"},
                {"number": 43, "title": "A PR", "body": "", "pull_request": {"url": "x"}},
            ],
            "/repos/o/r/git/trees/main": {"tree": [
                {"path": "train.py", "type": "blob", "size": 100},
                {"path": "requirements.txt", "type": "blob", "size": 50},
                {"path": "node_modules/junk.js", "type": "blob", "size": 10},
                {"path": "src", "type": "tree"},
            ]},
            "/repos/o/r/contents/train.py": {"content": _b64("# TODO: speed up sampling\nimport torch\n"), "encoding": "base64"},
            "/repos/o/r/contents/requirements.txt": {"content": _b64("torch==2.1\n"), "encoding": "base64"},
            "/repos/o/r": {"description": "robot arm policies", "default_branch": "main"},
        }
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        for suffix, payload in self.routes.items():
            if url.endswith(suffix) or (suffix in url and "git/trees" in suffix):
                return SimpleNamespace(status_code=200, json=lambda p=payload: p)
        return SimpleNamespace(status_code=404, json=lambda: {})


def test_read_github_repo():
    signals = read_repo("https://github.com/o/r", session=FakeGithubSession())
    assert signals.name == "o/r"
    assert signals.description == "robot arm policies"
    assert "ACT policy" in signals.readme
    assert signals.languages[0] == "Python"
    assert any("fix sampler" in c for c in signals.recent_commits)
    assert any("#42" in i and "Slow inference" in i for i in signals.open_issues)
    assert all("#43" not in i for i in signals.open_issues)  # PRs excluded
    assert "requirements.txt" in signals.manifests
    assert "train.py" in signals.interesting_files
    assert any("TODO: speed up sampling" in t for t in signals.todos)
    assert "node_modules/junk.js" not in signals.tree


def test_read_local_repo(tmp_path, monkeypatch):
    (tmp_path / "README.md").write_text("# Local project\nimitation learning")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\ndependencies=['torch']")
    src = tmp_path / "src"
    src.mkdir()
    (src / "train.py").write_text("# FIXME: unstable chunks\nprint('hi')\n")
    (tmp_path / ".git").mkdir()

    def fake_run(cmd, **kwargs):
        return SimpleNamespace(returncode=0, stdout="abc1234 2026-07-01 fix sampler\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    signals = read_repo(str(tmp_path))
    assert signals.name == tmp_path.name
    assert "imitation learning" in signals.readme
    assert "pyproject.toml" in signals.manifests
    assert any("FIXME: unstable chunks" in t for t in signals.todos)
    assert any("fix sampler" in c for c in signals.recent_commits)
    assert "Python" in signals.languages


def test_read_repos_continues_on_error(tmp_path):
    (tmp_path / "README.md").write_text("ok")
    result = read_repos(["/nonexistent/path/xyz", str(tmp_path)])
    assert len(result) == 1
    assert result[0].name == tmp_path.name
```

- [ ] **Step 2: Run, verify failure.**

- [ ] **Step 3: Write `src/research_digest/repo_reader.py`**

```python
"""Stage 2 input — extract signals from GitHub repos or local paths."""
from __future__ import annotations

import base64
import logging
import re
import subprocess
from pathlib import Path
from typing import Optional

import requests

from .models import RepoSignals

log = logging.getLogger(__name__)

GITHUB_API = "https://api.github.com"

EXCLUDE_DIRS = {
    ".git", "node_modules", ".venv", "venv", "env", "__pycache__", "dist",
    "build", ".mypy_cache", ".pytest_cache", ".idea", ".vscode", "assets",
    "checkpoints", "wandb", "outputs", "logs", ".eggs",
}
MANIFEST_NAMES = {
    "requirements.txt", "pyproject.toml", "setup.py", "environment.yml",
    "package.json", "Cargo.toml", "go.mod", "Pipfile", "conda.yaml",
    "setup.cfg", "poetry.lock",
}
INTERESTING_NAME = re.compile(
    r"(train|config|model|policy|pipeline|agent|eval|infer|main)", re.IGNORECASE
)
SOURCE_EXTS = {".py", ".yaml", ".yml", ".toml", ".json", ".rs", ".go", ".ts", ".js", ".cpp", ".c"}
TODO_RE = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b[:\s]")
EXT_LANGUAGE = {
    ".py": "Python", ".ts": "TypeScript", ".tsx": "TypeScript", ".js": "JavaScript",
    ".rs": "Rust", ".go": "Go", ".cpp": "C++", ".cc": "C++", ".c": "C",
    ".java": "Java", ".rb": "Ruby", ".jl": "Julia", ".sh": "Shell", ".swift": "Swift",
}

MAX_TREE = 400
MAX_INTERESTING = 10
MAX_FILE_BYTES = 40_000
MAX_README = 20_000
MAX_TODOS = 40
MAX_COMMITS = 30
MAX_ISSUES = 30


def parse_github_url(url: str) -> tuple[str, str]:
    m = re.search(r"github\.com[/:]([^/]+)/([^/#?]+)", url)
    if not m:
        raise ValueError(f"Not a GitHub repo URL: {url}")
    owner, repo = m.group(1), m.group(2)
    repo = re.sub(r"\.git$", "", repo).rstrip("/")
    return owner, repo


def _excluded(path: str) -> bool:
    return any(part in EXCLUDE_DIRS for part in Path(path).parts)


def _scan_todos(contents: dict[str, str]) -> list[str]:
    todos: list[str] = []
    for fname, text in contents.items():
        for lineno, line in enumerate(text.splitlines(), 1):
            if TODO_RE.search(line):
                todos.append(f"{fname}:{lineno}: {line.strip()[:160]}")
                if len(todos) >= MAX_TODOS:
                    return todos
    return todos


# ---------------------------------------------------------------- GitHub ----

def _gh_get(session, url: str, params: Optional[dict] = None):
    try:
        resp = session.get(url, params=params, timeout=30)
    except requests.RequestException as exc:
        log.warning("GitHub request failed (%s): %s", url, exc)
        return None
    if resp.status_code != 200:
        log.warning("GitHub API %s returned %s", url, resp.status_code)
        return None
    return resp.json()


def _gh_file(session, owner: str, repo: str, path: str) -> Optional[str]:
    data = _gh_get(session, f"{GITHUB_API}/repos/{owner}/{repo}/contents/{path}")
    if not data or data.get("encoding") != "base64":
        return None
    try:
        return base64.b64decode(data.get("content", "")).decode("utf-8", errors="replace")
    except Exception:
        return None


def _read_github(url: str, token: Optional[str], session=None) -> RepoSignals:
    owner, repo = parse_github_url(url)
    if session is None:
        session = requests.Session()
        session.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "codebase-aware-research-digest/0.1",
        })
        if token:
            session.headers["Authorization"] = f"Bearer {token}"

    base = f"{GITHUB_API}/repos/{owner}/{repo}"
    meta = _gh_get(session, base) or {}
    default_branch = meta.get("default_branch", "main")

    readme = ""
    readme_data = _gh_get(session, f"{base}/readme")
    if readme_data and readme_data.get("encoding") == "base64":
        readme = base64.b64decode(readme_data.get("content", "")).decode(
            "utf-8", errors="replace"
        )[:MAX_README]

    languages = list((_gh_get(session, f"{base}/languages") or {}).keys())

    commits = []
    for c in (_gh_get(session, f"{base}/commits", {"per_page": MAX_COMMITS}) or []):
        msg = (c.get("commit", {}).get("message") or "").splitlines()[0]
        date = (c.get("commit", {}).get("author") or {}).get("date", "")[:10]
        commits.append(f"{c.get('sha', '')[:7]} {date} {msg}")

    issues = []
    for i in (_gh_get(session, f"{base}/issues", {"state": "open", "per_page": MAX_ISSUES}) or []):
        if "pull_request" in i:
            continue
        body = " ".join((i.get("body") or "").split())[:200]
        issues.append(f"#{i.get('number')} {i.get('title', '')} — {body}")

    tree_data = _gh_get(session, f"{base}/git/trees/{default_branch}", {"recursive": "1"}) or {}
    blobs = [
        t for t in tree_data.get("tree", [])
        if t.get("type") == "blob" and not _excluded(t.get("path", ""))
    ]
    tree = [b["path"] for b in blobs][:MAX_TREE]

    manifests: dict[str, str] = {}
    for b in blobs:
        p = Path(b["path"])
        if p.name in MANIFEST_NAMES and len(p.parts) <= 2:
            content = _gh_file(session, owner, repo, b["path"])
            if content:
                manifests[b["path"]] = content[:MAX_FILE_BYTES]

    interesting: dict[str, str] = {}
    for b in blobs:
        if len(interesting) >= MAX_INTERESTING:
            break
        p = Path(b["path"])
        if p.name in MANIFEST_NAMES or b["path"] in manifests:
            continue
        if p.suffix in SOURCE_EXTS and INTERESTING_NAME.search(p.stem) and (
            b.get("size") or 0
        ) <= MAX_FILE_BYTES:
            content = _gh_file(session, owner, repo, b["path"])
            if content:
                interesting[b["path"]] = content[:MAX_FILE_BYTES]

    todos = _scan_todos({**{"README": readme}, **manifests, **interesting})

    return RepoSignals(
        name=f"{owner}/{repo}",
        source=url,
        description=meta.get("description"),
        readme=readme,
        languages=languages,
        recent_commits=commits,
        open_issues=issues,
        todos=todos,
        manifests=manifests,
        interesting_files=interesting,
        tree=tree,
    )


# ----------------------------------------------------------------- Local ----

def _git_log(path: Path) -> list[str]:
    try:
        res = subprocess.run(
            ["git", "-C", str(path), "log", "-n", str(MAX_COMMITS),
             "--date=short", "--pretty=format:%h %ad %s"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if res.returncode != 0:
        return []
    return res.stdout.splitlines()


def _read_local(source: str) -> RepoSignals:
    root = Path(source).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Local repo path not found: {source}")

    rel_paths: list[str] = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root)
            if not _excluded(str(rel)):
                rel_paths.append(str(rel))
        if len(rel_paths) >= MAX_TREE * 3:
            break

    readme = ""
    for candidate in ("README.md", "README.rst", "README.txt", "README"):
        f = root / candidate
        if f.is_file():
            readme = f.read_text(errors="replace")[:MAX_README]
            break

    ext_counts: dict[str, int] = {}
    for rel in rel_paths:
        lang = EXT_LANGUAGE.get(Path(rel).suffix)
        if lang:
            ext_counts[lang] = ext_counts.get(lang, 0) + 1
    languages = [l for l, _ in sorted(ext_counts.items(), key=lambda kv: -kv[1])[:5]]

    manifests: dict[str, str] = {}
    for rel in rel_paths:
        p = Path(rel)
        if p.name in MANIFEST_NAMES and len(p.parts) <= 2:
            try:
                manifests[rel] = (root / rel).read_text(errors="replace")[:MAX_FILE_BYTES]
            except OSError:
                pass

    interesting: dict[str, str] = {}
    for rel in rel_paths:
        if len(interesting) >= MAX_INTERESTING:
            break
        p = Path(rel)
        if rel in manifests or p.name in MANIFEST_NAMES:
            continue
        if p.suffix in SOURCE_EXTS and INTERESTING_NAME.search(p.stem):
            full = root / rel
            try:
                if full.stat().st_size <= MAX_FILE_BYTES:
                    interesting[rel] = full.read_text(errors="replace")
            except OSError:
                pass

    todos = _scan_todos({**{"README": readme}, **manifests, **interesting})

    return RepoSignals(
        name=root.name,
        source=str(root),
        description=None,
        readme=readme,
        languages=languages,
        recent_commits=_git_log(root),
        open_issues=[],
        todos=todos,
        manifests=manifests,
        interesting_files=interesting,
        tree=rel_paths[:MAX_TREE],
    )


# ------------------------------------------------------------------ API -----

def read_repo(source: str, github_token: Optional[str] = None, session=None) -> RepoSignals:
    if source.startswith(("http://", "https://", "git@")):
        return _read_github(source, github_token, session=session)
    return _read_local(source)


def read_repos(sources: list[str], github_token: Optional[str] = None) -> list[RepoSignals]:
    out: list[RepoSignals] = []
    for source in sources:
        try:
            out.append(read_repo(source, github_token))
        except Exception as exc:
            log.warning("Skipping repo %s: %s", source, exc)
    return out
```

- [ ] **Step 4: Run tests, verify pass.**
- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: repo signal reader (GitHub API + local paths)"`

---

## Task 5: `llm.py` + `profiler.py` (Stage 2 — Model our state)

**Files:**
- Create: `src/research_digest/llm.py`, `src/research_digest/profiler.py`
- Test: `tests/test_llm_profiler.py`

- [ ] **Step 1: Write the failing tests** (`tests/test_llm_profiler.py`)

```python
from datetime import datetime, timedelta, timezone

import pytest

from research_digest.config import Config
from research_digest.llm import ADAPTIVE_THINKING, parse_structured
from research_digest.models import ProfileDraft, ProjectProfile, RepoSignals
from research_digest.profiler import (
    build_profile,
    get_profile,
    load_cached_profile,
    save_profile,
)

DRAFT = ProfileDraft(
    summary="ACT imitation learning on a 6-DoF arm.",
    current_focus=["chunk stability"],
    pain_points=["slow sampling in act_head.py"],
    stack=["PyTorch"],
    keywords=["action chunking"],
    cross_domain_hints=["consistency models"],
)

SIGNALS = [RepoSignals(name="o/r", source="https://github.com/o/r", readme="# Robo")]


def test_parse_structured_passes_args_and_returns_output(fake_client_factory):
    client = fake_client_factory([DRAFT])
    out = parse_structured(
        client, model="claude-opus-4-8", system="sys", user="hello",
        output_type=ProfileDraft, thinking=ADAPTIVE_THINKING,
    )
    assert out is DRAFT
    call = client.messages.calls[0]
    assert call["model"] == "claude-opus-4-8"
    assert call["system"] == "sys"
    assert call["thinking"] == {"type": "adaptive"}
    assert call["output_format"] is ProfileDraft
    assert call["messages"] == [{"role": "user", "content": "hello"}]


def test_parse_structured_raises_on_none(fake_client_factory):
    client = fake_client_factory([None])
    with pytest.raises(RuntimeError):
        parse_structured(
            client, model="m", system="s", user="u", output_type=ProfileDraft
        )


def test_build_profile(fake_client_factory):
    client = fake_client_factory([DRAFT])
    cfg = Config.model_validate({"project": {"name": "robo", "description": "arm"}})
    profile = build_profile(client, cfg, SIGNALS)
    assert isinstance(profile, ProjectProfile)
    assert profile.summary == DRAFT.summary
    assert profile.sources == ["https://github.com/o/r"]
    assert profile.generated_at.tzinfo is not None
    user_msg = client.messages.calls[0]["messages"][0]["content"]
    assert "# Robo" in user_msg
    assert "arm" in user_msg


def test_profile_cache_roundtrip(tmp_path):
    profile = ProjectProfile(
        **DRAFT.model_dump(),
        generated_at=datetime.now(timezone.utc),
        sources=["x"],
    )
    save_profile(profile, tmp_path)
    loaded = load_cached_profile(tmp_path)
    assert loaded == profile
    assert load_cached_profile(tmp_path / "missing") is None


def test_get_profile_uses_fresh_cache(tmp_path, fake_client_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path)})
    profile = ProjectProfile(
        **DRAFT.model_dump(), generated_at=datetime.now(timezone.utc), sources=["x"]
    )
    save_profile(profile, tmp_path)
    client = fake_client_factory([])  # any LLM call would fail

    def loader():
        raise AssertionError("loader should not be called for fresh cache")

    got = get_profile(client, cfg, loader)
    assert got == profile


def test_get_profile_rebuilds_stale_cache(tmp_path, fake_client_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path)})
    old = ProjectProfile(
        **DRAFT.model_dump(),
        generated_at=datetime.now(timezone.utc) - timedelta(hours=48),
        sources=["x"],
    )
    save_profile(old, tmp_path)
    client = fake_client_factory([DRAFT])
    calls = []

    def loader():
        calls.append(1)
        return SIGNALS

    got = get_profile(client, cfg, loader)
    assert calls == [1]
    assert got.generated_at > old.generated_at
    # rebuilt profile is persisted
    assert load_cached_profile(tmp_path).generated_at == got.generated_at
```

- [ ] **Step 2: Run, verify failure.**

- [ ] **Step 3: Write `src/research_digest/llm.py`**

```python
"""Thin wrapper around the Anthropic SDK for structured LLM calls."""
from __future__ import annotations

from typing import Optional, Type, TypeVar

import anthropic
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

ADAPTIVE_THINKING = {"type": "adaptive"}


def get_client() -> anthropic.Anthropic:
    # Resolves credentials from ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN,
    # or an `ant auth login` profile.
    return anthropic.Anthropic()


def parse_structured(
    client,
    *,
    model: str,
    system: str,
    user: str,
    output_type: Type[T],
    thinking: Optional[dict] = None,
    max_tokens: int = 8000,
) -> T:
    """One structured call: returns a validated instance of output_type."""
    kwargs = {}
    if thinking is not None:
        kwargs["thinking"] = thinking
    response = client.messages.parse(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_format=output_type,
        **kwargs,
    )
    parsed = getattr(response, "parsed_output", None)
    if parsed is None:
        raise RuntimeError(
            f"Model returned no parseable output (stop_reason="
            f"{getattr(response, 'stop_reason', 'unknown')})"
        )
    return parsed
```

- [ ] **Step 4: Write `src/research_digest/profiler.py`**

```python
"""Stage 2 — distill repo signals into a cached project state profile."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Union

from .config import Config
from .llm import ADAPTIVE_THINKING, parse_structured
from .models import ProfileDraft, ProjectProfile, RepoSignals

log = logging.getLogger(__name__)

PROFILE_FILENAME = "profile.json"

PROFILE_SYSTEM = """You are a senior engineer producing a "project state profile": a compact, \
current picture of what a team is building RIGHT NOW, distilled from their repositories.

Read the signals for what they are:
- README/docs = intent (what the project is trying to do)
- recent commits = motion (what is actively changing — weight this over the README when they disagree)
- open issues and TODO/FIXME comments = pain (the specific problems they are stuck on)
- code, configs, and file tree = approach (architectures, algorithms, hyperparameters in use)
- dependency manifests = stack

Produce:
- summary: 3-5 sentences on what the project is and where the work stands today.
- current_focus: 3-7 short phrases describing what is actively being worked on this week/sprint.
- pain_points: 3-10 concrete problems or bottlenecks. Be specific; cite file paths or issue numbers when visible.
- stack: frameworks, libraries and tools actually in use (with versions when visible).
- keywords: 10-20 search terms useful for finding relevant research papers.
- cross_domain_hints: 3-8 research areas OUTSIDE the project's obvious field whose techniques could \
address the pain points (e.g. an inference-latency problem suggests distillation or consistency-model \
literature even for a robotics project)."""


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "\n…[truncated]"


def signals_block(signals: list[RepoSignals]) -> str:
    parts: list[str] = []
    for s in signals:
        sec = [f"=== Repository: {s.name} ({s.source}) ==="]
        if s.description:
            sec.append(f"Description: {s.description}")
        if s.languages:
            sec.append(f"Languages: {', '.join(s.languages)}")
        if s.readme:
            sec.append("--- README ---\n" + _clip(s.readme, 8000))
        if s.recent_commits:
            sec.append("--- Recent commits ---\n" + "\n".join(s.recent_commits))
        if s.open_issues:
            sec.append("--- Open issues ---\n" + "\n".join(s.open_issues))
        if s.todos:
            sec.append("--- TODO/FIXME markers ---\n" + "\n".join(s.todos))
        for name, content in s.manifests.items():
            sec.append(f"--- Manifest: {name} ---\n" + _clip(content, 3000))
        for name, content in s.interesting_files.items():
            sec.append(f"--- File: {name} ---\n" + _clip(content, 4000))
        if s.tree:
            sec.append("--- File tree (sample) ---\n" + "\n".join(s.tree[:150]))
        parts.append("\n\n".join(sec))
    return "\n\n\n".join(parts)


def build_profile(client, config: Config, signals: list[RepoSignals]) -> ProjectProfile:
    user = (
        f"Project name: {config.project.name}\n"
        f"Team's own description (seed): {config.project.description or '(none provided)'}\n\n"
        f"Repository signals:\n\n{signals_block(signals) or '(no repositories configured)'}"
    )
    draft = parse_structured(
        client,
        model=config.models.analysis,
        system=PROFILE_SYSTEM,
        user=user,
        output_type=ProfileDraft,
        thinking=ADAPTIVE_THINKING,
        max_tokens=8000,
    )
    return ProjectProfile(
        **draft.model_dump(),
        generated_at=datetime.now(timezone.utc),
        sources=[s.source for s in signals],
    )


def profile_path(state_dir: Union[str, Path]) -> Path:
    return Path(state_dir) / PROFILE_FILENAME


def save_profile(profile: ProjectProfile, state_dir: Union[str, Path]) -> None:
    path = profile_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(profile.model_dump_json(indent=2))


def load_cached_profile(state_dir: Union[str, Path]) -> Optional[ProjectProfile]:
    path = profile_path(state_dir)
    if not path.exists():
        return None
    try:
        return ProjectProfile.model_validate_json(path.read_text())
    except Exception as exc:
        log.warning("Ignoring corrupt profile cache at %s: %s", path, exc)
        return None


def get_profile(
    client,
    config: Config,
    signals_loader: Callable[[], list[RepoSignals]],
    *,
    force_refresh: bool = False,
) -> ProjectProfile:
    """Return a fresh-enough profile, rebuilding from repo signals when stale."""
    cached = load_cached_profile(config.state_dir)
    if cached and not force_refresh:
        age_hours = (
            datetime.now(timezone.utc) - cached.generated_at
        ).total_seconds() / 3600
        if age_hours < config.profile.max_age_hours:
            log.info("Using cached profile (%.1f h old)", age_hours)
            return cached
    signals = signals_loader()
    if not signals and cached:
        log.warning("No repo signals available; keeping stale cached profile")
        return cached
    profile = build_profile(client, config, signals)
    save_profile(profile, config.state_dir)
    log.info("Rebuilt project profile from %d repo(s)", len(signals))
    return profile
```

- [ ] **Step 5: Run tests, verify pass.**
- [ ] **Step 6: Commit** — `git add -A && git commit -m "feat: LLM wrapper and project-state profiler with cache"`

---

## Task 6: `triage.py` + `analyzer.py` (Stage 3 — Filter & rank; Stage 4 — Annotate)

**Files:**
- Create: `src/research_digest/triage.py`, `src/research_digest/analyzer.py`
- Test: `tests/test_triage_analyzer.py`

- [ ] **Step 1: Write the failing tests** (`tests/test_triage_analyzer.py`)

```python
from datetime import datetime, timezone

from research_digest.analyzer import analyze_papers
from research_digest.config import FilterConfig
from research_digest.models import (
    PaperAssessment,
    ProjectProfile,
    TriageBatch,
    TriageResult,
)
from research_digest.triage import CHUNK_SIZE, triage_papers

PROFILE = ProjectProfile(
    summary="ACT imitation learning.",
    current_focus=["chunk stability"],
    pain_points=["slow sampling"],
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


def test_triage_keeps_only_above_threshold(fake_client_factory, make_paper):
    papers = [make_paper("2507.00001"), make_paper("2507.00002"), make_paper("2507.00003")]
    batch = TriageBatch(results=[
        TriageResult(arxiv_id="2507.00001", score=9, reason="direct hit"),
        TriageResult(arxiv_id="2507.00002", score=3, reason="unrelated"),
        TriageResult(arxiv_id="2507.00003", score=6, reason="borderline"),
        TriageResult(arxiv_id="9999.99999", score=10, reason="hallucinated id"),
    ])
    client = fake_client_factory([batch])
    kept = triage_papers(
        client, model="claude-haiku-4-5", profile=PROFILE, papers=papers, threshold=6
    )
    assert [p.arxiv_id for p, _ in kept] == ["2507.00001", "2507.00003"]
    assert kept[0][1].score == 9
    # prompt contains profile and paper ids
    user = client.messages.calls[0]["messages"][0]["content"]
    assert "chunk stability" in user
    assert "2507.00002" in user


def test_triage_chunks_large_batches(fake_client_factory, make_paper):
    papers = [make_paper(f"2507.{i:05d}") for i in range(CHUNK_SIZE + 5)]
    batches = [TriageBatch(results=[]), TriageBatch(results=[])]
    client = fake_client_factory(batches)
    triage_papers(client, model="m", profile=PROFILE, papers=papers, threshold=6)
    assert len(client.messages.calls) == 2


def test_analyze_filters_sorts_and_caps(fake_client_factory, make_paper):
    papers = [make_paper(f"2507.0000{i}", title=f"P{i}") for i in range(1, 5)]
    outputs = [
        _assessment(relevance=7, actionability=6, impact_vs_effort=5),   # keep (18)
        _assessment(include=False),                                       # excluded by model
        _assessment(relevance=9, actionability=9, impact_vs_effort=8),   # keep (26)
        _assessment(relevance=8, actionability=3),                        # below min_actionability
    ]
    client = fake_client_factory(outputs)
    cfg = FilterConfig(min_relevance=6, min_actionability=5, max_items=5)
    items = analyze_papers(
        client, model="claude-opus-4-8", profile=PROFILE, papers=papers, filter_cfg=cfg
    )
    assert [i.paper.title for i in items] == ["P3", "P1"]  # sorted by total score


def test_analyze_caps_max_items(fake_client_factory, make_paper):
    papers = [make_paper(f"2507.0000{i}") for i in range(1, 4)]
    client = fake_client_factory([_assessment(), _assessment(), _assessment()])
    cfg = FilterConfig(max_items=2)
    items = analyze_papers(client, model="m", profile=PROFILE, papers=papers, filter_cfg=cfg)
    assert len(items) == 2


def test_analyze_skips_failed_calls(fake_client_factory, make_paper):
    papers = [make_paper("2507.00001"), make_paper("2507.00002")]
    client = fake_client_factory([RuntimeError("api down"), _assessment()])
    cfg = FilterConfig()
    items = analyze_papers(client, model="m", profile=PROFILE, papers=papers, filter_cfg=cfg)
    assert len(items) == 1
    assert items[0].paper.arxiv_id == "2507.00002"
```

- [ ] **Step 2: Run, verify failure.**

- [ ] **Step 3: Write `src/research_digest/triage.py`**

```python
"""Stage 3a — cheap batch pre-rank of papers against the project profile."""
from __future__ import annotations

import logging

from .models import Paper, ProjectProfile, TriageBatch, TriageResult
from .llm import parse_structured

log = logging.getLogger(__name__)

CHUNK_SIZE = 20

TRIAGE_SYSTEM = """You triage new arXiv papers for ONE engineering team. Score each paper 0-10 \
for fit to the team's CURRENT problems — not for general topical similarity.

Scoring guide:
- 9-10: directly addresses a named pain point or current-focus item with an adoptable technique.
- 7-8: strong fit — clearly useful for the current focus, or a cross-domain technique that plausibly \
solves a stated pain point.
- 4-6: same broad area, but no concrete connection to what the team is doing right now.
- 0-3: unrelated, purely theoretical for this team, or generic surveys/benchmarks.

Cross-domain papers that plausibly solve a stated pain point deserve HIGH scores even when they come \
from a different field than the team's. Return a result for every paper, using its exact arxiv_id."""


def _papers_block(papers: list[Paper]) -> str:
    blocks = []
    for i, p in enumerate(papers, 1):
        blocks.append(
            f"{i}. arxiv_id: {p.arxiv_id}\n"
            f"   Title: {p.title}\n"
            f"   Categories: {', '.join(p.categories)}\n"
            f"   Abstract: {p.abstract[:1200]}"
        )
    return "\n\n".join(blocks)


def triage_papers(
    client,
    *,
    model: str,
    profile: ProjectProfile,
    papers: list[Paper],
    threshold: int,
    feedback: str = "",
) -> list[tuple[Paper, TriageResult]]:
    by_id = {p.arxiv_id: p for p in papers}
    kept: list[tuple[Paper, TriageResult]] = []
    matched: set[str] = set()
    for start in range(0, len(papers), CHUNK_SIZE):
        chunk = papers[start : start + CHUNK_SIZE]
        user = "The team's project state profile:\n\n" + profile.compact()
        if feedback:
            user += "\n\nTeam feedback on past recommendations:\n" + feedback
        user += "\n\nNew papers to triage:\n\n" + _papers_block(chunk)
        batch = parse_structured(
            client,
            model=model,
            system=TRIAGE_SYSTEM,
            user=user,
            output_type=TriageBatch,
            max_tokens=4000,
        )
        for result in batch.results:
            paper = by_id.get(result.arxiv_id)
            if paper is None or result.arxiv_id in matched:
                continue
            matched.add(result.arxiv_id)
            if result.score >= threshold:
                kept.append((paper, result))
    log.info("Triage kept %d of %d papers (threshold %d)", len(kept), len(papers), threshold)
    return kept
```

- [ ] **Step 4: Write `src/research_digest/analyzer.py`**

```python
"""Stage 3b/4 — deep per-paper assessment and code-aware annotation."""
from __future__ import annotations

import logging

from .config import FilterConfig
from .llm import ADAPTIVE_THINKING, parse_structured
from .models import DigestItem, Paper, PaperAssessment, ProjectProfile

log = logging.getLogger(__name__)

ANALYSIS_SYSTEM = """You are a senior engineer who knows this team's codebase intimately (via the \
project state profile) and reads research papers, deciding whether a paper is worth the team's \
time TODAY — and if so, exactly how to use it.

Be strict about inclusion: include a paper only when there is a concrete, near-term application to \
the team's current focus or a named pain point. If in doubt, exclude — a digest with zero items is \
a good outcome when nothing clears the bar. Generic relevance to the field is NOT enough.

When including a paper, write for an engineer on this team:
- what_it_is: 2-3 plain-language sentences on the paper's core idea and result.
- why_it_matters: tie it to specific parts of THIS system — name the pain point, issue, or focus \
area it addresses. No generic claims.
- how_to_try: the minimal concrete experiment — which file/module to touch (use real paths from the \
profile when they fit), the steps, the expected effect, and a rough effort estimate.
- evidence: list the profile items (pain points, issues, file paths, focus areas) that drove this \
recommendation, so the team can see why it was suggested.
- code_url: if the abstract or comment mentions released code, put the URL here; otherwise null.

Score honestly, 0-10 each: relevance (fit to current focus), actionability (is there a concrete \
technique/code to adopt), impact_vs_effort (expected metric movement relative to integration cost).
When excluding, set include=false, score honestly, and leave the text fields empty."""


def _paper_block(paper: Paper) -> str:
    lines = [
        f"arxiv_id: {paper.arxiv_id}",
        f"Title: {paper.title}",
        f"Authors: {', '.join(paper.authors[:8])}",
        f"Categories: {', '.join(paper.categories)}",
    ]
    if paper.comment:
        lines.append(f"Comment: {paper.comment}")
    lines.append(f"Abstract: {paper.abstract}")
    return "\n".join(lines)


def assess_paper(
    client,
    *,
    model: str,
    profile: ProjectProfile,
    paper: Paper,
    feedback: str = "",
) -> PaperAssessment:
    user = "The team's project state profile:\n\n" + profile.compact()
    if feedback:
        user += "\n\nTeam feedback on past recommendations:\n" + feedback
    user += "\n\nPaper under review:\n\n" + _paper_block(paper)
    return parse_structured(
        client,
        model=model,
        system=ANALYSIS_SYSTEM,
        user=user,
        output_type=PaperAssessment,
        thinking=ADAPTIVE_THINKING,
        max_tokens=8000,
    )


def analyze_papers(
    client,
    *,
    model: str,
    profile: ProjectProfile,
    papers: list[Paper],
    filter_cfg: FilterConfig,
    feedback: str = "",
) -> list[DigestItem]:
    items: list[DigestItem] = []
    for paper in papers:
        try:
            assessment = assess_paper(
                client, model=model, profile=profile, paper=paper, feedback=feedback
            )
        except Exception as exc:
            log.warning("Skipping %s after analysis error: %s", paper.arxiv_id, exc)
            continue
        if not assessment.include:
            log.info("Excluded %s (%s)", paper.arxiv_id, paper.title[:60])
            continue
        if (
            assessment.relevance < filter_cfg.min_relevance
            or assessment.actionability < filter_cfg.min_actionability
        ):
            log.info("Below score bar: %s", paper.arxiv_id)
            continue
        items.append(DigestItem(paper=paper, assessment=assessment))
    items.sort(key=lambda i: i.assessment.total_score, reverse=True)
    return items[: filter_cfg.max_items]
```

- [ ] **Step 5: Run tests, verify pass.**
- [ ] **Step 6: Commit** — `git add -A && git commit -m "feat: triage pre-rank and deep paper analysis"`

---

## Task 7: `memory.py` + `digest.py` + `deliver.py` (Stage 4 + Phases 3-4)

**Files:**
- Create: `src/research_digest/memory.py`, `src/research_digest/digest.py`, `src/research_digest/deliver.py`
- Test: `tests/test_memory_digest_deliver.py`

- [ ] **Step 1: Write the failing tests** (`tests/test_memory_digest_deliver.py`)

```python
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
```

- [ ] **Step 2: Run, verify failure.**

- [ ] **Step 3: Write `src/research_digest/memory.py`**

```python
"""Seen-paper memory and feedback ratings (build phases 3-4)."""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Union

from .models import Paper

log = logging.getLogger(__name__)

MEMORY_FILENAME = "memory.json"


class Memory:
    def __init__(self, path: Path, data: dict):
        self.path = path
        self.data = data
        self.data.setdefault("seen", {})
        self.data.setdefault("ratings", [])

    # -- persistence ---------------------------------------------------

    @classmethod
    def load(cls, state_dir: Union[str, Path]) -> "Memory":
        path = Path(state_dir) / MEMORY_FILENAME
        data: dict = {}
        if path.exists():
            try:
                data = json.loads(path.read_text())
            except json.JSONDecodeError as exc:
                log.warning("Ignoring corrupt memory file %s: %s", path, exc)
        return cls(path, data)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2))

    # -- seen papers ---------------------------------------------------

    @property
    def seen_count(self) -> int:
        return len(self.data["seen"])

    def filter_unseen(self, papers: list[Paper]) -> list[Paper]:
        return [p for p in papers if p.arxiv_id not in self.data["seen"]]

    def record_run(
        self, run_date: date, scanned: list[Paper], included_ids: set[str]
    ) -> None:
        for paper in scanned:
            self.data["seen"][paper.arxiv_id] = {
                "date": run_date.isoformat(),
                "title": paper.title,
                "included": paper.arxiv_id in included_ids,
            }

    # -- feedback (phase 3) ---------------------------------------------

    def add_rating(self, arxiv_id: str, rating: str, note: str = "") -> None:
        title = self.data["seen"].get(arxiv_id, {}).get("title", "")
        self.data["ratings"].append(
            {
                "arxiv_id": arxiv_id,
                "rating": rating,
                "note": note,
                "title": title,
                "date": datetime.now(timezone.utc).isoformat(),
            }
        )

    def recent_feedback(self, n: int = 20) -> str:
        lines = []
        for r in self.data["ratings"][-n:]:
            label = r.get("rating", "").upper()
            title = r.get("title") or r.get("arxiv_id", "")
            note = f" — {r['note']}" if r.get("note") else ""
            lines.append(f"- [{label}] {title}{note}")
        return "\n".join(lines)
```

- [ ] **Step 4: Write `src/research_digest/digest.py`**

```python
"""Stage 4 — render the digest as markdown."""
from __future__ import annotations

from .models import Digest, DigestItem


def _render_item(index: int, item: DigestItem) -> str:
    p, a = item.paper, item.assessment
    links = [f"[abstract]({p.abs_url})", f"[pdf]({p.pdf_url})"]
    if a.code_url:
        links.append(f"[code]({a.code_url})")
    lines = [
        f"## {index}. {p.title} (arXiv:{p.arxiv_id})",
        "",
        f"**Scores:** relevance {a.relevance}/10 · actionability {a.actionability}/10 · "
        f"impact-vs-effort {a.impact_vs_effort}/10",
        "",
        f"**What it is:** {a.what_it_is}",
        "",
        f"**Why it matters to us:** {a.why_it_matters}",
        "",
        f"**How to try it:** {a.how_to_try}",
        "",
    ]
    if a.evidence:
        lines.append("**Why this was suggested:** " + "; ".join(a.evidence))
        lines.append("")
    lines.append("**Links:** " + " · ".join(links))
    return "\n".join(lines)


def render_digest(digest: Digest) -> str:
    header = [
        f"# Research Digest — {digest.run_date.isoformat()}",
        "",
        f"**Project:** {digest.project_name} — {digest.profile_summary}",
        "",
        f"**Scanned:** {digest.papers_scanned} new papers"
        + (f" in {', '.join(digest.categories)}" if digest.categories else "")
        + f" · **Passed triage:** {digest.papers_triaged}"
        + f" · **Kept:** {len(digest.items)}",
        "",
        "---",
        "",
    ]
    if not digest.items:
        header.append(
            "**Nothing cleared the bar today.** "
            f"Scanned {digest.papers_scanned} new papers; {digest.papers_triaged} looked "
            "close enough for deep review; none had a concrete, near-term application to "
            "the current work. No filler — silence beats noise."
        )
        return "\n".join(header) + "\n"
    body = "\n\n---\n\n".join(
        _render_item(i, item) for i, item in enumerate(digest.items, 1)
    )
    return "\n".join(header) + body + "\n"
```

- [ ] **Step 5: Write `src/research_digest/deliver.py`**

```python
"""Stage 4 — deliver the digest (markdown file, optional Slack webhook)."""
from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Union

import requests

from .config import Config
from .models import Digest

log = logging.getLogger(__name__)

SLACK_LIMIT = 3500


def write_digest(markdown: str, run_date: date, output_dir: Union[str, Path]) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{run_date.isoformat()}.md"
    path.write_text(markdown)
    return path


def post_to_slack(markdown: str, webhook_url: str) -> bool:
    text = markdown
    if len(text) > SLACK_LIMIT:
        text = text[:SLACK_LIMIT] + "\n…(truncated — see the markdown digest)"
    try:
        resp = requests.post(webhook_url, json={"text": text}, timeout=15)
        return resp.status_code == 200
    except requests.RequestException as exc:
        log.warning("Slack delivery failed: %s", exc)
        return False


def deliver(markdown: str, digest: Digest, config: Config) -> Path:
    path = write_digest(markdown, digest.run_date, config.delivery.output_dir)
    log.info("Digest written to %s", path)
    webhook = config.slack_webhook()
    if webhook:
        ok = post_to_slack(markdown, webhook)
        log.info("Slack delivery %s", "succeeded" if ok else "failed")
    return path
```

- [ ] **Step 6: Run tests, verify pass.**
- [ ] **Step 7: Commit** — `git add -A && git commit -m "feat: memory store, digest rendering, delivery"`

---

## Task 8: `pipeline.py`

**Files:**
- Create: `src/research_digest/pipeline.py`
- Test: `tests/test_pipeline.py`

- [ ] **Step 1: Write the failing tests** (`tests/test_pipeline.py`)

```python
from datetime import datetime, timezone

from research_digest import pipeline
from research_digest.config import Config
from research_digest.memory import Memory
from research_digest.models import (
    PaperAssessment,
    ProjectProfile,
    TriageBatch,
    TriageResult,
)
from research_digest.profiler import save_profile

PROFILE_FIELDS = dict(
    summary="ACT imitation learning.",
    current_focus=["chunk stability"],
    pain_points=["slow sampling"],
    stack=["PyTorch"],
    keywords=["action chunking"],
    cross_domain_hints=["consistency models"],
)


def _config(tmp_path):
    return Config.model_validate(
        {
            "project": {"name": "robo"},
            "arxiv": {"categories": ["cs.RO"], "lookback_days": 2},
            "state_dir": str(tmp_path / "state"),
            "delivery": {"output_dir": str(tmp_path / "digests")},
        }
    )


def _fresh_profile():
    return ProjectProfile(
        **PROFILE_FIELDS, generated_at=datetime.now(timezone.utc), sources=["x"]
    )


def _seed(tmp_path, monkeypatch, make_paper):
    cfg = _config(tmp_path)
    save_profile(_fresh_profile(), cfg.state_dir)
    papers = [
        make_paper("2507.00001", title="Winner"),
        make_paper("2507.00002", title="Loser"),
    ]
    monkeypatch.setattr(pipeline, "fetch_recent_papers", lambda *a, **k: papers)
    return cfg


def test_full_run_writes_digest_and_memory(tmp_path, monkeypatch, fake_client_factory, make_paper):
    cfg = _seed(tmp_path, monkeypatch, make_paper)
    client = fake_client_factory(
        [
            TriageBatch(
                results=[
                    TriageResult(arxiv_id="2507.00001", score=9, reason="hit"),
                    TriageResult(arxiv_id="2507.00002", score=2, reason="miss"),
                ]
            ),
            PaperAssessment(
                include=True, relevance=9, actionability=8, impact_vs_effort=7,
                what_it_is="w", why_it_matters="y", how_to_try="h",
            ),
        ]
    )
    path = pipeline.run_pipeline(cfg, client=client)
    assert path is not None and path.exists()
    text = path.read_text()
    assert "Winner" in text
    assert "Loser" not in text
    mem = Memory.load(cfg.state_dir)
    assert mem.seen_count == 2
    assert mem.data["seen"]["2507.00001"]["included"] is True
    assert mem.data["seen"]["2507.00002"]["included"] is False


def test_second_run_skips_seen_papers(tmp_path, monkeypatch, fake_client_factory, make_paper):
    cfg = _seed(tmp_path, monkeypatch, make_paper)
    first = fake_client_factory(
        [
            TriageBatch(results=[TriageResult(arxiv_id="2507.00001", score=9, reason="r")]),
            PaperAssessment(include=True, relevance=9, actionability=8, impact_vs_effort=7),
        ]
    )
    pipeline.run_pipeline(cfg, client=first)
    # Second run: same fetched papers, but all are already seen. A client with no
    # queued outputs proves no triage/analysis calls happen.
    empty_client = fake_client_factory([])
    path = pipeline.run_pipeline(cfg, client=empty_client)
    assert path is not None
    assert "Nothing cleared the bar" in path.read_text()


def test_dry_run_makes_no_llm_calls_and_writes_nothing(tmp_path, monkeypatch, fake_client_factory, make_paper):
    cfg = _seed(tmp_path, monkeypatch, make_paper)
    path = pipeline.run_pipeline(cfg, dry_run=True, client=fake_client_factory([]))
    assert path is None
    assert not (tmp_path / "digests").exists()
    assert Memory.load(cfg.state_dir).seen_count == 0
```

- [ ] **Step 2: Run, verify failure.**

- [ ] **Step 3: Write `src/research_digest/pipeline.py`**

```python
"""Orchestrates one full digest run (Stages 1-4)."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import llm
from .analyzer import analyze_papers
from .arxiv_client import fetch_recent_papers
from .config import Config
from .deliver import deliver
from .digest import render_digest
from .memory import Memory
from .models import Digest
from .profiler import get_profile, load_cached_profile
from .repo_reader import read_repos
from .triage import triage_papers

log = logging.getLogger(__name__)


def run_pipeline(
    config: Config,
    *,
    refresh_profile: bool = False,
    dry_run: bool = False,
    client=None,
    now: Optional[datetime] = None,
) -> Optional[Path]:
    """Run Stage 1-4 once. Returns the digest path, or None on dry runs."""
    now = now or datetime.now(timezone.utc)
    run_date = now.date()
    memory = Memory.load(config.state_dir)

    log.info("Stage 1 — fetching new papers from arXiv…")
    papers = fetch_recent_papers(
        config.arxiv.categories,
        config.arxiv.lookback_days,
        config.arxiv.max_results,
        now=now,
    )
    unseen = memory.filter_unseen(papers)
    log.info(
        "%d fetched, %d unseen (%d already in memory)",
        len(papers), len(unseen), len(papers) - len(unseen),
    )

    if dry_run:
        cached = load_cached_profile(config.state_dir)
        if cached:
            age_h = (now - cached.generated_at).total_seconds() / 3600
            status = f"{age_h:.1f}h old ({'fresh' if age_h < config.profile.max_age_hours else 'stale'})"
        else:
            status = "missing (will be built on the first real run)"
        log.info(
            "Dry run: profile cache %s; %d papers would enter triage. Stopping before LLM stages.",
            status, len(unseen),
        )
        return None

    if client is None:
        client = llm.get_client()

    log.info("Stage 2 — project state profile…")
    profile = get_profile(
        client,
        config,
        lambda: read_repos(config.repos, config.github_token()),
        force_refresh=refresh_profile,
    )

    feedback = memory.recent_feedback()

    triaged = []
    if unseen:
        log.info("Stage 3 — triaging %d papers…", len(unseen))
        triaged = triage_papers(
            client,
            model=config.models.triage,
            profile=profile,
            papers=unseen,
            threshold=config.filter.triage_threshold,
            feedback=feedback,
        )

    items = []
    if triaged:
        log.info("Stage 4 — deep-assessing %d candidate(s)…", len(triaged))
        items = analyze_papers(
            client,
            model=config.models.analysis,
            profile=profile,
            papers=[p for p, _ in triaged],
            filter_cfg=config.filter,
            feedback=feedback,
        )

    digest = Digest(
        run_date=run_date,
        project_name=config.project.name,
        profile_summary=profile.summary,
        categories=config.arxiv.categories,
        papers_scanned=len(unseen),
        papers_triaged=len(triaged),
        items=items,
    )
    path = deliver(render_digest(digest), digest, config)

    memory.record_run(run_date, unseen, {i.paper.arxiv_id for i in items})
    memory.save()
    log.info("Done: %d recommendation(s) → %s", len(items), path)
    return path
```

- [ ] **Step 4: Run tests, verify pass.**
- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat: pipeline orchestrator"`

---

## Task 9: `templates.py` + `cli.py`

**Files:**
- Create: `src/research_digest/templates.py`, `src/research_digest/cli.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write the failing tests** (`tests/test_cli.py`)

```python
import research_digest.cli as cli
from research_digest.memory import Memory


def test_init_creates_config_and_refuses_overwrite(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init"]) == 0
    assert (tmp_path / "config.yaml").exists()
    assert "research-digest run" in capsys.readouterr().out
    assert cli.main(["init"]) == 1


def test_init_template_is_valid_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli.main(["init"])
    from research_digest.config import load_config

    cfg = load_config(tmp_path / "config.yaml")
    assert cfg.models.analysis == "claude-opus-4-8"
    assert cfg.arxiv.categories  # non-empty


def test_rate_records_feedback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    assert cli.main(["rate", "2507.00001", "up", "--note", "great"]) == 0
    mem = Memory.load(".digest_state")
    assert mem.data["ratings"][0] ["arxiv_id"] == "2507.00001"
    assert mem.data["ratings"][0]["rating"] == "up"


def test_run_dispatches_to_pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    calls = {}

    def fake_run_pipeline(config, *, refresh_profile, dry_run):
        calls["dry_run"] = dry_run
        calls["refresh_profile"] = refresh_profile
        return None

    monkeypatch.setattr(cli, "run_pipeline", fake_run_pipeline)
    assert cli.main(["run", "--dry-run", "--refresh-profile"]) == 0
    assert calls == {"dry_run": True, "refresh_profile": True}


def test_missing_config_is_friendly_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["run"]) == 1
    assert "init" in capsys.readouterr().err


def test_history_lists_digests(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    d = tmp_path / "digests"
    d.mkdir()
    (d / "2026-07-05.md").write_text("x")
    assert cli.main(["history"]) == 0
    out = capsys.readouterr().out
    assert "2026-07-05.md" in out


def test_schedule_prints_cron_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    assert cli.main(["schedule"]) == 0
    out = capsys.readouterr().out
    assert "30 7 * * *" in out
    assert "launchd" in out.lower() or "launchagent" in out.lower()
```

- [ ] **Step 2: Run, verify failure.**

- [ ] **Step 3: Write `src/research_digest/templates.py`**

```python
"""Text templates (config starter)."""

CONFIG_TEMPLATE = """\
# Codebase-Aware Research Digest — configuration
# Edit this file, then run: research-digest run

project:
  name: My project
  # Seed description: one short paragraph on what you're building and this
  # sprint's priorities. The profile built from your repos refines this.
  description: >
    Describe what your team is building and its current priorities here.

# Repositories to model (Stage 2). GitHub URLs and/or local paths.
# For private repos, export a token in the env var named below
# (a fine-grained PAT with read-only Contents + Issues is enough).
repos: []
#  - https://github.com/your-org/your-repo
#  - ~/code/your-local-repo

github_token_env: GITHUB_TOKEN

arxiv:
  # Categories to watch: https://arxiv.org/category_taxonomy
  categories: [cs.RO, cs.LG]
  lookback_days: 2      # window of "new" papers per run
  max_results: 300      # hard cap per run

filter:
  triage_threshold: 6   # 0-10; papers below this never reach deep review
  min_relevance: 6      # deep-review score bars (0-10)
  min_actionability: 5
  max_items: 5          # max recommendations per digest

models:
  triage: claude-haiku-4-5     # cheap pre-rank over all new papers
  analysis: claude-opus-4-8    # profile building + deep assessment

profile:
  max_age_hours: 24     # rebuild the project profile when older than this

delivery:
  output_dir: digests
  # Optional: name of an env var holding a Slack incoming-webhook URL.
  slack_webhook_env: null

state_dir: .digest_state
"""
```

- [ ] **Step 4: Write `src/research_digest/cli.py`**

```python
"""Command-line interface."""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Optional

from . import llm
from .config import load_config
from .memory import Memory
from .pipeline import run_pipeline
from .profiler import get_profile, load_cached_profile
from .repo_reader import read_repos
from .templates import CONFIG_TEMPLATE


def cmd_init(args) -> int:
    path = Path(args.config)
    if path.exists():
        print(f"{path} already exists — not overwriting.", file=sys.stderr)
        return 1
    path.write_text(CONFIG_TEMPLATE)
    print(f"Wrote {path}.")
    print("Edit it (project description, repos, arXiv categories), then run:")
    print("  research-digest run")
    return 0


def cmd_profile(args) -> int:
    config = load_config(args.config)
    profile = None if args.refresh else load_cached_profile(config.state_dir)
    if profile is None:
        client = llm.get_client()
        profile = get_profile(
            client,
            config,
            lambda: read_repos(config.repos, config.github_token()),
            force_refresh=True,
        )
    print(profile.compact())
    print(
        f"\n(generated {profile.generated_at:%Y-%m-%d %H:%M} UTC "
        f"from {len(profile.sources)} source(s))"
    )
    return 0


def cmd_run(args) -> int:
    config = load_config(args.config)
    path = run_pipeline(
        config, refresh_profile=args.refresh_profile, dry_run=args.dry_run
    )
    if path:
        print(f"Digest written: {path}")
    return 0


def cmd_rate(args) -> int:
    config = load_config(args.config)
    memory = Memory.load(config.state_dir)
    memory.add_rating(args.arxiv_id, args.rating, note=args.note)
    memory.save()
    print(f"Recorded '{args.rating}' for {args.arxiv_id}. Future runs will use this feedback.")
    return 0


def cmd_history(args) -> int:
    config = load_config(args.config)
    out = Path(config.delivery.output_dir)
    digests = sorted(out.glob("*.md")) if out.exists() else []
    print(f"Digests ({len(digests)}):")
    for d in digests:
        print(f"  {d}")
    memory = Memory.load(config.state_dir)
    print(f"Papers in memory: {memory.seen_count}")
    feedback = memory.recent_feedback(5)
    if feedback:
        print("Recent feedback:")
        print(feedback)
    return 0


def cmd_schedule(args) -> int:
    config = load_config(args.config)
    exe = shutil.which("research-digest") or str(Path(sys.prefix) / "bin" / "research-digest")
    cwd = Path.cwd()
    print("Run the digest every morning at 07:30 with cron (crontab -e):\n")
    print(f'  30 7 * * * cd "{cwd}" && "{exe}" run >> "{cwd}/{config.state_dir}/cron.log" 2>&1\n')
    print("On macOS, a LaunchAgent survives sleep/reboots better. Save this as")
    print("~/Library/LaunchAgents/com.research-digest.daily.plist and run")
    print("`launchctl load ~/Library/LaunchAgents/com.research-digest.daily.plist`:\n")
    print(f"""  <?xml version="1.0" encoding="UTF-8"?>
  <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
    "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
  <plist version="1.0"><dict>
    <key>Label</key><string>com.research-digest.daily</string>
    <key>ProgramArguments</key>
    <array><string>{exe}</string><string>run</string></array>
    <key>WorkingDirectory</key><string>{cwd}</string>
    <key>StartCalendarInterval</key>
    <dict><key>Hour</key><integer>7</integer><key>Minute</key><integer>30</integer></dict>
    <key>StandardOutPath</key><string>{cwd}/{config.state_dir}/launchd.log</string>
    <key>StandardErrorPath</key><string>{cwd}/{config.state_dir}/launchd.log</string>
  </dict></plist>""")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="research-digest",
        description="Codebase-aware daily research digest: reads your repos, filters "
        "new arXiv papers by fit to your current problems, and tells you how to use them.",
    )
    parser.add_argument("--config", default="config.yaml", help="path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="create a starter config.yaml")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("profile", help="build or show the project state profile")
    p.add_argument("--refresh", action="store_true", help="force a rebuild from the repos")
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("run", help="run the full daily pipeline")
    p.add_argument("--dry-run", action="store_true",
                   help="fetch and count papers only; no LLM calls, no writes")
    p.add_argument("--refresh-profile", action="store_true",
                   help="rebuild the project profile before running")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("rate", help="record feedback on a recommended paper (phase 3)")
    p.add_argument("arxiv_id")
    p.add_argument("rating", choices=["up", "down"])
    p.add_argument("--note", default="", help="why it was/wasn't useful")
    p.set_defaults(func=cmd_rate)

    p = sub.add_parser("history", help="list past digests, memory size, recent feedback")
    p.set_defaults(func=cmd_history)

    p = sub.add_parser("schedule", help="print cron/launchd instructions for the daily run")
    p.set_defaults(func=cmd_schedule)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Run tests, verify pass.**
- [ ] **Step 6: Commit** — `git add -A && git commit -m "feat: CLI (init/profile/run/rate/history/schedule)"`

---

## Task 10: `README.md` + `config.example.yaml`

**Files:**
- Create: `README.md`, `config.example.yaml`

- [ ] **Step 1: Write `config.example.yaml`** — exactly the content of `templates.CONFIG_TEMPLATE` (keep in sync; generate it):

```bash
.venv/bin/python -c "from research_digest.templates import CONFIG_TEMPLATE; open('config.example.yaml','w').write(CONFIG_TEMPLATE)"
```

- [ ] **Step 2: Write `README.md`** covering: what it is (one paragraph, echoing the spec's pitch), how it works (the 4 stages + memory/feedback), quickstart (venv install, `init`, edit config, `ANTHROPIC_API_KEY`, optional `GITHUB_TOKEN`, `profile`, `run`), all CLI commands, scheduling, how the phases from the spec map to features, cost notes (Haiku triage + Opus analysis), and design principles (fit-not-similarity, honest silence, read-only repo access, transparency via evidence).

- [ ] **Step 3: Commit** — `git add -A && git commit -m "docs: README and example config"`

---

## Task 11: Verification (live smoke tests) + review

- [ ] **Step 1: Full test suite** — `.venv/bin/python -m pytest -q` → all green.
- [ ] **Step 2: Entry point** — `.venv/bin/research-digest --help` shows all six subcommands.
- [ ] **Step 3: Live arXiv smoke test** (network):

```bash
.venv/bin/python - <<'EOF'
from research_digest.arxiv_client import fetch_recent_papers
papers = fetch_recent_papers(["cs.LG"], lookback_days=4, max_results=25)
print(len(papers), "papers;", papers[0].arxiv_id, papers[0].title[:60] if papers else "")
EOF
```
Expected: >0 papers with sane fields.

- [ ] **Step 4: Live GitHub smoke test** (network, unauthenticated):

```bash
.venv/bin/python - <<'EOF'
from research_digest.repo_reader import read_repo
s = read_repo("https://github.com/huggingface/lerobot")
print(s.name, "| readme:", len(s.readme), "| commits:", len(s.recent_commits),
      "| issues:", len(s.open_issues), "| manifests:", list(s.manifests), "| tree:", len(s.tree))
EOF
```
Expected: non-empty readme/commits/tree.

- [ ] **Step 5: End-to-end sandbox** — in a scratch dir: `research-digest init`, edit config to a real repo + categories, `research-digest run --dry-run` → prints fetched/unseen counts and profile status without touching the LLM. `rate`/`history`/`schedule` behave.
- [ ] **Step 6: Adversarial review** — multi-agent review of the full diff; fix confirmed findings; re-run suite.
- [ ] **Step 7: Final commit.**

## Self-review notes

- Spec coverage: Stage 1 → Task 3; Stage 2 → Tasks 4-5 (§5.1 access paths: public URLs + token + local paths; §5.2 signals all read; §5.5 read-only/transparent via `evidence`); Stage 3 → Task 6 (fit-not-similarity prompts, cross-domain per §5.4); Stage 4 → Tasks 7 (honest silence, links, delivery choice); Phase 1 → `run` + `schedule`; Phase 2 → profile cache max-age + `--refresh-profile`; Phase 3 → `rate` + feedback injection; Phase 4 → seen-paper memory. §7 "what we'd need" → config seed/description/repos/categories/delivery.
- Type consistency: `ProjectProfile.compact()` used by triage/analyzer; `FilterConfig` field names (`min_relevance`, `min_actionability`, `max_items`, `triage_threshold`) consistent across config/analyzer/pipeline; `TriageBatch.results`; `PaperAssessment.total_score` property (not serialized — used only for sorting).
