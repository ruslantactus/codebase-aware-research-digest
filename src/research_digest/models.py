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
    code_url: Optional[str] = None  # from secondary sources (e.g. HF daily papers)
    project_url: Optional[str] = None  # project/demo page, distinct from code


class RepoSignals(BaseModel):
    """Raw signals extracted from one repository (Stage 2 input)."""

    name: str
    source: str  # URL or local path
    description: Optional[str] = None
    readme: str = ""
    docs: dict[str, str] = Field(default_factory=dict)  # path -> content
    languages: list[str] = Field(default_factory=list)
    recent_commits: list[str] = Field(default_factory=list)
    pull_requests: list[str] = Field(default_factory=list)
    open_issues: list[str] = Field(default_factory=list)
    todos: list[str] = Field(default_factory=list)
    manifests: dict[str, str] = Field(default_factory=dict)
    interesting_files: dict[str, str] = Field(default_factory=dict)
    tree: list[str] = Field(default_factory=list)


class ComponentArea(BaseModel):
    """One technical pillar the project's mission requires."""

    name: str
    status: str  # mature / in-progress / struggling / not-started (via prompt, not enum)
    needs: str  # what would concretely advance this pillar, phrased for paper-matching


class ProfileDraft(BaseModel):
    """The LLM-generated portion of the project profile."""

    summary: str
    mission: str  # the end goal and why the project exists, inferred from all signals
    progress: str  # what is built, what is mid-flight, overall maturity
    current_focus: list[str] = Field(default_factory=list)
    pain_points: list[str] = Field(default_factory=list)
    components: list[ComponentArea] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    stack: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    cross_domain_hints: list[str] = Field(default_factory=list)


class ProjectProfile(ProfileDraft):
    """Project state profile (Stage 2 output), cached between runs."""

    generated_at: datetime
    sources: list[str] = Field(default_factory=list)
    repos: list[str] = Field(default_factory=list)  # configured repo list at build time

    def compact(self) -> str:
        """Plain-text form injected into triage/analysis prompts."""
        lines = [
            f"Summary: {self.summary}",
            f"Mission: {self.mission}",
            f"Progress: {self.progress}",
            "",
            "Current focus:",
        ]
        lines += [f"- {f}" for f in self.current_focus]
        lines.append("")
        lines.append("Pain points:")
        lines += [f"- {p}" for p in self.pain_points]
        lines.append("")
        lines.append("Component areas the mission requires:")
        lines += [f"- {c.name} [{c.status}]: {c.needs}" for c in self.components]
        lines.append("")
        lines.append("Inferred next steps:")
        lines += [f"- {s}" for s in self.next_steps]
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


class JargonTerm(BaseModel):
    """One unavoidable technical term, marked [[like this]] in prose, with a
    plain-language explanation drawn from the paper itself."""

    term: str
    explanation: str


class PaperAssessment(BaseModel):
    """Deep per-paper verdict + annotation (Stages 3-4)."""

    include: bool
    relevance: int = Field(ge=0, le=10)
    actionability: int = Field(ge=0, le=10)
    impact_vs_effort: int = Field(ge=0, le=10)
    # plain-language statement of what the paper did that nobody did before
    whats_new: str = ""
    what_it_is: str = ""
    why_it_matters: str = ""
    how_to_try: str = ""
    # 2-5 short chips naming the specific profile item each paper advances
    helps_with: list[str] = Field(default_factory=list)
    # explanations for terms marked [[like this]] in the prose fields
    jargon: list[JargonTerm] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    code_url: Optional[str] = None

    @property
    def total_score(self) -> int:
        return self.relevance + self.actionability + self.impact_vs_effort


class DigestItem(BaseModel):
    paper: Paper
    assessment: PaperAssessment
    project_url: Optional[str] = None
    helps_with: list[str] = Field(default_factory=list)  # mirrored from the assessment
    whats_new: str = ""  # mirrored from the assessment
    jargon: list[JargonTerm] = Field(default_factory=list)  # mirrored from the assessment


class Digest(BaseModel):
    run_date: date
    project_name: str
    profile_summary: str
    categories: list[str] = Field(default_factory=list)
    source_label: str = ""  # honest "where papers came from"; empty -> categories
    papers_scanned: int = 0
    papers_triaged: int = 0
    items: list[DigestItem] = Field(default_factory=list)
