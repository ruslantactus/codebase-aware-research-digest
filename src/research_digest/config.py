"""Configuration loading (config.yaml)."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class ConfigError(ValueError):
    """A config file that exists but cannot be parsed or validated."""


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "My project"
    description: str = ""


class ArxivConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    categories: list[str] = Field(default_factory=lambda: ["cs.LG"])
    lookback_days: int = 4
    max_results: int = 500


class SourcesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hf_daily_papers: bool = True


class FilterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    triage_threshold: int = 6
    min_relevance: int = 6
    min_actionability: int = 5
    max_items: int = 5


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["auto", "api", "claude-code"] = "auto"
    triage: str = "claude-haiku-5-5"
    analysis: str = "claude-opus-5-5"


class ProfileConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_age_hours: int = 24
    # Run `git fetch` + fast-forward on local repos before reading them, so
    # the profile reflects origin. Never touches uncommitted work; fails soft.
    pull_repos: bool = False


class ScheduleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # 24-hour local time ("HH:MM"). When set, `research-digest ui` runs the
    # launch project's digest at (or, catching up, after) this time — every
    # day, or once a week when frequency is "weekly". None disables the
    # schedule. (The name predates weekly mode; it is simply the run time.)
    daily_at: Optional[str] = None
    frequency: Literal["daily", "weekly"] = "daily"
    # Which day a weekly schedule fires on; ignored for daily schedules.
    weekday: Literal[
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"
    ] = "monday"

    @field_validator("daily_at")
    @classmethod
    def _validate_daily_at(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
            raise ValueError(
                f'must be a 24-hour "HH:MM" time such as "07:30", got {value!r}'
            )
        return value


class EmailConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    smtp_host: str
    smtp_port: int = 587
    starttls: bool = True
    username_env: Optional[str] = None
    password_env: Optional[str] = None
    from_addr: str
    to: list[str] = Field(min_length=1)


class NotionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token_env: str = "NOTION_TOKEN"
    parent_page_id: str


class DeliveryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output_dir: str = "digests"
    slack_webhook_env: Optional[str] = None
    email: Optional[EmailConfig] = None
    notion: Optional[NotionConfig] = None


def _digest_home() -> Path:
    """Cross-project home (mirrors llm.digest_home; duplicated to avoid an
    import cycle — llm imports config)."""
    override = os.environ.get("RESEARCH_DIGEST_HOME")
    return Path(override).expanduser() if override else Path.home() / ".research-digest"


GITHUB_TOKEN_FILE = "github_token"


def stored_github_token() -> Optional[str]:
    """Token saved via the UI (Settings → GitHub access): a single line in an
    owner-only file under the digest home. None when absent/empty."""
    try:
        token = (_digest_home() / GITHUB_TOKEN_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return token or None


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    repos: list[str] = Field(default_factory=list)
    github_token_env: str = "GITHUB_TOKEN"
    arxiv: ArxivConfig = Field(default_factory=ArxivConfig)
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    filter: FilterConfig = Field(default_factory=FilterConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    profile: ProfileConfig = Field(default_factory=ProfileConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    delivery: DeliveryConfig = Field(default_factory=DeliveryConfig)
    state_dir: str = ".digest_state"

    def github_token(self) -> Optional[str]:
        # The env var (per-project configurable) deliberately outranks the
        # UI-stored token, so power users can still override per project.
        return (
            os.environ.get(self.github_token_env)
            or stored_github_token()
            or None
        )

    def slack_webhook(self) -> Optional[str]:
        if self.delivery.slack_webhook_env:
            return os.environ.get(self.delivery.slack_webhook_env) or None
        return None

    def email_credentials(self) -> tuple[Optional[str], Optional[str]]:
        email = self.delivery.email
        if email is None:
            return None, None
        username = os.environ.get(email.username_env) if email.username_env else None
        password = os.environ.get(email.password_env) if email.password_env else None
        return username or None, password or None

    def notion_token(self) -> Optional[str]:
        if self.delivery.notion:
            return os.environ.get(self.delivery.notion.token_env) or None
        return None


def _one_line(text: str) -> str:
    return " ".join(text.split())


def load_config(path: Union[str, Path] = "config.yaml") -> Config:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Config file not found: {p}. Run `research-digest init` to create one."
        )
    try:
        data = yaml.safe_load(p.read_text()) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{p} is not valid YAML: {_one_line(str(exc))}") from exc
    try:
        return Config.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in err['loc']) or '(top level)'}: {err['msg']}"
            for err in exc.errors()
        )
        raise ConfigError(f"{p} is invalid: {problems}") from exc
