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
