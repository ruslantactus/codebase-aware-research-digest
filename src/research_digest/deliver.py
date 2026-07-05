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
