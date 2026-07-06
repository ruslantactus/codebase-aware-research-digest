"""Stage 4 — deliver the digest (markdown file, optional Slack/email/Notion)."""
from __future__ import annotations

import json
import logging
import re
import smtplib
import ssl
import time
from datetime import date
from email.message import EmailMessage
from pathlib import Path
from typing import Optional, Union

import requests

from .config import Config, EmailConfig
from .models import Digest

log = logging.getLogger(__name__)

SLACK_LIMIT = 3500
SMTP_TIMEOUT = 30
NOTION_API = "https://api.notion.com/v1"
NOTION_VERSION = "2025-09-03"
NOTION_TEXT_LIMIT = 2000  # max chars per rich_text run
NOTION_BLOCK_BATCH = 100  # max blocks per create/append request


def write_digest(markdown: str, digest: Digest, output_dir: Union[str, Path]) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = digest.run_date.isoformat()
    # Never clobber an earlier digest from the same day (e.g. a rerun that
    # found new papers): pick the first free '<date>', '<date>-2', …. One stem
    # decision covers both the .md and its structured .json sibling, so a stem
    # is taken as soon as EITHER file exists.
    stem = base
    suffix = 2
    while (out / f"{stem}.md").exists() or (out / f"{stem}.json").exists():
        stem = f"{base}-{suffix}"
        suffix += 1
    path = out / f"{stem}.md"
    path.write_text(markdown, encoding="utf-8")
    (out / f"{stem}.json").write_text(
        json.dumps(digest.model_dump(mode="json"), indent=2), encoding="utf-8"
    )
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


def send_email(
    markdown: str,
    run_date: date,
    cfg: EmailConfig,
    creds: tuple[Optional[str], Optional[str]],
) -> bool:
    msg = EmailMessage()
    msg["Subject"] = f"Research digest — {run_date.isoformat()}"
    msg["From"] = cfg.from_addr
    msg["To"] = ", ".join(cfg.to)
    msg.set_content(markdown, charset="utf-8")
    username, password = creds
    # Explicit context: without one, some Python configurations skip
    # certificate/hostname verification, exposing the SMTP password to MITM.
    ctx = ssl.create_default_context()
    try:
        if cfg.smtp_port == 465:
            server = smtplib.SMTP_SSL(
                cfg.smtp_host, cfg.smtp_port, timeout=SMTP_TIMEOUT, context=ctx
            )
        else:
            server = smtplib.SMTP(cfg.smtp_host, cfg.smtp_port, timeout=SMTP_TIMEOUT)
        try:
            if cfg.smtp_port != 465 and cfg.starttls:
                server.starttls(context=ctx)
            if username and password:
                server.login(username, password)
            server.send_message(msg)
        finally:
            server.quit()
        return True
    except (OSError, smtplib.SMTPException) as exc:
        log.warning("Email delivery failed: %s", exc)
        return False


# --- markdown → Notion blocks -------------------------------------------------
# Only the constructs render_digest() emits: #/##/### headings, paragraphs,
# '- ' bullets, '---' dividers, **bold**, [text](url). Anything else falls
# back to a plain paragraph.

_INLINE_RE = re.compile(r"\*\*(.+?)\*\*|\[([^\]]+)\]\(([^)\s]+)\)")


def _text_run(content: str, bold: bool = False, link: Optional[str] = None) -> dict:
    text: dict = {"content": content[:NOTION_TEXT_LIMIT]}
    if link:
        text["link"] = {"url": link}
    run: dict = {"type": "text", "text": text}
    if bold:
        run["annotations"] = {"bold": True}
    return run


def _rich_text(text: str) -> list[dict]:
    runs: list[dict] = []
    pos = 0
    for m in _INLINE_RE.finditer(text):
        if m.start() > pos:
            runs.append(_text_run(text[pos : m.start()]))
        if m.group(1) is not None:  # **bold**
            runs.append(_text_run(m.group(1), bold=True))
        else:  # [text](url)
            runs.append(_text_run(m.group(2), link=m.group(3)))
        pos = m.end()
    if pos < len(text):
        runs.append(_text_run(text[pos:]))
    return runs


def _block(block_type: str, text: str) -> dict:
    return {"object": "block", "type": block_type, block_type: {"rich_text": _rich_text(text)}}


def markdown_to_notion_blocks(markdown: str) -> list[dict]:
    blocks: list[dict] = []
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line == "---":
            blocks.append({"object": "block", "type": "divider", "divider": {}})
        elif line.startswith("### "):
            blocks.append(_block("heading_3", line[4:]))
        elif line.startswith("## "):
            blocks.append(_block("heading_2", line[3:]))
        elif line.startswith("# "):
            blocks.append(_block("heading_1", line[2:]))
        elif line.startswith("- "):
            blocks.append(_block("bulleted_list_item", line[2:]))
        else:
            blocks.append(_block("paragraph", line))
    return blocks


def _notion_request(http, method: str, url: str, headers: dict, payload: dict):
    resp = getattr(http, method)(url, headers=headers, json=payload, timeout=30)
    if resp.status_code == 429:
        # Rate limited: honor Retry-After once, then take whatever we get.
        try:
            delay = float(resp.headers.get("Retry-After", "1"))
        except ValueError:
            delay = 1.0
        time.sleep(delay)
        resp = getattr(http, method)(url, headers=headers, json=payload, timeout=30)
    return resp


def post_to_notion(
    markdown: str, run_date: date, token: str, parent_page_id: str, session=None
) -> bool:
    http = session or requests
    headers = {
        "Authorization": f"Bearer {token}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }
    blocks = markdown_to_notion_blocks(markdown)
    payload = {
        "parent": {"type": "page_id", "page_id": parent_page_id},
        "properties": {
            "title": {
                "title": [
                    {
                        "type": "text",
                        "text": {"content": f"Research digest — {run_date.isoformat()}"},
                    }
                ]
            }
        },
        "children": blocks[:NOTION_BLOCK_BATCH],
    }
    try:
        resp = _notion_request(http, "post", f"{NOTION_API}/pages", headers, payload)
        if resp.status_code != 200:
            log.warning("Notion delivery failed: HTTP %s — %s", resp.status_code, resp.text)
            return False
        page_id = resp.json()["id"]
        # The created page's id is a valid block id: append the overflow in
        # slices of ≤100 blocks, in order.
        for start in range(NOTION_BLOCK_BATCH, len(blocks), NOTION_BLOCK_BATCH):
            chunk = blocks[start : start + NOTION_BLOCK_BATCH]
            resp = _notion_request(
                http,
                "patch",
                f"{NOTION_API}/blocks/{page_id}/children",
                headers,
                {"children": chunk},
            )
            if resp.status_code != 200:
                log.warning("Notion delivery failed: HTTP %s — %s", resp.status_code, resp.text)
                return False
        return True
    except requests.RequestException as exc:
        log.warning("Notion delivery failed: %s", exc)
        return False


def deliver(markdown: str, digest: Digest, config: Config) -> Path:
    path = write_digest(markdown, digest, config.delivery.output_dir)
    log.info("Digest written to %s", path)
    webhook = config.slack_webhook()
    if webhook:
        ok = post_to_slack(markdown, webhook)
        log.info("Slack delivery %s", "succeeded" if ok else "failed")
    if config.delivery.email:
        ok = send_email(markdown, digest.run_date, config.delivery.email, config.email_credentials())
        log.info("Email delivery %s", "succeeded" if ok else "failed")
    if config.delivery.notion:
        token = config.notion_token()
        if token:
            ok = post_to_notion(markdown, digest.run_date, token, config.delivery.notion.parent_page_id)
            log.info("Notion delivery %s", "succeeded" if ok else "failed")
        else:
            log.warning(
                "Notion delivery skipped: env var %s is not set",
                config.delivery.notion.token_env,
            )
    return path
