import logging
import ssl
from datetime import date

import pytest
import requests

from research_digest import deliver as deliver_mod
from research_digest.config import Config, EmailConfig
from research_digest.deliver import (
    deliver,
    markdown_to_notion_blocks,
    post_to_notion,
    send_email,
)
from research_digest.models import Digest


def _digest():
    return Digest(
        run_date=date(2026, 7, 5),
        project_name="robo",
        profile_summary="ACT imitation learning on a 6-DoF arm.",
        categories=["cs.RO"],
        papers_scanned=100,
        papers_triaged=8,
        items=[],
    )


def _email_cfg(**overrides):
    base = dict(
        smtp_host="smtp.example.com",
        from_addr="digest@example.com",
        to=["a@example.com", "b@example.com"],
    )
    base.update(overrides)
    return EmailConfig(**base)


# --- email --------------------------------------------------------------------


class FakeSMTP:
    def __init__(self, host, port, timeout=None, context=None):
        self.host, self.port, self.timeout = host, port, timeout
        self.context = context
        self.starttls_called = False
        self.starttls_context = None
        self.login_args = None
        self.sent = []
        self.quit_called = False

    def starttls(self, context=None):
        self.starttls_called = True
        self.starttls_context = context

    def login(self, username, password):
        self.login_args = (username, password)

    def send_message(self, msg):
        self.sent.append(msg)

    def quit(self):
        self.quit_called = True


@pytest.fixture
def smtp_spy(monkeypatch):
    created = {"SMTP": [], "SMTP_SSL": []}

    def factory(kind):
        def make(host, port, timeout=None, context=None):
            inst = FakeSMTP(host, port, timeout, context=context)
            created[kind].append(inst)
            return inst

        return make

    monkeypatch.setattr(deliver_mod.smtplib, "SMTP", factory("SMTP"))
    monkeypatch.setattr(deliver_mod.smtplib, "SMTP_SSL", factory("SMTP_SSL"))
    return created


def test_send_email_starttls_and_message_shape(smtp_spy):
    ok = send_email("# digest body", date(2026, 7, 5), _email_cfg(), (None, None))
    assert ok is True
    assert smtp_spy["SMTP_SSL"] == []
    (server,) = smtp_spy["SMTP"]
    assert (server.host, server.port) == ("smtp.example.com", 587)
    assert server.timeout == 30
    assert server.starttls_called
    # starttls must get a verifying SSL context, or hostname/cert checks can
    # silently be skipped on some Python configurations
    assert isinstance(server.starttls_context, ssl.SSLContext)
    assert server.starttls_context.check_hostname is True
    assert server.starttls_context.verify_mode == ssl.CERT_REQUIRED
    assert server.login_args is None  # no creds configured → no login
    assert server.quit_called
    (msg,) = server.sent
    assert msg["Subject"] == "Research digest — 2026-07-05"
    assert msg["From"] == "digest@example.com"
    assert msg["To"] == "a@example.com, b@example.com"
    assert msg.get_content_type() == "text/plain"
    assert msg.get_content_charset() == "utf-8"
    assert msg.get_content().rstrip("\n") == "# digest body"


def test_send_email_port_465_uses_ssl_without_starttls(smtp_spy):
    ok = send_email("body", date(2026, 7, 5), _email_cfg(smtp_port=465), (None, None))
    assert ok is True
    assert smtp_spy["SMTP"] == []
    (server,) = smtp_spy["SMTP_SSL"]
    assert server.port == 465
    # SMTP_SSL must get a verifying SSL context too
    assert isinstance(server.context, ssl.SSLContext)
    assert server.context.check_hostname is True
    assert server.context.verify_mode == ssl.CERT_REQUIRED
    assert not server.starttls_called
    assert len(server.sent) == 1


def test_send_email_starttls_disabled(smtp_spy):
    send_email("body", date(2026, 7, 5), _email_cfg(smtp_port=25, starttls=False), (None, None))
    (server,) = smtp_spy["SMTP"]
    assert not server.starttls_called


def test_send_email_logs_in_only_with_both_creds(smtp_spy):
    send_email("body", date(2026, 7, 5), _email_cfg(), ("user", "secret"))
    assert smtp_spy["SMTP"][0].login_args == ("user", "secret")

    send_email("body", date(2026, 7, 5), _email_cfg(), ("user", None))
    assert smtp_spy["SMTP"][1].login_args is None

    send_email("body", date(2026, 7, 5), _email_cfg(), (None, "secret"))
    assert smtp_spy["SMTP"][2].login_args is None


def test_send_email_failure_warns_and_returns_false(monkeypatch, caplog):
    def boom(host, port, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(deliver_mod.smtplib, "SMTP", boom)
    with caplog.at_level(logging.WARNING):
        ok = send_email("body", date(2026, 7, 5), _email_cfg(), (None, None))
    assert ok is False
    assert "Email delivery failed" in caplog.text


# --- notion ------------------------------------------------------------------


class FakeResponse:
    def __init__(self, status_code=200, body=None, headers=None):
        self.status_code = status_code
        self._body = body if body is not None else {"id": "page-123"}
        self.headers = headers or {}
        self.text = str(self._body)

    def json(self):
        return self._body


class FakeSession:
    """Records requests; answers from a queue (default: 200 with a page id)."""

    def __init__(self, responses=None):
        self.requests = []
        self.responses = list(responses or [])

    def _handle(self, method, url, headers=None, json=None, timeout=None):
        self.requests.append(
            {"method": method, "url": url, "headers": headers, "json": json, "timeout": timeout}
        )
        return self.responses.pop(0) if self.responses else FakeResponse()

    def post(self, url, **kwargs):
        return self._handle("POST", url, **kwargs)

    def patch(self, url, **kwargs):
        return self._handle("PATCH", url, **kwargs)


SNIPPET = """\
# Research Digest — 2026-07-05

**Project:** robo — ACT imitation learning.

---

## 1. Consistency Policies (arXiv:2507.00001)

### Details

- pain point: slow sampling

**Links:** [abstract](https://arxiv.org/abs/2507.00001) · [pdf](https://arxiv.org/pdf/2507.00001)

> not a construct we emit
"""


def test_markdown_to_blocks_covers_every_construct():
    blocks = markdown_to_notion_blocks(SNIPPET)
    types = [b["type"] for b in blocks]
    assert types == [
        "heading_1",
        "paragraph",
        "divider",
        "heading_2",
        "heading_3",
        "bulleted_list_item",
        "paragraph",
        "paragraph",
    ]
    for b in blocks:
        assert b["object"] == "block"

    h1 = blocks[0]["heading_1"]["rich_text"]
    assert h1 == [{"type": "text", "text": {"content": "Research Digest — 2026-07-05"}}]

    project = blocks[1]["paragraph"]["rich_text"]
    assert project[0]["text"]["content"] == "Project:"
    assert project[0]["annotations"] == {"bold": True}
    assert project[1]["text"]["content"] == " robo — ACT imitation learning."
    assert "annotations" not in project[1]

    assert blocks[2] == {"object": "block", "type": "divider", "divider": {}}

    bullet = blocks[5]["bulleted_list_item"]["rich_text"]
    assert bullet[0]["text"]["content"] == "pain point: slow sampling"

    links = blocks[6]["paragraph"]["rich_text"]
    assert links[0]["annotations"] == {"bold": True}
    assert links[1]["text"]["content"] == " "  # plain run between bold and link
    assert links[2]["text"] == {
        "content": "abstract",
        "link": {"url": "https://arxiv.org/abs/2507.00001"},
    }
    assert links[3]["text"]["content"] == " · "
    assert links[4]["text"]["link"] == {"url": "https://arxiv.org/pdf/2507.00001"}

    # Unknown constructs fall back to plain paragraphs.
    fallback = blocks[7]["paragraph"]["rich_text"]
    assert fallback == [{"type": "text", "text": {"content": "> not a construct we emit"}}]


def test_blocks_truncate_text_runs_at_2000_chars():
    blocks = markdown_to_notion_blocks("x" * 3000)
    (run,) = blocks[0]["paragraph"]["rich_text"]
    assert len(run["text"]["content"]) == 2000


def test_post_to_notion_creates_page_with_title_and_children():
    session = FakeSession()
    ok = post_to_notion(SNIPPET, date(2026, 7, 5), "secret-token", "parent-1", session=session)
    assert ok is True
    (req,) = session.requests
    assert req["method"] == "POST"
    assert req["url"] == "https://api.notion.com/v1/pages"
    assert req["headers"] == {
        "Authorization": "Bearer secret-token",
        "Notion-Version": "2025-09-03",
        "Content-Type": "application/json",
    }
    body = req["json"]
    assert body["parent"] == {"type": "page_id", "page_id": "parent-1"}
    assert body["properties"] == {
        "title": {
            "title": [{"type": "text", "text": {"content": "Research digest — 2026-07-05"}}]
        }
    }
    assert body["children"] == markdown_to_notion_blocks(SNIPPET)


def test_post_to_notion_chunks_beyond_100_blocks():
    markdown = "\n".join(f"line {i}" for i in range(150))
    session = FakeSession()
    ok = post_to_notion(markdown, date(2026, 7, 5), "tok", "parent-1", session=session)
    assert ok is True
    create, append = session.requests
    assert len(create["json"]["children"]) == 100
    assert append["method"] == "PATCH"
    assert append["url"] == "https://api.notion.com/v1/blocks/page-123/children"
    assert append["headers"]["Authorization"] == "Bearer tok"
    children = append["json"]["children"]
    assert len(children) == 50
    assert children[0]["paragraph"]["rich_text"][0]["text"]["content"] == "line 100"
    assert children[-1]["paragraph"]["rich_text"][0]["text"]["content"] == "line 149"


def test_post_to_notion_honors_429_retry_after_once(monkeypatch):
    markdown = "\n".join(f"line {i}" for i in range(150))
    session = FakeSession(
        responses=[
            FakeResponse(200, {"id": "page-123"}),
            FakeResponse(429, {"message": "rate limited"}, headers={"Retry-After": "2"}),
            FakeResponse(200, {}),
        ]
    )
    sleeps = []
    monkeypatch.setattr(deliver_mod.time, "sleep", sleeps.append)
    ok = post_to_notion(markdown, date(2026, 7, 5), "tok", "parent-1", session=session)
    assert ok is True
    assert sleeps == [2.0]
    assert [r["method"] for r in session.requests] == ["POST", "PATCH", "PATCH"]
    # the retry re-sends the same slice
    assert session.requests[1]["json"] == session.requests[2]["json"]


def test_post_to_notion_api_error_warns_not_raises(caplog):
    session = FakeSession(responses=[FakeResponse(400, {"message": "bad request"})])
    with caplog.at_level(logging.WARNING):
        ok = post_to_notion("# hi", date(2026, 7, 5), "tok", "parent-1", session=session)
    assert ok is False
    assert "Notion delivery failed" in caplog.text
    assert len(session.requests) == 1  # no append attempts after a failed create


def test_post_to_notion_network_error_warns_not_raises(caplog):
    class ErrorSession:
        def post(self, url, **kwargs):
            raise requests.ConnectionError("no route to host")

    with caplog.at_level(logging.WARNING):
        ok = post_to_notion("# hi", date(2026, 7, 5), "tok", "parent-1", session=ErrorSession())
    assert ok is False
    assert "Notion delivery failed" in caplog.text


# --- deliver() orchestration ---------------------------------------------------


def _config(tmp_path, email=False, notion=False):
    delivery = {"output_dir": str(tmp_path / "out")}
    if email:
        delivery["email"] = {
            "smtp_host": "smtp.example.com",
            "from_addr": "digest@example.com",
            "to": ["team@example.com"],
        }
    if notion:
        delivery["notion"] = {"parent_page_id": "parent-1"}
    return Config.model_validate({"delivery": delivery})


def _fail(name):
    def _raise(*args, **kwargs):
        raise AssertionError(f"{name} must not be called")

    return _raise


def test_deliver_skips_unconfigured_channels(tmp_path, monkeypatch):
    monkeypatch.setattr(deliver_mod, "send_email", _fail("send_email"))
    monkeypatch.setattr(deliver_mod, "post_to_notion", _fail("post_to_notion"))
    path = deliver("body", _digest(), _config(tmp_path))
    assert path.exists()


def test_deliver_invokes_email_and_notion_when_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTION_TOKEN", "tok")
    email_calls, notion_calls = [], []
    monkeypatch.setattr(
        deliver_mod, "send_email", lambda *a: email_calls.append(a) or True
    )
    monkeypatch.setattr(
        deliver_mod, "post_to_notion", lambda *a, **k: notion_calls.append(a) or True
    )
    cfg = _config(tmp_path, email=True, notion=True)
    path = deliver("body", _digest(), cfg)
    assert path.exists()
    ((markdown, run_date, email_cfg, creds),) = email_calls
    assert (markdown, run_date) == ("body", date(2026, 7, 5))
    assert email_cfg is cfg.delivery.email
    assert creds == (None, None)
    ((markdown, run_date, token, parent),) = notion_calls
    assert (markdown, run_date, token, parent) == ("body", date(2026, 7, 5), "tok", "parent-1")


def test_deliver_channel_failures_do_not_stop_others_or_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTION_TOKEN", "tok")
    notion_calls = []
    monkeypatch.setattr(deliver_mod, "send_email", lambda *a: False)  # email fails
    monkeypatch.setattr(
        deliver_mod, "post_to_notion", lambda *a, **k: notion_calls.append(a) or True
    )
    path = deliver("body", _digest(), _config(tmp_path, email=True, notion=True))
    assert path.exists()  # the run still succeeds
    assert len(notion_calls) == 1  # notion still runs after the email failure


def test_deliver_missing_notion_token_skips_with_warning(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("NOTION_TOKEN", raising=False)
    monkeypatch.setattr(deliver_mod, "post_to_notion", _fail("post_to_notion"))
    with caplog.at_level(logging.WARNING):
        path = deliver("body", _digest(), _config(tmp_path, notion=True))
    assert path.exists()
    assert "Notion delivery skipped" in caplog.text
    assert "NOTION_TOKEN" in caplog.text
