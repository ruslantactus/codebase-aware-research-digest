import json
import subprocess
from datetime import datetime
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from research_digest import llm
from research_digest.config import Config
from research_digest.llm import (
    ADAPTIVE_THINKING,
    AnthropicBackend,
    ClaudeCodeBackend,
    CredentialsError,
    get_backend,
)
from research_digest.models import ProfileDraft


@pytest.fixture(autouse=True)
def rd_home(tmp_path, monkeypatch):
    """Isolate consent/usage state from the developer's real ~/.research-digest."""
    home = tmp_path / "rd-home"
    monkeypatch.setenv("RESEARCH_DIGEST_HOME", str(home))
    return home


def _tty_stdin(monkeypatch, tty=True):
    monkeypatch.setattr(llm.sys, "stdin", SimpleNamespace(isatty=lambda: tty))


# --- AnthropicBackend (SDK path) -------------------------------------------

class FakeMessages:
    """Stands in for anthropic client.messages; returns queued parsed outputs."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        result = self.outputs.pop(0)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(parsed_output=result, stop_reason="end_turn")


class FakeSDKClient:
    def __init__(self, outputs):
        self.messages = FakeMessages(outputs)


DRAFT = ProfileDraft(
    summary="ACT imitation learning on a 6-DoF arm.",
    mission="Reliable bin-picking with a 6-DoF arm.",
    progress="Policy training works; deployment not started.",
)


def test_anthropic_backend_passes_args_and_returns_output():
    client = FakeSDKClient([DRAFT])
    backend = AnthropicBackend(client)
    out = backend.parse(
        model="claude-opus-4-8", system="sys", user="hello",
        output_type=ProfileDraft, thinking=ADAPTIVE_THINKING,
    )
    assert out is DRAFT
    call = client.messages.calls[0]
    assert call["model"] == "claude-opus-4-8"
    assert call["system"] == "sys"
    assert call["thinking"] == {"type": "adaptive"}
    assert call["output_format"] is ProfileDraft
    assert call["messages"] == [{"role": "user", "content": "hello"}]


def test_anthropic_backend_raises_on_none():
    backend = AnthropicBackend(FakeSDKClient([None]))
    with pytest.raises(RuntimeError):
        backend.parse(model="m", system="s", user="u", output_type=ProfileDraft)


def test_anthropic_backend_wraps_validation_error():
    # The SDK raises pydantic.ValidationError when max_tokens truncates the
    # structured output; parse must surface a friendly RuntimeError.
    import pydantic

    try:
        ProfileDraft.model_validate({})  # missing required 'summary'
    except pydantic.ValidationError as exc:
        validation_error = exc
    backend = AnthropicBackend(FakeSDKClient([validation_error]))
    with pytest.raises(RuntimeError) as excinfo:
        backend.parse(model="m", system="s", user="u", output_type=ProfileDraft)
    assert "schema validation" in str(excinfo.value)
    assert "max_tokens" in str(excinfo.value)


class BareClient:
    api_key = None
    auth_token = None
    credentials = None


class KeyedClient:
    api_key = "sk-test"
    auth_token = None
    credentials = None


class ProfileCredsClient:
    # e.g. an `ant auth login` profile: no env vars, but the SDK client
    # resolves credentials on its own
    api_key = None
    auth_token = None
    credentials = object()


# --- ClaudeCodeBackend (subscription path) ----------------------------------

class Reply(BaseModel):
    greeting: str
    score: int


_USAGE_DEFAULT = {"input_tokens": 10, "output_tokens": 5}


def _envelope(result_text, *, subtype="success", is_error=False,
              usage=_USAGE_DEFAULT, cost=0.0001):
    envelope = {
        "type": "result",
        "subtype": subtype,
        "is_error": is_error,
        "result": result_text,
        "stop_reason": "end_turn",
    }
    if usage is not None:
        envelope["usage"] = usage
    if cost is not None:
        envelope["total_cost_usd"] = cost
    return json.dumps(envelope)


def _proc(stdout, returncode=0, stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


class FakeRun:
    """Stands in for subprocess.run; returns queued results, records calls."""

    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append({"cmd": cmd, **kwargs})
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def _backend_with(monkeypatch, results):
    run = FakeRun(results)
    monkeypatch.setattr(llm.subprocess, "run", run)
    return ClaudeCodeBackend(binary="/fake/claude"), run


def test_claude_code_parses_clean_json(monkeypatch):
    backend, run = _backend_with(
        monkeypatch, [_proc(_envelope('{"greeting": "hi", "score": 7}'))]
    )
    out = backend.parse(
        model="claude-haiku-4-5", system="sys", user="hello", output_type=Reply
    )
    assert out == Reply(greeting="hi", score=7)
    assert len(run.calls) == 1
    call = run.calls[0]
    assert call["cmd"][0] == "/fake/claude"
    assert call["input"] == "hello"  # user prompt goes via stdin
    assert call["cmd"][call["cmd"].index("--model") + 1] == "claude-haiku-4-5"
    assert "--no-session-persistence" in call["cmd"]


def test_claude_code_strips_markdown_fences(monkeypatch):
    fenced = "```json\n{\"greeting\": \"hi\", \"score\": 7}\n```"
    backend, _ = _backend_with(monkeypatch, [_proc(_envelope(fenced))])
    out = backend.parse(model="m", system="s", user="u", output_type=Reply)
    assert out == Reply(greeting="hi", score=7)


def test_claude_code_system_prompt_includes_json_schema(monkeypatch):
    backend, run = _backend_with(
        monkeypatch, [_proc(_envelope('{"greeting": "hi", "score": 7}'))]
    )
    backend.parse(model="m", system="base system", user="u", output_type=Reply)
    cmd = run.calls[0]["cmd"]
    sent_system = cmd[cmd.index("--system-prompt") + 1]
    assert sent_system.startswith("base system")
    assert json.dumps(Reply.model_json_schema()) in sent_system


def test_claude_code_retries_once_on_invalid_json(monkeypatch):
    backend, run = _backend_with(monkeypatch, [
        _proc(_envelope("sorry, here is prose not JSON")),
        _proc(_envelope('{"greeting": "hi", "score": 7}')),
    ])
    out = backend.parse(model="m", system="s", user="original ask", output_type=Reply)
    assert out == Reply(greeting="hi", score=7)
    assert len(run.calls) == 2
    retry_stdin = run.calls[1]["input"]
    assert "original ask" in retry_stdin
    assert "Your previous reply was not valid" in retry_stdin


def test_claude_code_raises_after_failed_retry(monkeypatch):
    backend, run = _backend_with(monkeypatch, [
        _proc(_envelope("not json")),
        _proc(_envelope("still not json")),
    ])
    with pytest.raises(RuntimeError, match="schema validation"):
        backend.parse(model="m", system="s", user="u", output_type=Reply)
    assert len(run.calls) == 2


def test_claude_code_error_envelope_raises(monkeypatch):
    backend, _ = _backend_with(
        monkeypatch,
        [_proc(_envelope("rate limited", subtype="error_during_execution", is_error=True))],
    )
    with pytest.raises(RuntimeError, match="error_during_execution"):
        backend.parse(model="m", system="s", user="u", output_type=Reply)


def test_claude_code_nonzero_exit_includes_stderr(monkeypatch):
    backend, _ = _backend_with(
        monkeypatch, [_proc("", returncode=1, stderr="fatal: not logged in")]
    )
    with pytest.raises(RuntimeError) as excinfo:
        backend.parse(model="m", system="s", user="u", output_type=Reply)
    assert "not logged in" in str(excinfo.value)


def test_claude_code_unparseable_envelope_raises(monkeypatch):
    backend, _ = _backend_with(monkeypatch, [_proc("garbage, not a JSON envelope")])
    with pytest.raises(RuntimeError, match="envelope"):
        backend.parse(model="m", system="s", user="u", output_type=Reply)


def test_claude_code_timeout_raises(monkeypatch):
    backend, _ = _backend_with(
        monkeypatch, [subprocess.TimeoutExpired(cmd=["claude"], timeout=600)]
    )
    with pytest.raises(RuntimeError, match="timed out"):
        backend.parse(model="m", system="s", user="u", output_type=Reply)


def test_claude_code_scrubs_anthropic_env_vars(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok-should-not-leak")
    monkeypatch.setenv("SOME_OTHER_VAR", "kept")
    backend, run = _backend_with(
        monkeypatch, [_proc(_envelope('{"greeting": "hi", "score": 7}'))]
    )
    backend.parse(model="m", system="s", user="u", output_type=Reply)
    env = run.calls[0]["env"]
    assert "ANTHROPIC_API_KEY" not in env
    assert "ANTHROPIC_AUTH_TOKEN" not in env
    assert env["SOME_OTHER_VAR"] == "kept"


# --- get_backend selection ---------------------------------------------------

def _cfg(backend_choice):
    return Config.model_validate({"models": {"backend": backend_choice}})


def test_get_backend_explicit_api_without_credentials(monkeypatch):
    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", lambda: BareClient())
    with pytest.raises(CredentialsError):
        get_backend(_cfg("api"))


def test_get_backend_explicit_api_with_credentials(monkeypatch):
    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", lambda: KeyedClient())
    backend = get_backend(_cfg("api"))
    assert isinstance(backend, AnthropicBackend)


def test_get_backend_explicit_claude_code_without_binary(monkeypatch):
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    with pytest.raises(CredentialsError, match="Claude Code CLI not found"):
        get_backend(_cfg("claude-code"))


def test_get_backend_explicit_claude_code_with_binary(monkeypatch, rd_home):
    monkeypatch.setattr(llm.shutil, "which", lambda name: "/fake/claude")
    llm.grant_consent()
    backend = get_backend(_cfg("claude-code"))
    assert isinstance(backend, ClaudeCodeBackend)
    assert backend.binary == "/fake/claude"
    # get_backend threads the shared usage log and the project name through
    assert backend.usage_log == rd_home / "usage.jsonl"
    assert backend.project == "My project"  # ProjectConfig default


def test_get_backend_auto_prefers_api_when_key_set(monkeypatch):
    import anthropic

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(anthropic, "Anthropic", lambda: KeyedClient())
    assert isinstance(get_backend(_cfg("auto")), AnthropicBackend)


def test_get_backend_auto_uses_ant_profile_credentials(monkeypatch):
    # No env vars and no claude binary: an `ant auth login` profile alone
    # must still route auto to the api backend.
    import anthropic

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(anthropic, "Anthropic", lambda: ProfileCredsClient())
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    assert isinstance(get_backend(_cfg("auto")), AnthropicBackend)


def test_get_backend_auto_falls_back_to_claude_code(monkeypatch):
    import anthropic

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(anthropic, "Anthropic", lambda: BareClient())
    monkeypatch.setattr(llm.shutil, "which", lambda name: "/fake/claude")
    llm.grant_consent()
    backend = get_backend(_cfg("auto"))
    assert isinstance(backend, ClaudeCodeBackend)
    assert backend.binary == "/fake/claude"


def test_get_backend_auto_with_nothing_names_both_remedies(monkeypatch):
    import anthropic

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(anthropic, "Anthropic", lambda: BareClient())
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    with pytest.raises(CredentialsError) as excinfo:
        get_backend(_cfg("auto"))
    msg = str(excinfo.value)
    assert "ANTHROPIC_API_KEY" in msg
    assert "Claude Code" in msg


def test_would_use_claude_code_selection(monkeypatch):
    import anthropic

    assert llm.would_use_claude_code(_cfg("api")) is False
    assert llm.would_use_claude_code(_cfg("claude-code")) is True
    # auto: the API wins when credentials resolve, else the CLI when installed
    monkeypatch.setattr(anthropic, "Anthropic", lambda: KeyedClient())
    assert llm.would_use_claude_code(_cfg("auto")) is False
    monkeypatch.setattr(anthropic, "Anthropic", lambda: BareClient())
    monkeypatch.setattr(llm.shutil, "which", lambda name: "/fake/claude")
    assert llm.would_use_claude_code(_cfg("auto")) is True
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    assert llm.would_use_claude_code(_cfg("auto")) is False
    # a pure predicate: no prompt happened, no consent was written
    assert llm.has_consent() is False


# --- consent gate --------------------------------------------------------------


def test_consent_file_lifecycle(rd_home):
    assert llm.has_consent() is False
    assert llm.consent_granted_at() is None
    granted = llm.grant_consent()
    assert llm.has_consent() is True
    assert llm.consent_granted_at() == granted
    data = json.loads((rd_home / "consent.json").read_text(encoding="utf-8"))
    assert data == {"granted_at": granted}
    datetime.fromisoformat(granted)  # stored as a parseable ISO timestamp


def test_consent_corrupt_file_reads_as_absent(rd_home):
    rd_home.mkdir(parents=True)
    (rd_home / "consent.json").write_text("{not json", encoding="utf-8")
    assert llm.has_consent() is False
    assert llm.consent_granted_at() is None


def test_get_backend_claude_code_tty_yes_grants_and_proceeds(
    monkeypatch, rd_home, capsys
):
    monkeypatch.setattr(llm.shutil, "which", lambda name: "/fake/claude")
    _tty_stdin(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    backend = get_backend(_cfg("claude-code"))
    assert isinstance(backend, ClaudeCodeBackend)
    assert llm.has_consent() is True
    out = capsys.readouterr().out
    assert "Claude Code login" in out
    assert "5-hour" in out
    assert "usage.jsonl" in out


def test_get_backend_claude_code_tty_no_refuses(monkeypatch, rd_home):
    monkeypatch.setattr(llm.shutil, "which", lambda name: "/fake/claude")
    _tty_stdin(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    with pytest.raises(CredentialsError):
        get_backend(_cfg("claude-code"))
    assert llm.has_consent() is False
    assert not (rd_home / "consent.json").exists()


def test_get_backend_claude_code_non_tty_names_three_remedies(monkeypatch, rd_home):
    monkeypatch.setattr(llm.shutil, "which", lambda name: "/fake/claude")
    _tty_stdin(monkeypatch, tty=False)
    monkeypatch.setattr(
        "builtins.input", lambda prompt="": pytest.fail("must not prompt without a TTY")
    )
    with pytest.raises(CredentialsError) as excinfo:
        get_backend(_cfg("claude-code"))
    msg = str(excinfo.value)
    assert "research-digest consent" in msg
    assert "web UI" in msg
    assert "models.backend: api" in msg


def test_get_backend_auto_fallback_also_requires_consent(monkeypatch, rd_home):
    import anthropic

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(anthropic, "Anthropic", lambda: BareClient())
    monkeypatch.setattr(llm.shutil, "which", lambda name: "/fake/claude")
    _tty_stdin(monkeypatch, tty=False)
    with pytest.raises(CredentialsError, match="[Cc]onsent"):
        get_backend(_cfg("auto"))


def test_get_backend_granted_consent_never_prompts(monkeypatch, rd_home):
    monkeypatch.setattr(llm.shutil, "which", lambda name: "/fake/claude")
    llm.grant_consent()
    monkeypatch.setattr(
        "builtins.input", lambda prompt="": pytest.fail("must not prompt again")
    )
    assert isinstance(get_backend(_cfg("claude-code")), ClaudeCodeBackend)


def test_get_backend_api_never_needs_consent(monkeypatch, rd_home):
    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", lambda: KeyedClient())
    _tty_stdin(monkeypatch, tty=False)
    assert isinstance(get_backend(_cfg("api")), AnthropicBackend)
    assert llm.has_consent() is False


def test_get_backend_missing_binary_error_wins_over_consent(monkeypatch, rd_home):
    # No consent AND no binary: the user gets the actionable install error,
    # not a consent prompt for a backend that cannot run.
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    _tty_stdin(monkeypatch, tty=False)
    with pytest.raises(CredentialsError, match="Claude Code CLI not found"):
        get_backend(_cfg("claude-code"))


# --- usage metering -------------------------------------------------------------


def _read_usage(path):
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]


def test_usage_log_line_per_successful_call(monkeypatch, tmp_path):
    log = tmp_path / "usage.jsonl"
    envelope = _envelope(
        '{"greeting": "hi", "score": 7}',
        usage={
            "input_tokens": 11,
            "output_tokens": 22,
            "cache_creation_input_tokens": 33,
            "cache_read_input_tokens": 44,
        },
        cost=0.125,
    )
    monkeypatch.setattr(llm.subprocess, "run", FakeRun([_proc(envelope)]))
    backend = ClaudeCodeBackend(binary="/fake/claude", usage_log=log, project="proj-a")
    backend.parse(model="claude-haiku-4-5", system="s", user="u", output_type=Reply)
    entries = _read_usage(log)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["project"] == "proj-a"
    assert entry["model"] == "claude-haiku-4-5"
    assert entry["input_tokens"] == 11
    assert entry["output_tokens"] == 22
    assert entry["cache_creation_input_tokens"] == 33
    assert entry["cache_read_input_tokens"] == 44
    assert entry["cost_usd"] == 0.125
    assert datetime.fromisoformat(entry["ts"]).tzinfo is not None  # aware UTC


def test_usage_log_records_each_cli_invocation_on_retry(monkeypatch, tmp_path):
    log = tmp_path / "usage.jsonl"
    monkeypatch.setattr(llm.subprocess, "run", FakeRun([
        _proc(_envelope("prose, not JSON", cost=0.25)),
        _proc(_envelope('{"greeting": "hi", "score": 7}', cost=0.5)),
    ]))
    backend = ClaudeCodeBackend(binary="/fake/claude", usage_log=log, project="p")
    out = backend.parse(model="m", system="s", user="u", output_type=Reply)
    assert out == Reply(greeting="hi", score=7)
    # both CLI invocations consumed quota, so both are logged
    assert [e["cost_usd"] for e in _read_usage(log)] == [0.25, 0.5]


def test_usage_log_missing_envelope_fields_default_to_zero(monkeypatch, tmp_path):
    log = tmp_path / "usage.jsonl"
    envelope = _envelope('{"greeting": "hi", "score": 7}', usage=None, cost=None)
    monkeypatch.setattr(llm.subprocess, "run", FakeRun([_proc(envelope)]))
    backend = ClaudeCodeBackend(binary="/fake/claude", usage_log=log, project="p")
    backend.parse(model="m", system="s", user="u", output_type=Reply)
    entry = _read_usage(log)[0]
    assert entry["input_tokens"] == 0
    assert entry["output_tokens"] == 0
    assert entry["cache_creation_input_tokens"] == 0
    assert entry["cache_read_input_tokens"] == 0
    assert entry["cost_usd"] == 0


def test_usage_log_skips_failed_invocations(monkeypatch, tmp_path):
    log = tmp_path / "usage.jsonl"
    monkeypatch.setattr(llm.subprocess, "run", FakeRun([
        _proc(_envelope("boom", subtype="error_during_execution", is_error=True)),
    ]))
    backend = ClaudeCodeBackend(binary="/fake/claude", usage_log=log, project="p")
    with pytest.raises(RuntimeError):
        backend.parse(model="m", system="s", user="u", output_type=Reply)
    assert not log.exists()


def test_usage_log_failure_never_breaks_the_call(monkeypatch, tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where a directory is needed", encoding="utf-8")
    log = blocker / "usage.jsonl"  # parent is a file: every append must fail
    monkeypatch.setattr(
        llm.subprocess, "run", FakeRun([_proc(_envelope('{"greeting": "hi", "score": 7}'))])
    )
    backend = ClaudeCodeBackend(binary="/fake/claude", usage_log=log, project="p")
    out = backend.parse(model="m", system="s", user="u", output_type=Reply)
    assert out == Reply(greeting="hi", score=7)
