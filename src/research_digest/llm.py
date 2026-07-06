"""LLM backends: the Anthropic SDK (API key) or the Claude Code CLI (subscription)."""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Type, TypeVar, Union

import anthropic
import pydantic
from pydantic import BaseModel

from .config import Config

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

ADAPTIVE_THINKING = {"type": "adaptive"}

CLI_TIMEOUT_SECONDS = 600

_JSON_ONLY_INSTRUCTION = (
    "\n\nRespond with ONLY a single JSON object that validates against this "
    "JSON Schema — no prose, no markdown fences:\n"
)


class CredentialsError(RuntimeError):
    """Raised when no usable LLM backend/credentials can be resolved."""


def digest_home() -> Path:
    """Cross-project home for shared state (consent, usage log, projects registry).

    RESEARCH_DIGEST_HOME overrides the ~/.research-digest default (tests point
    it at a tmp dir).
    """
    override = os.environ.get("RESEARCH_DIGEST_HOME")
    return Path(override).expanduser() if override else Path.home() / ".research-digest"


# --- subscription consent ---------------------------------------------------

CONSENT_EXPLANATION = (
    "research-digest wants to run its LLM calls through your Claude Code login\n"
    "(headless `claude -p`). That usage counts against your Claude Pro/Max\n"
    "plan's rolling 5-hour window, exactly like interactive Claude Code. This\n"
    "is asked once; the tool meters its calls in ~/.research-digest/usage.jsonl."
)

CONSENT_PROMPT = "Use your Claude subscription for this tool? [y/N] "

_CONSENT_REQUIRED = (
    "Consent to use your Claude subscription is required before research-digest "
    "runs on your Claude Code login. Either run `research-digest consent`, grant "
    "it in the web UI, or set models.backend: api in config.yaml and use an "
    "ANTHROPIC_API_KEY instead."
)


def consent_path() -> Path:
    return digest_home() / "consent.json"


def consent_granted_at() -> Optional[str]:
    """ISO timestamp of the recorded consent, or None when absent/corrupt."""
    path = consent_path()
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    granted = data.get("granted_at") if isinstance(data, dict) else None
    return granted if isinstance(granted, str) else None


def has_consent() -> bool:
    return consent_granted_at() is not None


def grant_consent() -> str:
    """Record the one-time consent; returns the stored ISO timestamp."""
    now = datetime.now(timezone.utc).isoformat()
    path = consent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"granted_at": now}, indent=2), encoding="utf-8")
    return now


def prompt_for_consent() -> bool:
    """Print the explanation and ask on stdin; True means granted (and recorded)."""
    print(CONSENT_EXPLANATION)
    answer = input(CONSENT_PROMPT)
    if answer.strip().lower() in ("y", "yes"):
        grant_consent()
        return True
    return False


def _ensure_consent() -> None:
    """One-time consent gate, hit whenever the Claude Code backend is resolved."""
    if has_consent():
        return
    if sys.stdin.isatty() and prompt_for_consent():
        return
    raise CredentialsError(_CONSENT_REQUIRED)


def _api_client() -> anthropic.Anthropic:
    # Resolves credentials from ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN,
    # or an `ant auth login` profile. Failing here (instead of deep inside the
    # first request) lets the CLI print a friendly message.
    client = anthropic.Anthropic()
    if not any(
        getattr(client, attr, None) for attr in ("api_key", "auth_token", "credentials")
    ):
        raise CredentialsError(
            "No Anthropic credentials found. Export ANTHROPIC_API_KEY (or "
            "ANTHROPIC_AUTH_TOKEN, or log in with `ant auth login`), then retry."
        )
    return client


class AnthropicBackend:
    """Structured calls through the Anthropic SDK (API key / auth token)."""

    def __init__(self, client: anthropic.Anthropic):
        self.client = client

    def parse(
        self,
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
        try:
            response = self.client.messages.parse(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=output_type,
                **kwargs,
            )
        except pydantic.ValidationError as exc:
            raise RuntimeError(
                "Model output failed schema validation (possibly truncated by "
                f"max_tokens): {str(exc)[:200]}"
            ) from exc
        parsed = getattr(response, "parsed_output", None)
        if parsed is None:
            raise RuntimeError(
                f"Model returned no parseable output (stop_reason="
                f"{getattr(response, 'stop_reason', 'unknown')})"
            )
        return parsed


def _tail(text: Optional[str], limit: int = 240) -> str:
    """Trailing snippet of subprocess output, flattened to one line."""
    flat = " ".join((text or "").split())
    return flat[-limit:]


def _strip_fences(text: str) -> str:
    """Strip optional leading/trailing markdown fences (with a language tag)."""
    text = text.strip()
    if text.startswith("```"):
        newline = text.find("\n")
        text = text[newline + 1 :] if newline != -1 else ""
        text = text.rstrip()
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()


class ClaudeCodeBackend:
    """Structured calls through the Claude Code CLI (subscription login)."""

    def __init__(
        self,
        binary: Optional[str] = None,
        usage_log: Optional[Path] = None,
        project: Optional[str] = None,
    ):
        self.binary = binary or shutil.which("claude")
        if not self.binary:
            raise CredentialsError(
                "Claude Code CLI not found — install it and run `claude` once "
                "to log in, or set models.backend: api"
            )
        self.usage_log = usage_log
        self.project = project

    def parse(
        self,
        *,
        model: str,
        system: str,
        user: str,
        output_type: Type[T],
        thinking: Optional[dict] = None,
        max_tokens: int = 8000,
    ) -> T:
        """One structured call: returns a validated instance of output_type.

        `thinking` and `max_tokens` are accepted for signature parity with
        AnthropicBackend and ignored — the CLI manages both itself.
        """
        del thinking, max_tokens
        full_system = (
            system + _JSON_ONLY_INSTRUCTION + json.dumps(output_type.model_json_schema())
        )
        raw = self._invoke(full_system, model, user)
        try:
            return output_type.model_validate(json.loads(_strip_fences(raw)))
        except (json.JSONDecodeError, pydantic.ValidationError) as exc:
            retry_user = (
                f"{user}\n\nYour previous reply was not valid: {str(exc)[:200]}. "
                "Reply again with ONLY the JSON object."
            )
            raw = self._invoke(full_system, model, retry_user)
            try:
                return output_type.model_validate(json.loads(_strip_fences(raw)))
            except (json.JSONDecodeError, pydantic.ValidationError) as retry_exc:
                raise RuntimeError(
                    "Model output failed schema validation (after one retry): "
                    f"{str(retry_exc)[:200]}"
                ) from retry_exc

    def _invoke(self, full_system: str, model: str, user: str) -> str:
        """Run one headless CLI call; return the model's text from the envelope."""
        cmd = [
            self.binary,
            "-p",
            "--system-prompt",
            full_system,
            "--model",
            model,
            "--output-format",
            "json",
            "--tools",
            "",
            "--no-session-persistence",
        ]
        # An explicitly-chosen claude-code backend must run on the subscription
        # login — never silently on a token key inherited from the environment.
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
        }
        try:
            proc = subprocess.run(
                cmd,
                input=user,
                capture_output=True,
                text=True,
                timeout=CLI_TIMEOUT_SECONDS,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Claude Code CLI timed out after {CLI_TIMEOUT_SECONDS}s "
                f"(model {model}): {_tail(exc.stderr if isinstance(exc.stderr, str) else None)}"
            ) from exc
        if proc.returncode != 0:
            raise RuntimeError(
                f"Claude Code CLI exited with code {proc.returncode}: "
                f"{_tail(proc.stderr) or '(no stderr)'}"
            )
        try:
            envelope = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Claude Code CLI returned an unparseable JSON envelope: "
                f"{_tail(proc.stdout)} {_tail(proc.stderr)}".rstrip()
            ) from exc
        if envelope.get("is_error") or envelope.get("subtype") != "success":
            raise RuntimeError(
                f"Claude Code CLI reported an error (subtype="
                f"{envelope.get('subtype')}): "
                f"{_tail(str(envelope.get('result', ''))) or _tail(proc.stderr)}"
            )
        self._record_usage(model, envelope)
        return envelope.get("result", "")

    def _record_usage(self, model: str, envelope: dict) -> None:
        """Append one JSONL usage line per successful CLI invocation.

        Metering is best-effort bookkeeping: any failure here is debug-logged
        and never breaks the call itself.
        """
        if self.usage_log is None:
            return
        usage = envelope.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        line = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "project": self.project,
            "model": model,
            "input_tokens": usage.get("input_tokens") or 0,
            "output_tokens": usage.get("output_tokens") or 0,
            "cache_creation_input_tokens": usage.get("cache_creation_input_tokens") or 0,
            "cache_read_input_tokens": usage.get("cache_read_input_tokens") or 0,
            "cost_usd": envelope.get("total_cost_usd") or 0,
        }
        try:
            self.usage_log.parent.mkdir(parents=True, exist_ok=True)
            with self.usage_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(line) + "\n")
        except Exception:
            logger.debug("failed to append to usage log %s", self.usage_log, exc_info=True)


def _claude_code_backend(config: Config) -> ClaudeCodeBackend:
    """Construct the subscription backend behind the one-time consent gate."""
    backend = ClaudeCodeBackend(
        usage_log=digest_home() / "usage.jsonl",
        project=config.project.name,
    )
    # Consent is checked after the binary lookup so a missing CLI keeps its
    # own error and the user is never prompted for a backend that can't run.
    _ensure_consent()
    return backend


def would_use_claude_code(config: Config) -> bool:
    """Would get_backend resolve to the Claude Code CLI? No prompts, no side effects."""
    choice = config.models.backend
    if choice == "api":
        return False
    if choice == "claude-code":
        return True
    # "auto": mirrors get_backend — the API wins when credentials resolve.
    try:
        _api_client()
        return False
    except CredentialsError:
        pass
    return shutil.which("claude") is not None


def get_backend(config: Config) -> Union[AnthropicBackend, ClaudeCodeBackend]:
    """Resolve the configured LLM backend, failing fast with a friendly error."""
    choice = config.models.backend
    if choice == "api":
        return AnthropicBackend(_api_client())
    if choice == "claude-code":
        return _claude_code_backend(config)
    # "auto": prefer the API when any credential source resolves (env vars or
    # an `ant auth login` profile — the same preflight the explicit "api"
    # branch runs), else fall back to the Claude Code CLI.
    try:
        return AnthropicBackend(_api_client())
    except CredentialsError:
        pass
    if shutil.which("claude"):
        return _claude_code_backend(config)
    raise CredentialsError(
        "No LLM backend available. Either export ANTHROPIC_API_KEY (or "
        "ANTHROPIC_AUTH_TOKEN) to use the API, or install the Claude Code CLI "
        "and run `claude` once to log in to your subscription."
    )
