"""LLM backends: the Anthropic SDK (API key) or the Claude Code CLI (subscription)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Optional, Type, TypeVar, Union

import anthropic
import pydantic
from pydantic import BaseModel

from .config import Config

T = TypeVar("T", bound=BaseModel)

ADAPTIVE_THINKING = {"type": "adaptive"}

CLI_TIMEOUT_SECONDS = 600

_JSON_ONLY_INSTRUCTION = (
    "\n\nRespond with ONLY a single JSON object that validates against this "
    "JSON Schema — no prose, no markdown fences:\n"
)


class CredentialsError(RuntimeError):
    """Raised when no usable LLM backend/credentials can be resolved."""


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

    def __init__(self, binary: Optional[str] = None):
        self.binary = binary or shutil.which("claude")
        if not self.binary:
            raise CredentialsError(
                "Claude Code CLI not found — install it and run `claude` once "
                "to log in, or set models.backend: api"
            )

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
        return envelope.get("result", "")


def get_backend(config: Config) -> Union[AnthropicBackend, ClaudeCodeBackend]:
    """Resolve the configured LLM backend, failing fast with a friendly error."""
    choice = config.models.backend
    if choice == "api":
        return AnthropicBackend(_api_client())
    if choice == "claude-code":
        return ClaudeCodeBackend()
    # "auto": prefer the API when any credential source resolves (env vars or
    # an `ant auth login` profile — the same preflight the explicit "api"
    # branch runs), else fall back to the Claude Code CLI.
    try:
        return AnthropicBackend(_api_client())
    except CredentialsError:
        pass
    if shutil.which("claude"):
        return ClaudeCodeBackend()
    raise CredentialsError(
        "No LLM backend available. Either export ANTHROPIC_API_KEY (or "
        "ANTHROPIC_AUTH_TOKEN) to use the API, or install the Claude Code CLI "
        "and run `claude` once to log in to your subscription."
    )
