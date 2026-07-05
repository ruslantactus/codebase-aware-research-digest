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
