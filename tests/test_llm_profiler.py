import json
from datetime import datetime, timedelta, timezone

import pytest

from research_digest.config import Config
from research_digest.llm import ADAPTIVE_THINKING, parse_structured
from research_digest.models import ProfileDraft, ProjectProfile, RepoSignals
from research_digest.profiler import (
    build_profile,
    get_profile,
    load_cached_profile,
    save_profile,
    signals_block,
)

DRAFT = ProfileDraft(
    summary="ACT imitation learning on a 6-DoF arm.",
    current_focus=["chunk stability"],
    pain_points=["slow sampling in act_head.py"],
    stack=["PyTorch"],
    keywords=["action chunking"],
    cross_domain_hints=["consistency models"],
)

SIGNALS = [RepoSignals(name="o/r", source="https://github.com/o/r", readme="# Robo")]


def test_parse_structured_passes_args_and_returns_output(fake_client_factory):
    client = fake_client_factory([DRAFT])
    out = parse_structured(
        client, model="claude-opus-4-8", system="sys", user="hello",
        output_type=ProfileDraft, thinking=ADAPTIVE_THINKING,
    )
    assert out is DRAFT
    call = client.messages.calls[0]
    assert call["model"] == "claude-opus-4-8"
    assert call["system"] == "sys"
    assert call["thinking"] == {"type": "adaptive"}
    assert call["output_format"] is ProfileDraft
    assert call["messages"] == [{"role": "user", "content": "hello"}]


def test_parse_structured_raises_on_none(fake_client_factory):
    client = fake_client_factory([None])
    with pytest.raises(RuntimeError):
        parse_structured(
            client, model="m", system="s", user="u", output_type=ProfileDraft
        )


def test_parse_structured_wraps_validation_error(fake_client_factory):
    # The SDK raises pydantic.ValidationError when max_tokens truncates the
    # structured output; parse_structured must surface a friendly RuntimeError.
    import pydantic

    try:
        ProfileDraft.model_validate({})  # missing required 'summary'
    except pydantic.ValidationError as exc:
        validation_error = exc
    client = fake_client_factory([validation_error])
    with pytest.raises(RuntimeError) as excinfo:
        parse_structured(
            client, model="m", system="s", user="u", output_type=ProfileDraft
        )
    assert "schema validation" in str(excinfo.value)
    assert "max_tokens" in str(excinfo.value)


def test_signals_block_renders_prs_and_docs():
    block = signals_block([RepoSignals(
        name="o/r",
        source="s",
        recent_commits=["abc1234 2026-07-01 fix sampler"],
        pull_requests=["#7 Faster sampler — vectorize the loop"],
        docs={"DESIGN.md": "chunking design notes"},
    )])
    assert "Open pull requests" in block
    assert "#7 Faster sampler" in block
    assert "DESIGN.md" in block
    assert "chunking design notes" in block


def test_signals_block_omits_empty_prs():
    block = signals_block([RepoSignals(name="o/r", source="s")])
    assert "Open pull requests" not in block


def test_build_profile(fake_client_factory):
    client = fake_client_factory([DRAFT])
    cfg = Config.model_validate({"project": {"name": "robo", "description": "arm"}})
    profile = build_profile(client, cfg, SIGNALS)
    assert isinstance(profile, ProjectProfile)
    assert profile.summary == DRAFT.summary
    assert profile.sources == ["https://github.com/o/r"]
    assert profile.generated_at.tzinfo is not None
    user_msg = client.messages.calls[0]["messages"][0]["content"]
    assert "# Robo" in user_msg
    assert "arm" in user_msg


def test_profile_cache_roundtrip(tmp_path):
    profile = ProjectProfile(
        **DRAFT.model_dump(),
        generated_at=datetime.now(timezone.utc),
        sources=["x"],
    )
    save_profile(profile, tmp_path)
    loaded = load_cached_profile(tmp_path)
    assert loaded == profile
    assert load_cached_profile(tmp_path / "missing") is None


def test_get_profile_uses_fresh_cache(tmp_path, fake_client_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path)})
    profile = ProjectProfile(
        **DRAFT.model_dump(), generated_at=datetime.now(timezone.utc), sources=["x"]
    )
    save_profile(profile, tmp_path)
    client = fake_client_factory([])  # any LLM call would fail

    def loader():
        raise AssertionError("loader should not be called for fresh cache")

    got = get_profile(client, cfg, loader)
    assert got == profile


def test_get_profile_rebuilds_stale_cache(tmp_path, fake_client_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path)})
    old = ProjectProfile(
        **DRAFT.model_dump(),
        generated_at=datetime.now(timezone.utc) - timedelta(hours=48),
        sources=["x"],
    )
    save_profile(old, tmp_path)
    client = fake_client_factory([DRAFT])
    calls = []

    def loader():
        calls.append(1)
        return SIGNALS

    got = get_profile(client, cfg, loader)
    assert calls == [1]
    assert got.generated_at > old.generated_at
    # rebuilt profile is persisted
    assert load_cached_profile(tmp_path).generated_at == got.generated_at


def test_get_profile_cache_hit_with_same_repos(tmp_path, fake_client_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path), "repos": ["b", "a"]})
    profile = ProjectProfile(
        **DRAFT.model_dump(), generated_at=datetime.now(timezone.utc),
        sources=["x"], repos=["a", "b"],  # order must not matter
    )
    save_profile(profile, tmp_path)
    client = fake_client_factory([])

    def loader():
        raise AssertionError("loader should not be called for a matching cache")

    assert get_profile(client, cfg, loader) == profile


def test_get_profile_rebuilds_when_repo_list_changes(tmp_path, fake_client_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path), "repos": ["a"]})
    profile = ProjectProfile(
        **DRAFT.model_dump(), generated_at=datetime.now(timezone.utc),
        sources=["x"], repos=["a", "removed"],
    )
    save_profile(profile, tmp_path)
    client = fake_client_factory([DRAFT])
    calls = []

    def loader():
        calls.append(1)
        return SIGNALS

    got = get_profile(client, cfg, loader)
    assert calls == [1]
    assert got.repos == ["a"]
    assert load_cached_profile(tmp_path).repos == ["a"]


def _write_legacy_profile(state_dir):
    # A cache written before ProjectProfile grew the repos field.
    profile = ProjectProfile(
        **DRAFT.model_dump(), generated_at=datetime.now(timezone.utc), sources=["x"]
    )
    data = json.loads(profile.model_dump_json())
    del data["repos"]
    path = state_dir / "profile.json"
    path.write_text(json.dumps(data))


def test_legacy_cache_is_stale_when_repos_configured(tmp_path, fake_client_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path), "repos": ["a"]})
    _write_legacy_profile(tmp_path)
    client = fake_client_factory([DRAFT])
    got = get_profile(client, cfg, lambda: SIGNALS)
    assert got.repos == ["a"]  # rebuilt, not the legacy cache


def test_legacy_cache_still_used_when_no_repos_configured(tmp_path, fake_client_factory):
    cfg = Config.model_validate({"state_dir": str(tmp_path)})  # seed-description-only
    _write_legacy_profile(tmp_path)
    client = fake_client_factory([])  # any LLM call would fail

    def loader():
        raise AssertionError("loader should not be called for a matching cache")

    got = get_profile(client, cfg, loader)
    assert got.summary == DRAFT.summary
    assert got.repos == []


def test_get_client_raises_friendly_error_without_credentials(monkeypatch):
    import anthropic

    from research_digest import llm

    class BareClient:
        api_key = None
        auth_token = None
        credentials = None

    monkeypatch.setattr(anthropic, "Anthropic", lambda: BareClient())
    with pytest.raises(llm.CredentialsError):
        llm.get_client()
