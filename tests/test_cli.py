import json
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

import research_digest.cli as cli
from research_digest.memory import Memory
from research_digest.models import ComponentArea, ProfileDraft, ProjectProfile, RepoSignals
from research_digest.profiler import load_cached_profile, save_profile


def test_init_creates_config_and_refuses_overwrite(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init"]) == 0
    assert (tmp_path / "config.yaml").exists()
    assert "research-digest run" in capsys.readouterr().out
    assert cli.main(["init"]) == 1


def test_init_template_is_valid_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli.main(["init"])
    from research_digest.config import load_config

    cfg = load_config(tmp_path / "config.yaml")
    assert cfg.models.analysis == "claude-opus-5-5"
    assert cfg.arxiv.categories  # non-empty
    assert cfg.arxiv.lookback_days == 4
    assert cfg.arxiv.max_results == 500


def test_rate_records_feedback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    assert cli.main(["rate", "2507.00001", "up", "--note", "great"]) == 0
    mem = Memory.load(".digest_state")
    assert mem.data["ratings"][0]["arxiv_id"] == "2507.00001"
    assert mem.data["ratings"][0]["rating"] == "up"


def test_rate_accepts_adopted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    assert cli.main(["rate", "2507.00001", "adopted", "--note", "shipped it"]) == 0
    mem = Memory.load(".digest_state")
    assert mem.data["ratings"][0]["rating"] == "adopted"
    assert mem.data["ratings"][0]["note"] == "shipped it"


def test_rate_rejects_unknown_verdict(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    with pytest.raises(SystemExit):
        cli.main(["rate", "2507.00001", "banana"])
    assert "invalid choice" in capsys.readouterr().err


def test_run_dispatches_to_pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    calls = {}

    def fake_run_pipeline(config, *, refresh_profile, dry_run):
        calls["dry_run"] = dry_run
        calls["refresh_profile"] = refresh_profile
        return None

    monkeypatch.setattr(cli, "run_pipeline", fake_run_pipeline)
    assert cli.main(["run", "--dry-run", "--refresh-profile"]) == 0
    assert calls == {"dry_run": True, "refresh_profile": True}


def test_missing_config_is_friendly_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["run"]) == 1
    assert "init" in capsys.readouterr().err


def test_history_lists_digests(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    d = tmp_path / "digests"
    d.mkdir()
    (d / "2026-07-05.md").write_text("x")
    assert cli.main(["history"]) == 0
    out = capsys.readouterr().out
    assert "2026-07-05.md" in out
    assert "Adopted papers:" not in out  # section absent when nothing adopted


def test_history_shows_adopted_section(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    assert cli.main(["rate", "2507.00001", "adopted", "--note", "in prod"]) == 0
    capsys.readouterr()
    assert cli.main(["history"]) == 0
    out = capsys.readouterr().out
    assert "Adopted papers:" in out
    assert "2507.00001" in out
    assert "in prod" in out


def test_schedule_prints_cron_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    assert cli.main(["schedule"]) == 0
    out = capsys.readouterr().out
    assert "30 7 * * *" in out
    assert "launchagent" in out.lower() or "launchd" in out.lower()


def test_config_accepted_before_and_after_subcommand(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "elsewhere.yaml"
    cfg.write_text("project:\n  name: x\n")
    assert cli.main(["history", "--config", str(cfg)]) == 0
    assert cli.main(["--config", str(cfg), "history"]) == 0
    # no config.yaml in cwd: without --config both would have failed
    assert cli.main(["history"]) == 1


def test_schedule_embeds_config_path_and_mkdir(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "custom.yaml"
    cfg.write_text("project:\n  name: x\n")
    assert cli.main(["schedule", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    cwd = Path.cwd()
    config_path = cfg.resolve()
    log_dir = cwd / ".digest_state"
    # cron line: creates the log dir and pins the config used at schedule time
    assert f'mkdir -p "{log_dir}"' in out
    assert f'--config "{config_path}"' in out
    assert f'"{log_dir}/cron.log"' in out
    # launchd plist: same config and resolved log path
    assert f"<string>--config</string><string>{config_path}</string>" in out
    assert f"<string>{log_dir}/launchd.log</string>" in out


def _plist_root(out):
    """Parse the plist portion of the schedule output; fails if invalid XML."""
    plist = out[out.index("<?xml"):]
    return ET.fromstring(plist.encode())  # bytes: str + encoding decl is rejected


def test_schedule_embeds_claude_dir_in_path(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    fake_dir = tmp_path / "fakebin"

    def fake_which(name):
        return str(fake_dir / "claude") if name == "claude" else None

    monkeypatch.setattr(cli.shutil, "which", fake_which)
    assert cli.main(["schedule"]) == 0
    out = capsys.readouterr().out
    path_value = f"{fake_dir}:/usr/bin:/bin"
    # cron: inline PATH assignment right before the command
    assert f'PATH="{path_value}" ' in out
    # launchd: EnvironmentVariables dict with the same PATH, still valid XML
    assert "<key>EnvironmentVariables</key>" in out
    assert f"<key>PATH</key><string>{path_value}</string>" in out
    _plist_root(out)


def test_schedule_without_claude_binary_omits_path(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    assert cli.main(["schedule"]) == 0
    out = capsys.readouterr().out
    assert "PATH=" not in out
    assert "EnvironmentVariables" not in out
    assert "30 7 * * * mkdir -p" in out  # cron line intact
    _plist_root(out)  # plist stays valid XML


def test_schedule_absolute_state_dir_not_doubled(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "abs_state"
    (tmp_path / "config.yaml").write_text(f'state_dir: "{state}"\n')
    assert cli.main(["schedule"]) == 0
    out = capsys.readouterr().out
    assert f'"{state}/cron.log"' in out
    assert f"{Path.cwd()}/{state}" not in out  # no cwd-prefixed doubling


def test_malformed_yaml_is_friendly_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project: [unclosed\n")
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    assert "Config error" in err
    assert "Traceback" not in err


def test_unknown_config_key_is_friendly_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("projeect:\n  name: x\n")
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    assert "projeect" in err
    assert "Traceback" not in err


def test_network_error_is_friendly(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")

    def fake_run_pipeline(config, *, refresh_profile, dry_run):
        raise requests.ConnectionError("dns lookup failed")

    monkeypatch.setattr(cli, "run_pipeline", fake_run_pipeline)
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    assert "Network error talking to arXiv/GitHub" in err
    assert "Traceback" not in err


DRAFT = ProfileDraft(
    summary="fresh rebuild",
    mission="ship the arm",
    progress="halfway there",
    keywords=["action chunking"],
)


def _write_profile(state_dir, generated_at):
    profile = ProjectProfile(
        **ProfileDraft(
            summary="cached", mission="cached mission", progress="cached progress"
        ).model_dump(),
        generated_at=generated_at,
        sources=["x"],
    )
    save_profile(profile, state_dir)
    return profile


def test_profile_rebuilds_stale_cache(tmp_path, monkeypatch, capsys, fake_backend_factory):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    stale = _write_profile(
        ".digest_state", datetime.now(timezone.utc) - timedelta(hours=48)
    )
    monkeypatch.setattr(cli.llm, "get_backend", lambda config: fake_backend_factory([DRAFT]))
    monkeypatch.setattr(
        cli, "read_repos",
        lambda repos, token, pull=False, token_for=None: [RepoSignals(name="o/r", source="s")],
    )
    assert cli.main(["profile"]) == 0
    assert "fresh rebuild" in capsys.readouterr().out
    rebuilt = load_cached_profile(".digest_state")
    assert rebuilt.generated_at > stale.generated_at


def test_profile_uses_fresh_cache_without_backend(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    _write_profile(".digest_state", datetime.now(timezone.utc))

    def no_backend(config):
        raise AssertionError("fresh cache must not create a backend")

    monkeypatch.setattr(cli.llm, "get_backend", no_backend)
    assert cli.main(["profile"]) == 0
    assert "cached" in capsys.readouterr().out


def test_profile_output_shows_roadmap_sections(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    profile = ProjectProfile(
        summary="ACT on a 6-DoF arm",
        mission="Assembly-line manipulation with VLA policies",
        progress="Policy training works; sim-to-real not started",
        current_focus=["chunk stability"],
        pain_points=["slow sampling"],
        components=[
            ComponentArea(
                name="sim-to-real", status="not-started",
                needs="domain randomization recipes",
            )
        ],
        next_steps=["stand up a sim-to-real pipeline"],
        stack=["PyTorch"],
        keywords=["action chunking"],
        cross_domain_hints=["consistency models"],
        generated_at=datetime.now(timezone.utc),
        sources=["x"],
    )
    save_profile(profile, ".digest_state")
    monkeypatch.setattr(
        cli.llm, "get_backend",
        lambda config: pytest.fail("fresh cache must not create a backend"),
    )
    assert cli.main(["profile"]) == 0
    out = capsys.readouterr().out
    assert "Mission: Assembly-line manipulation with VLA policies" in out
    assert "Progress: Policy training works; sim-to-real not started" in out
    assert "Components:" in out
    assert "sim-to-real [not-started]: domain randomization recipes" in out
    assert "Next steps:" in out
    assert "stand up a sim-to-real pipeline" in out
    # existing sections still follow
    assert "Summary: ACT on a 6-DoF arm" in out
    assert "Current focus:" in out
    assert "Pain points:" in out
    assert "Stack: PyTorch" in out


def test_missing_credentials_is_friendly_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    from research_digest.llm import CredentialsError

    def fake_get_backend(config):
        raise CredentialsError("No Anthropic credentials found. Export ANTHROPIC_API_KEY.")

    monkeypatch.setattr(cli.llm, "get_backend", fake_get_backend)
    assert cli.main(["profile", "--refresh"]) == 1
    err = capsys.readouterr().err
    assert "ANTHROPIC_API_KEY" in err
    assert "Traceback" not in err


def test_backend_runtime_error_is_friendly(tmp_path, monkeypatch, capsys):
    # e.g. the Claude Code CLI failing mid-run must not dump a traceback.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")

    def fake_run_pipeline(config, *, refresh_profile, dry_run):
        raise RuntimeError("Claude Code CLI exited with code 1: not logged in")

    monkeypatch.setattr(cli, "run_pipeline", fake_run_pipeline)
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    assert "Claude Code CLI exited" in err
    assert "Traceback" not in err


# --- consent command ------------------------------------------------------------


@pytest.fixture
def rd_home(tmp_path, monkeypatch):
    home = tmp_path / "rd-home"
    monkeypatch.setenv("RESEARCH_DIGEST_HOME", str(home))
    return home


def test_consent_yes_grants_directly(tmp_path, monkeypatch, capsys, rd_home):
    monkeypatch.chdir(tmp_path)  # no config.yaml needed for `consent`
    assert cli.main(["consent", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "Claude Code login" in out  # explanation is printed even with --yes
    assert "Consent granted." in out
    data = json.loads((rd_home / "consent.json").read_text(encoding="utf-8"))
    assert datetime.fromisoformat(data["granted_at"])  # valid ISO timestamp


def test_consent_reports_existing_grant(tmp_path, monkeypatch, capsys, rd_home):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["consent", "--yes"]) == 0
    granted_at = json.loads(
        (rd_home / "consent.json").read_text(encoding="utf-8")
    )["granted_at"]
    capsys.readouterr()
    assert cli.main(["consent"]) == 0
    out = capsys.readouterr().out
    assert "already granted" in out.lower()
    assert granted_at in out


def test_consent_non_tty_without_yes_fails_with_hint(
    tmp_path, monkeypatch, capsys, rd_home
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: False))
    assert cli.main(["consent"]) == 1
    captured = capsys.readouterr()
    assert "--yes" in captured.err
    assert not (rd_home / "consent.json").exists()


def test_consent_tty_prompt_no_then_yes(tmp_path, monkeypatch, capsys, rd_home):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    assert cli.main(["consent"]) == 1
    assert "not granted" in capsys.readouterr().out.lower()
    assert not (rd_home / "consent.json").exists()
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    assert cli.main(["consent"]) == 0
    assert (rd_home / "consent.json").exists()
