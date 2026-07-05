import research_digest.cli as cli
from research_digest.memory import Memory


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
    assert cfg.models.analysis == "claude-opus-4-8"
    assert cfg.arxiv.categories  # non-empty


def test_rate_records_feedback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    assert cli.main(["rate", "2507.00001", "up", "--note", "great"]) == 0
    mem = Memory.load(".digest_state")
    assert mem.data["ratings"][0]["arxiv_id"] == "2507.00001"
    assert mem.data["ratings"][0]["rating"] == "up"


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


def test_schedule_prints_cron_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    assert cli.main(["schedule"]) == 0
    out = capsys.readouterr().out
    assert "30 7 * * *" in out
    assert "launchagent" in out.lower() or "launchd" in out.lower()


def test_missing_credentials_is_friendly_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("project:\n  name: x\n")
    from research_digest.llm import CredentialsError

    def fake_get_client():
        raise CredentialsError("No Anthropic credentials found. Export ANTHROPIC_API_KEY.")

    monkeypatch.setattr(cli.llm, "get_client", fake_get_client)
    assert cli.main(["profile", "--refresh"]) == 1
    err = capsys.readouterr().err
    assert "ANTHROPIC_API_KEY" in err
    assert "Traceback" not in err
