import pytest

from research_digest.config import Config, ConfigError, load_config


def test_defaults_from_minimal_yaml(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("project:\n  name: robo\n")
    cfg = load_config(p)
    assert cfg.project.name == "robo"
    assert cfg.arxiv.categories == ["cs.LG"]
    # generous lookback: arXiv announces with up to several days of lag and
    # memory dedup makes a wide window cheap
    assert cfg.arxiv.lookback_days == 4
    assert cfg.arxiv.max_results == 500
    assert cfg.models.analysis == "claude-opus-5-5"
    assert cfg.models.triage == "claude-haiku-5-5"
    assert cfg.models.backend == "auto"
    assert cfg.filter.max_items == 5


def test_full_yaml(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(
        """
project:
  name: robo-arm
  description: ACT imitation learning
repos:
  - https://github.com/x/y
  - /Users/me/code/thing
arxiv:
  categories: [cs.RO, cs.LG]
  lookback_days: 3
  max_results: 200
filter:
  triage_threshold: 7
  min_relevance: 7
  min_actionability: 6
  max_items: 3
delivery:
  output_dir: out
  slack_webhook_env: SLACK_HOOK
state_dir: .state
"""
    )
    cfg = load_config(p)
    assert cfg.repos == ["https://github.com/x/y", "/Users/me/code/thing"]
    assert cfg.arxiv.lookback_days == 3
    assert cfg.filter.triage_threshold == 7
    assert cfg.delivery.slack_webhook_env == "SLACK_HOOK"
    assert cfg.state_dir == ".state"


def test_legacy_config_without_sources_block_defaults_hf_on(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("project:\n  name: robo\n")
    assert load_config(p).sources.hf_daily_papers is True


def test_sources_hf_daily_papers_can_be_disabled(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("sources:\n  hf_daily_papers: false\n")
    assert load_config(p).sources.hf_daily_papers is False


def test_unknown_sources_key_raises_config_error(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("sources:\n  hf_papers: true\n")
    with pytest.raises(ConfigError, match="sources.hf_papers"):
        load_config(p)


def test_models_backend_accepts_known_values(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("models:\n  backend: claude-code\n")
    assert load_config(p).models.backend == "claude-code"
    p.write_text("models:\n  backend: api\n")
    assert load_config(p).models.backend == "api"


def test_models_backend_rejects_unknown_value(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("models:\n  backend: openai\n")
    with pytest.raises(ConfigError, match="models.backend"):
        load_config(p)


def test_profile_pull_repos_defaults_off_and_parses(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("project:\n  name: robo\n")
    assert load_config(p).profile.pull_repos is False
    p.write_text("profile:\n  pull_repos: true\n")
    assert load_config(p).profile.pull_repos is True


def test_schedule_defaults_to_no_daily_time(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("project:\n  name: robo\n")
    assert load_config(p).schedule.daily_at is None


def test_schedule_daily_at_accepts_24h_times(tmp_path):
    p = tmp_path / "config.yaml"
    for good in ["00:00", "07:30", "23:59"]:
        p.write_text(f'schedule:\n  daily_at: "{good}"\n')
        assert load_config(p).schedule.daily_at == good


@pytest.mark.parametrize(
    "bad", ["7:30pm", "25:00", "7:30", "0730", "07:60", "seven thirty", ""]
)
def test_schedule_daily_at_rejects_non_hhmm(tmp_path, bad):
    p = tmp_path / "config.yaml"
    p.write_text(f'schedule:\n  daily_at: "{bad}"\n')
    with pytest.raises(ConfigError, match="schedule.daily_at"):
        load_config(p)


def test_unknown_schedule_key_raises_config_error(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("schedule:\n  daily: '07:30'\n")
    with pytest.raises(ConfigError, match="schedule.daily"):
        load_config(p)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_bad_yaml_raises_config_error(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("project: [unclosed\n")
    with pytest.raises(ConfigError) as excinfo:
        load_config(p)
    msg = str(excinfo.value)
    assert str(p) in msg
    assert "\n" not in msg  # one-line human message


def test_unknown_top_level_key_raises_config_error(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("projeect:\n  name: x\n")
    with pytest.raises(ConfigError, match="projeect"):
        load_config(p)


def test_unknown_nested_key_raises_config_error(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("arxiv:\n  lookback_dayz: 3\n")
    with pytest.raises(ConfigError, match="arxiv.lookback_dayz"):
        load_config(p)


def test_config_error_is_a_value_error():
    assert issubclass(ConfigError, ValueError)


def test_github_token_from_env_and_stored_file(monkeypatch, tmp_path):
    # isolate from any real ~/.research-digest/github_token on this machine
    home = tmp_path / "home"
    monkeypatch.setenv("RESEARCH_DIGEST_HOME", str(home))
    cfg = Config()
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert cfg.github_token() is None
    # the UI-stored token is the fallback...
    home.mkdir(parents=True)
    (home / "github_token").write_text("stored-tok\n", encoding="utf-8")
    assert cfg.github_token() == "stored-tok"
    # ...but the env var wins when both exist
    monkeypatch.setenv("GITHUB_TOKEN", "tok123")
    assert cfg.github_token() == "tok123"


def test_slack_webhook_from_env(monkeypatch):
    cfg = Config.model_validate({"delivery": {"slack_webhook_env": "HOOK"}})
    monkeypatch.setenv("HOOK", "https://hooks.slack.com/xyz")
    assert cfg.slack_webhook() == "https://hooks.slack.com/xyz"
    assert Config().slack_webhook() is None


def test_legacy_delivery_block_defaults_email_and_notion_off(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("delivery:\n  output_dir: out\n  slack_webhook_env: HOOK\n")
    cfg = load_config(p)
    assert cfg.delivery.email is None
    assert cfg.delivery.notion is None


def test_full_email_and_notion_blocks_parse(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(
        """
delivery:
  output_dir: out
  email:
    smtp_host: smtp.example.com
    smtp_port: 465
    starttls: false
    username_env: SMTP_USER
    password_env: SMTP_PASS
    from_addr: digest@example.com
    to: [a@example.com, b@example.com]
  notion:
    token_env: MY_NOTION_TOKEN
    parent_page_id: abc123
"""
    )
    cfg = load_config(p)
    assert cfg.delivery.email.smtp_host == "smtp.example.com"
    assert cfg.delivery.email.smtp_port == 465
    assert cfg.delivery.email.starttls is False
    assert cfg.delivery.email.to == ["a@example.com", "b@example.com"]
    assert cfg.delivery.notion.token_env == "MY_NOTION_TOKEN"
    assert cfg.delivery.notion.parent_page_id == "abc123"


def test_email_and_notion_defaults(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(
        """
delivery:
  email:
    smtp_host: smtp.example.com
    from_addr: digest@example.com
    to: [a@example.com]
  notion:
    parent_page_id: abc123
"""
    )
    cfg = load_config(p)
    assert cfg.delivery.email.smtp_port == 587
    assert cfg.delivery.email.starttls is True
    assert cfg.delivery.email.username_env is None
    assert cfg.delivery.email.password_env is None
    assert cfg.delivery.notion.token_env == "NOTION_TOKEN"


def test_email_requires_at_least_one_recipient(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(
        """
delivery:
  email:
    smtp_host: smtp.example.com
    from_addr: digest@example.com
    to: []
"""
    )
    with pytest.raises(ConfigError, match="delivery.email.to"):
        load_config(p)


def test_unknown_email_key_raises_config_error(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(
        """
delivery:
  email:
    smtp_host: smtp.example.com
    from_addr: digest@example.com
    to: [a@example.com]
    smtp_portt: 587
"""
    )
    with pytest.raises(ConfigError, match="delivery.email.smtp_portt"):
        load_config(p)


def test_unknown_notion_key_raises_config_error(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(
        """
delivery:
  notion:
    parent_page_id: abc123
    parent_page: nope
"""
    )
    with pytest.raises(ConfigError, match="delivery.notion.parent_page"):
        load_config(p)


def test_email_credentials_from_env(monkeypatch):
    cfg = Config.model_validate(
        {
            "delivery": {
                "email": {
                    "smtp_host": "smtp.example.com",
                    "username_env": "SMTP_USER",
                    "password_env": "SMTP_PASS",
                    "from_addr": "digest@example.com",
                    "to": ["a@example.com"],
                }
            }
        }
    )
    monkeypatch.delenv("SMTP_USER", raising=False)
    monkeypatch.delenv("SMTP_PASS", raising=False)
    assert cfg.email_credentials() == (None, None)
    monkeypatch.setenv("SMTP_USER", "user")
    monkeypatch.setenv("SMTP_PASS", "secret")
    assert cfg.email_credentials() == ("user", "secret")
    assert Config().email_credentials() == (None, None)  # no email block at all


def test_notion_token_from_env(monkeypatch):
    cfg = Config.model_validate(
        {"delivery": {"notion": {"token_env": "NTOK", "parent_page_id": "abc"}}}
    )
    monkeypatch.delenv("NTOK", raising=False)
    assert cfg.notion_token() is None
    monkeypatch.setenv("NTOK", "secret-token")
    assert cfg.notion_token() == "secret-token"
    assert Config().notion_token() is None  # no notion block at all
