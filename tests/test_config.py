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
    assert cfg.models.analysis == "claude-opus-4-8"
    assert cfg.models.triage == "claude-haiku-4-5"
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


def test_github_token_from_env(monkeypatch):
    cfg = Config()
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert cfg.github_token() is None
    monkeypatch.setenv("GITHUB_TOKEN", "tok123")
    assert cfg.github_token() == "tok123"


def test_slack_webhook_from_env(monkeypatch):
    cfg = Config.model_validate({"delivery": {"slack_webhook_env": "HOOK"}})
    monkeypatch.setenv("HOOK", "https://hooks.slack.com/xyz")
    assert cfg.slack_webhook() == "https://hooks.slack.com/xyz"
    assert Config().slack_webhook() is None
