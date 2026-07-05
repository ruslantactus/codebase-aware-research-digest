import base64
import subprocess
from types import SimpleNamespace

from research_digest.repo_reader import parse_github_url, read_repo, read_repos


def _b64(text):
    return base64.b64encode(text.encode()).decode()


def test_parse_github_url():
    assert parse_github_url("https://github.com/owner/repo") == ("owner", "repo")
    assert parse_github_url("https://github.com/owner/repo.git") == ("owner", "repo")
    assert parse_github_url("https://github.com/owner/repo/") == ("owner", "repo")


class FakeGithubSession:
    """Routes GitHub REST URLs to canned JSON payloads."""

    def __init__(self):
        self.routes = {
            "/repos/o/r/readme": {"content": _b64("# Robo\nACT policy for a 6-DoF arm"), "encoding": "base64"},
            "/repos/o/r/languages": {"Python": 12345, "Shell": 10},
            "/repos/o/r/commits": [
                {"sha": "abcdef1234567", "commit": {"message": "fix sampler\n\nmore detail", "author": {"date": "2026-07-01T00:00:00Z"}}},
            ],
            "/repos/o/r/issues": [
                {"number": 42, "title": "Slow inference", "body": "sampling loop in act_head.py is slow"},
                {"number": 43, "title": "A PR", "body": "", "pull_request": {"url": "x"}},
            ],
            "/repos/o/r/git/trees/main": {"tree": [
                {"path": "train.py", "type": "blob", "size": 100},
                {"path": "requirements.txt", "type": "blob", "size": 50},
                {"path": "node_modules/junk.js", "type": "blob", "size": 10},
                {"path": "src", "type": "tree"},
            ]},
            "/repos/o/r/contents/train.py": {"content": _b64("# TODO: speed up sampling\nimport torch\n"), "encoding": "base64"},
            "/repos/o/r/contents/requirements.txt": {"content": _b64("torch==2.1\n"), "encoding": "base64"},
            "/repos/o/r": {"description": "robot arm policies", "default_branch": "main"},
        }
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        for suffix, payload in self.routes.items():
            if url.endswith(suffix) or (suffix in url and "git/trees" in suffix):
                return SimpleNamespace(status_code=200, json=lambda p=payload: p)
        return SimpleNamespace(status_code=404, json=lambda: {})


def test_read_github_repo():
    signals = read_repo("https://github.com/o/r", session=FakeGithubSession())
    assert signals.name == "o/r"
    assert signals.description == "robot arm policies"
    assert "ACT policy" in signals.readme
    assert signals.languages[0] == "Python"
    assert any("fix sampler" in c for c in signals.recent_commits)
    assert any("#42" in i and "Slow inference" in i for i in signals.open_issues)
    assert all("#43" not in i for i in signals.open_issues)  # PRs excluded
    assert "requirements.txt" in signals.manifests
    assert "train.py" in signals.interesting_files
    assert any("TODO: speed up sampling" in t for t in signals.todos)
    assert "node_modules/junk.js" not in signals.tree


def test_read_local_repo(tmp_path, monkeypatch):
    (tmp_path / "README.md").write_text("# Local project\nimitation learning")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\ndependencies=['torch']")
    src = tmp_path / "src"
    src.mkdir()
    (src / "train.py").write_text("# FIXME: unstable chunks\nprint('hi')\n")
    (tmp_path / ".git").mkdir()

    def fake_run(cmd, **kwargs):
        return SimpleNamespace(returncode=0, stdout="abc1234 2026-07-01 fix sampler\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    signals = read_repo(str(tmp_path))
    assert signals.name == tmp_path.name
    assert "imitation learning" in signals.readme
    assert "pyproject.toml" in signals.manifests
    assert any("FIXME: unstable chunks" in t for t in signals.todos)
    assert any("fix sampler" in c for c in signals.recent_commits)
    assert "Python" in signals.languages


def test_read_repos_continues_on_error(tmp_path):
    (tmp_path / "README.md").write_text("ok")
    result = read_repos(["/nonexistent/path/xyz", str(tmp_path)])
    assert len(result) == 1
    assert result[0].name == tmp_path.name
