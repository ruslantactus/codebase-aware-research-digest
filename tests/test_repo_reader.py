import base64
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from research_digest.repo_reader import (
    MAX_DOC_FILES,
    MAX_ISSUES,
    MAX_PRS,
    _git_log,
    parse_github_url,
    read_repo,
    read_repos,
)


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
            "/repos/o/r/pulls": [
                {"number": 7, "title": "Faster sampler", "body": "vectorize the act_head loop\nmore detail"},
            ],
            "/repos/o/r/git/trees/main": {"tree": [
                {"path": "train.py", "type": "blob", "size": 100},
                {"path": "requirements.txt", "type": "blob", "size": 50},
                {"path": "node_modules/junk.js", "type": "blob", "size": 10},
                {"path": "README.md", "type": "blob", "size": 40},
                {"path": "DESIGN.md", "type": "blob", "size": 60},
                {"path": "CHANGELOG.md", "type": "blob", "size": 30},
                {"path": "docs/architecture.md", "type": "blob", "size": 70},
                {"path": "src", "type": "tree"},
            ]},
            "/repos/o/r/contents/train.py": {"content": _b64("# TODO: speed up sampling\nimport torch\n"), "encoding": "base64"},
            "/repos/o/r/contents/requirements.txt": {"content": _b64("torch==2.1\n"), "encoding": "base64"},
            "/repos/o/r/contents/DESIGN.md": {"content": _b64("Chunked action decoding design"), "encoding": "base64"},
            "/repos/o/r/contents/docs/architecture.md": {"content": _b64("Policy server architecture"), "encoding": "base64"},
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
    assert any("#7" in p and "Faster sampler" in p for p in signals.pull_requests)
    assert any("vectorize the act_head loop" in p for p in signals.pull_requests)
    assert "Chunked action decoding design" in signals.docs["DESIGN.md"]
    assert "Policy server architecture" in signals.docs["docs/architecture.md"]
    assert "README.md" not in signals.docs
    assert "CHANGELOG.md" not in signals.docs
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
    assert signals.pull_requests == []  # no PRs for local repos


def test_read_repos_continues_on_error(tmp_path):
    (tmp_path / "README.md").write_text("ok")
    result = read_repos(["/nonexistent/path/xyz", str(tmp_path)])
    assert len(result) == 1
    assert result[0].name == tmp_path.name


def test_github_empty_commit_message_does_not_crash():
    session = FakeGithubSession()
    session.routes["/repos/o/r/commits"] = [
        {"sha": "abcdef1234567", "commit": {"message": "", "author": {"date": "2026-07-01T00:00:00Z"}}},
        {"sha": "1234567abcdef", "commit": {"message": None, "author": None}},
    ]
    signals = read_repo("https://github.com/o/r", session=session)
    assert len(signals.recent_commits) == 2
    assert signals.recent_commits[0].startswith("abcdef1")


def test_github_non_json_200_response():
    class NonJsonSession:
        headers = {}

        def get(self, url, params=None, timeout=None):
            def bad_json():
                raise ValueError("Expecting value: line 1 column 1 (char 0)")
            return SimpleNamespace(status_code=200, json=bad_json)

    signals = read_repo("https://github.com/o/r", session=NonJsonSession())
    assert signals.name == "o/r"
    assert signals.readme == ""
    assert signals.recent_commits == []
    assert signals.open_issues == []


def test_github_pr_heavy_issues_overfetch_and_cap():
    class PRHeavySession:
        headers = {}

        def __init__(self):
            self.issue_params = None

        def get(self, url, params=None, timeout=None):
            if url.endswith("/issues"):
                self.issue_params = params
                payload = (
                    [{"number": n, "title": f"PR {n}", "body": "", "pull_request": {"url": "x"}}
                     for n in range(1, 41)]
                    + [{"number": 100 + n, "title": f"Issue {n}", "body": "real bug"}
                       for n in range(1, 36)]
                )
                return SimpleNamespace(status_code=200, json=lambda p=payload: p)
            return SimpleNamespace(status_code=404, json=lambda: {})

    session = PRHeavySession()
    signals = read_repo("https://github.com/o/r", session=session)
    assert session.issue_params["per_page"] == 100
    assert len(signals.open_issues) == MAX_ISSUES
    assert all("PR " not in i for i in signals.open_issues)


def test_github_contents_path_is_url_quoted():
    session = FakeGithubSession()
    session.routes["/repos/o/r/git/trees/main"] = {"tree": [
        {"path": "train#v2.py", "type": "blob", "size": 100},
    ]}
    session.routes["/repos/o/r/contents/train%23v2.py"] = {
        "content": _b64("# TODO: quoted fetch works\n"), "encoding": "base64",
    }
    signals = read_repo("https://github.com/o/r", session=session)
    assert "train#v2.py" in signals.interesting_files
    assert "TODO: quoted fetch works" in signals.interesting_files["train#v2.py"]


def test_github_pr_fetch_failure_degrades_gracefully():
    session = FakeGithubSession()
    del session.routes["/repos/o/r/pulls"]  # /pulls now 404s
    signals = read_repo("https://github.com/o/r", session=session)
    assert signals.pull_requests == []
    assert "ACT policy" in signals.readme  # rest of the read survives


def test_github_pr_list_capped():
    session = FakeGithubSession()
    session.routes["/repos/o/r/pulls"] = [
        {"number": n, "title": f"PR {n}", "body": ""} for n in range(1, 31)
    ]
    signals = read_repo("https://github.com/o/r", session=session)
    assert len(signals.pull_requests) == MAX_PRS


def test_github_docs_truncated_to_file_cap(monkeypatch):
    monkeypatch.setattr("research_digest.repo_reader.MAX_FILE_BYTES", 10)
    signals = read_repo("https://github.com/o/r", session=FakeGithubSession())
    assert signals.docs["DESIGN.md"] == "Chunked ac"


def _no_git(monkeypatch):
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr=""),
    )


def test_local_lowercase_readme_prefers_md(tmp_path, monkeypatch):
    _no_git(monkeypatch)
    (tmp_path / "readme.rst").write_text("rst version")
    (tmp_path / "readme.md").write_text("# lower\nmarkdown wins")
    signals = read_repo(str(tmp_path))
    assert "markdown wins" in signals.readme


def test_local_readme_permission_error_skipped(tmp_path, monkeypatch):
    _no_git(monkeypatch)
    (tmp_path / "README.md").write_text("unreadable")
    (tmp_path / "main.py").write_text("print('x')\n")
    orig = Path.read_text

    def deny(self, *args, **kwargs):
        if self.name.lower().startswith("readme"):
            raise PermissionError("denied")
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deny)
    signals = read_repo(str(tmp_path))
    assert signals.readme == ""
    assert "main.py" in signals.interesting_files


def test_local_docs_collected_excluding_boilerplate(tmp_path, monkeypatch):
    _no_git(monkeypatch)
    (tmp_path / "README.md").write_text("# readme")
    (tmp_path / "DESIGN.md").write_text("chunking design notes")
    (tmp_path / "CHANGELOG.md").write_text("v0.1")
    (tmp_path / "LICENSE.md").write_text("MIT")
    (tmp_path / "CODE_OF_CONDUCT.md").write_text("be nice")
    (tmp_path / "CONTRIBUTING.rst").write_text("how to contribute")
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "architecture.md").write_text("system architecture")
    signals = read_repo(str(tmp_path))
    assert set(signals.docs) == {"DESIGN.md", "docs/architecture.md"}
    assert "chunking design notes" in signals.docs["DESIGN.md"]
    assert "system architecture" in signals.docs["docs/architecture.md"]


def test_local_docs_cap_prefers_root_files(tmp_path, monkeypatch):
    _no_git(monkeypatch)
    for i in range(4):
        (tmp_path / f"doc{i}.md").write_text(f"root doc {i}")
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    for i in range(4):
        (docs_dir / f"guide{i}.md").write_text(f"guide {i}")
    signals = read_repo(str(tmp_path))
    assert len(signals.docs) == MAX_DOC_FILES
    assert list(signals.docs) == [f"doc{i}.md" for i in range(4)] + ["docs/guide0.md"]


def test_local_docs_truncated_to_file_cap(tmp_path, monkeypatch):
    _no_git(monkeypatch)
    monkeypatch.setattr("research_digest.repo_reader.MAX_FILE_BYTES", 10)
    (tmp_path / "DESIGN.md").write_text("x" * 100)
    signals = read_repo(str(tmp_path))
    assert signals.docs["DESIGN.md"] == "x" * 10


def test_local_symlinks_not_followed(tmp_path, monkeypatch):
    _no_git(monkeypatch)
    outside = tmp_path / "outside"
    repo = tmp_path / "repo"
    outside.mkdir()
    repo.mkdir()
    secret = outside / "secret.py"
    secret.write_text("API_KEY = 'supersecret'  # TODO: rotate\n")
    try:
        os.symlink(secret, repo / "train.py")
        os.symlink(outside, repo / "linked_dir")
    except (OSError, NotImplementedError, AttributeError):
        pytest.skip("symlinks not supported on this platform")
    (repo / "model.py").write_text("print('ok')\n")

    signals = read_repo(str(repo))
    assert "model.py" in signals.tree
    assert "train.py" not in signals.tree
    assert not any(p.startswith("linked_dir") for p in signals.tree)
    assert "train.py" not in signals.interesting_files
    assert not any("supersecret" in v for v in signals.interesting_files.values())
    assert not any("supersecret" in t for t in signals.todos)


def test_local_tree_cap_keeps_shallow_files(tmp_path, monkeypatch):
    _no_git(monkeypatch)
    monkeypatch.setattr("research_digest.repo_reader.MAX_TREE", 2)  # walk cap = 6
    deep = tmp_path / "aaa" / "bbb"
    deep.mkdir(parents=True)
    for i in range(20):
        (deep / f"f{i:02d}.txt").write_text("x")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'")
    (tmp_path / "zz_root.txt").write_text("x")

    signals = read_repo(str(tmp_path))
    assert "pyproject.toml" in signals.tree
    assert "zz_root.txt" in signals.tree
    assert "pyproject.toml" in signals.manifests


def test_git_log_decodes_with_replace(tmp_path, monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(returncode=0, stdout="abc1234 2026-07-01 caf�\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = _git_log(tmp_path)
    assert captured.get("encoding") == "utf-8"
    assert captured.get("errors") == "replace"
    assert "text" not in captured
    assert out == ["abc1234 2026-07-01 caf�"]
