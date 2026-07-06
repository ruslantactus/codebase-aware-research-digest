import base64
import logging
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from research_digest.repo_reader import (
    MAX_COMMITS,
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
    assert parse_github_url("https://github.com/owner/repo") == ("owner", "repo", None, "")
    assert parse_github_url("https://github.com/owner/repo.git") == ("owner", "repo", None, "")
    assert parse_github_url("https://github.com/owner/repo/") == ("owner", "repo", None, "")


def test_parse_github_url_tree_scopes():
    assert parse_github_url("https://github.com/owner/repo/tree/mybranch") == (
        "owner", "repo", "mybranch", ""
    )
    assert parse_github_url("https://github.com/owner/repo/tree/mybranch/sub/dir") == (
        "owner", "repo", "mybranch", "sub/dir"
    )
    assert parse_github_url("https://github.com/owner/repo/tree/mybranch/sub/dir/") == (
        "owner", "repo", "mybranch", "sub/dir"
    )
    assert parse_github_url("https://github.com/owner/repo/tree/v1.2/a/b/c") == (
        "owner", "repo", "v1.2", "a/b/c"
    )
    # bare /tree/ with no branch falls back to the default, unscoped read
    assert parse_github_url("https://github.com/owner/repo/tree/") == ("owner", "repo", None, "")


def test_parse_github_url_decodes_percent_encoded_segments():
    # Browsers percent-encode tree URLs; the tree API returns decoded paths.
    assert parse_github_url(
        "https://github.com/owner/repo/tree/my%20branch/My%20Folder/sub%20dir"
    ) == ("owner", "repo", "my branch", "My Folder/sub dir")
    # non-ASCII segment
    assert parse_github_url(
        "https://github.com/owner/repo/tree/main/%E3%83%87%E3%83%BC%E3%82%BF"
    ) == ("owner", "repo", "main", "データ")
    # a plain, unencoded URL passes through unchanged
    assert parse_github_url("https://github.com/owner/repo/tree/dev/sub/dir") == (
        "owner", "repo", "dev", "sub/dir"
    )


def test_parse_github_url_blob_rejected():
    with pytest.raises(ValueError):
        parse_github_url("https://github.com/owner/repo/blob/main/train.py")
    with pytest.raises(ValueError):
        parse_github_url("https://example.com/owner/repo")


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
        self.calls = []  # (url, params) for every request, for scope assertions

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        for suffix, payload in self.routes.items():
            if url.endswith(suffix) or (suffix in url and "git/trees" in suffix):
                return SimpleNamespace(status_code=200, json=lambda p=payload: p)
        return SimpleNamespace(status_code=404, json=lambda: {})

    def calls_to(self, suffix):
        return [(url, params) for url, params in self.calls if url.endswith(suffix)]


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


def _scoped_session():
    """FakeGithubSession with a 'dev' branch tree that has a sub/dir subtree."""
    session = FakeGithubSession()
    session.routes["/repos/o/r/git/trees/dev"] = {"tree": [
        {"path": "train.py", "type": "blob", "size": 100},
        {"path": "README.md", "type": "blob", "size": 40},
        {"path": "sub/other/eval.py", "type": "blob", "size": 100},
        {"path": "sub/dir/model_train.py", "type": "blob", "size": 100},
        {"path": "sub/dir/requirements.txt", "type": "blob", "size": 50},
        {"path": "sub/dir/README.md", "type": "blob", "size": 40},
        {"path": "sub/dir/DESIGN.md", "type": "blob", "size": 60},
        {"path": "sub/dir/docs/architecture.md", "type": "blob", "size": 70},
    ]}
    session.routes.update({
        "/repos/o/r/contents/sub/dir/model_train.py": {"content": _b64("# TODO: tune scoped model\nimport torch\n"), "encoding": "base64"},
        "/repos/o/r/contents/sub/dir/requirements.txt": {"content": _b64("torch==2.1\n"), "encoding": "base64"},
        "/repos/o/r/contents/sub/dir/README.md": {"content": _b64("# Scoped readme\nsubproject docs"), "encoding": "base64"},
        "/repos/o/r/contents/sub/dir/DESIGN.md": {"content": _b64("scoped design"), "encoding": "base64"},
        "/repos/o/r/contents/sub/dir/docs/architecture.md": {"content": _b64("scoped architecture"), "encoding": "base64"},
    })
    return session


def test_read_github_scoped_to_branch_and_dir():
    session = _scoped_session()
    signals = read_repo("https://github.com/o/r/tree/dev/sub/dir", session=session)

    assert signals.name == "o/r@dev:/sub/dir"
    # tree filtered to the prefix, paths relative to it
    assert set(signals.tree) == {
        "model_train.py", "requirements.txt", "README.md", "DESIGN.md",
        "docs/architecture.md",
    }
    # commits reflect the scoped subtree
    ((_, commit_params),) = session.calls_to("/repos/o/r/commits")
    assert commit_params == {"per_page": MAX_COMMITS, "sha": "dev", "path": "sub/dir"}
    # the branch is the tree-ish, not the default branch
    assert session.calls_to("/repos/o/r/git/trees/dev")
    assert not session.calls_to("/repos/o/r/git/trees/main")
    # manifests/docs/interesting selected from scope only, keyed relative
    assert list(signals.manifests) == ["requirements.txt"]
    assert set(signals.docs) == {"DESIGN.md", "docs/architecture.md"}
    assert list(signals.interesting_files) == ["model_train.py"]
    assert any("TODO: tune scoped model" in t for t in signals.todos)
    # every contents fetch stays inside the prefix and carries the ref
    contents_calls = [(u, p) for u, p in session.calls if "/contents/" in u]
    assert contents_calls
    for url, params in contents_calls:
        assert "/contents/sub/dir/" in url
        assert params == {"ref": "dev"}
    # README inside the prefix wins; repo-level /readme never fetched
    assert "subproject docs" in signals.readme
    assert not session.calls_to("/repos/o/r/readme")
    # issues and PRs stay repo-wide
    assert session.calls_to("/repos/o/r/issues")
    assert session.calls_to("/repos/o/r/pulls")
    assert any("#42" in i for i in signals.open_issues)
    assert any("#7" in p for p in signals.pull_requests)


def test_read_github_percent_encoded_scope_matches_decoded_paths():
    session = FakeGithubSession()
    session.routes["/repos/o/r/git/trees/dev"] = {"tree": [
        {"path": "My Folder/model_train.py", "type": "blob", "size": 100},
        {"path": "other/eval.py", "type": "blob", "size": 100},
    ]}
    session.routes["/repos/o/r/contents/My%20Folder/model_train.py"] = {
        "content": _b64("# TODO: scoped fetch works\nimport torch\n"),
        "encoding": "base64",
    }
    signals = read_repo("https://github.com/o/r/tree/dev/My%20Folder", session=session)
    assert signals.name == "o/r@dev:/My Folder"
    assert signals.tree == ["model_train.py"]  # tree filter saw the decoded prefix
    # commits path param carries the decoded prefix, not the %-encoded one
    ((_, commit_params),) = session.calls_to("/repos/o/r/commits")
    assert commit_params == {"per_page": MAX_COMMITS, "sha": "dev", "path": "My Folder"}
    assert "TODO: scoped fetch works" in signals.interesting_files["model_train.py"]


def test_read_github_truncated_tree_warns(caplog):
    session = FakeGithubSession()
    session.routes["/repos/o/r/git/trees/main"]["truncated"] = True
    with caplog.at_level(logging.WARNING):
        signals = read_repo("https://github.com/o/r", session=session)
    assert "truncated" in caplog.text
    assert "o/r" in caplog.text
    assert "train.py" in signals.tree  # the read still proceeds


def test_read_github_empty_scope_warns(caplog):
    session = _scoped_session()
    with caplog.at_level(logging.WARNING):
        signals = read_repo("https://github.com/o/r/tree/dev/wrong/path", session=session)
    assert "matched no files" in caplog.text
    assert "wrong/path" in caplog.text
    assert "dev" in caplog.text
    assert signals.tree == []


def test_read_github_normal_reads_emit_no_tree_warnings(caplog):
    with caplog.at_level(logging.WARNING):
        read_repo("https://github.com/o/r", session=FakeGithubSession())
        read_repo("https://github.com/o/r/tree/dev/sub/dir", session=_scoped_session())
    assert "truncated" not in caplog.text
    assert "matched no files" not in caplog.text


def test_read_github_scoped_readme_falls_back_to_repo_level():
    session = _scoped_session()
    del session.routes["/repos/o/r/contents/sub/dir/README.md"]
    session.routes["/repos/o/r/git/trees/dev"]["tree"] = [
        b for b in session.routes["/repos/o/r/git/trees/dev"]["tree"]
        if b["path"] != "sub/dir/README.md"
    ]
    signals = read_repo("https://github.com/o/r/tree/dev/sub/dir", session=session)
    assert "ACT policy" in signals.readme  # repo-level fallback
    ((_, readme_params),) = session.calls_to("/repos/o/r/readme")
    assert readme_params == {"ref": "dev"}


def test_read_github_branch_only():
    session = FakeGithubSession()
    session.routes["/repos/o/r/git/trees/dev"] = session.routes.pop("/repos/o/r/git/trees/main")
    signals = read_repo("https://github.com/o/r/tree/dev", session=session)

    assert signals.name == "o/r@dev"
    assert "train.py" in signals.tree  # whole repo, paths unchanged
    ((_, commit_params),) = session.calls_to("/repos/o/r/commits")
    assert commit_params == {"per_page": MAX_COMMITS, "sha": "dev"}
    assert "path" not in commit_params
    # no prefix → repo-level README, but pinned to the branch
    ((_, readme_params),) = session.calls_to("/repos/o/r/readme")
    assert readme_params == {"ref": "dev"}
    assert "ACT policy" in signals.readme
    for url, params in session.calls:
        if "/contents/" in url:
            assert params == {"ref": "dev"}
    assert "train.py" in signals.interesting_files


def test_read_github_unscoped_sends_no_scope_params():
    session = FakeGithubSession()
    signals = read_repo("https://github.com/o/r", session=session)

    assert signals.name == "o/r"
    ((_, commit_params),) = session.calls_to("/repos/o/r/commits")
    assert commit_params == {"per_page": MAX_COMMITS}
    ((_, readme_params),) = session.calls_to("/repos/o/r/readme")
    assert readme_params is None
    contents_calls = [(u, p) for u, p in session.calls if "/contents/" in u]
    assert contents_calls
    for _, params in contents_calls:
        assert params is None
    assert session.calls_to("/repos/o/r/git/trees/main")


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


# --- pull-before-read (profile.pull_repos) ----------------------------------


class FakeGit:
    """Fakes subprocess.run for git, recording argv and serving canned
    results keyed by the git subcommand (argv[3], after `git -C <path>`).
    A queued Exception is raised instead (e.g. TimeoutExpired)."""

    def __init__(self, overrides=None):
        self.calls = []  # (argv, kwargs) per invocation
        self.results = {
            "fetch": SimpleNamespace(returncode=0, stdout="", stderr=""),
            "rev-parse": SimpleNamespace(returncode=0, stdout="origin/main\n", stderr=""),
            "status": SimpleNamespace(returncode=0, stdout="", stderr=""),
            "merge-base": SimpleNamespace(returncode=0, stdout="", stderr=""),
            "merge": SimpleNamespace(returncode=0, stdout="", stderr=""),
            "rev-list": SimpleNamespace(returncode=0, stdout="3\n", stderr=""),
            "log": SimpleNamespace(
                returncode=0, stdout="abc1234 2026-07-01 fix sampler\n", stderr=""
            ),
        }
        self.results.update(overrides or {})

    def __call__(self, cmd, **kwargs):
        assert cmd[:2] == ["git", "-C"], f"unexpected subprocess call: {cmd}"
        self.calls.append((cmd, kwargs))
        result = self.results[cmd[3]]
        if isinstance(result, Exception):
            raise result
        return result

    @property
    def subcommands(self):
        return [cmd[3] for cmd, _ in self.calls]


def _git_repo(tmp_path):
    (tmp_path / "README.md").write_text("# Local project\n")
    (tmp_path / ".git").mkdir()
    return tmp_path


def test_pull_disabled_runs_no_git_beyond_log(tmp_path, monkeypatch):
    _git_repo(tmp_path)
    git = FakeGit()
    monkeypatch.setattr(subprocess, "run", git)
    read_repo(str(tmp_path), pull=False)
    assert git.subcommands == ["log"]


def test_pull_clean_and_behind_fetches_then_fast_forwards(tmp_path, monkeypatch, caplog):
    _git_repo(tmp_path)
    git = FakeGit()
    monkeypatch.setattr(subprocess, "run", git)
    with caplog.at_level(logging.WARNING):
        signals = read_repo(str(tmp_path), pull=True)
    assert git.subcommands == [
        "fetch", "rev-parse", "status", "merge-base", "merge", "log"
    ]
    fetch_cmd, fetch_kwargs = git.calls[0]
    assert fetch_cmd[3:] == ["fetch", "--quiet"]
    assert fetch_kwargs["timeout"] == 90
    assert fetch_kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert "BatchMode=yes" in fetch_kwargs["env"]["GIT_SSH_COMMAND"]
    assert git.calls[1][0][3:] == ["rev-parse", "--abbrev-ref", "@{u}"]
    assert git.calls[2][0][3:] == ["status", "--porcelain"]
    assert git.calls[3][0][3:] == ["merge-base", "--is-ancestor", "HEAD", "@{u}"]
    assert git.calls[4][0][3:] == ["merge", "--ff-only", "--quiet", "@{u}"]
    assert caplog.text == ""  # nothing to warn about
    # the normal read proceeded afterwards
    assert any("fix sampler" in c for c in signals.recent_commits)
    assert "Local project" in signals.readme


def test_pull_dirty_tree_fetches_but_never_merges(tmp_path, monkeypatch, caplog):
    _git_repo(tmp_path)
    git = FakeGit(
        {"status": SimpleNamespace(returncode=0, stdout=" M train.py\n", stderr="")}
    )
    monkeypatch.setattr(subprocess, "run", git)
    with caplog.at_level(logging.WARNING):
        signals = read_repo(str(tmp_path), pull=True)
    assert "merge" not in git.subcommands
    assert git.subcommands == [
        "fetch", "rev-parse", "status", "merge-base", "rev-list", "log"
    ]
    assert "reading as-is" in caplog.text
    assert "3 commits behind" in caplog.text
    assert "Local project" in signals.readme  # read proceeds on the checkout


def test_pull_diverged_history_never_merges(tmp_path, monkeypatch, caplog):
    _git_repo(tmp_path)
    git = FakeGit(
        {"merge-base": SimpleNamespace(returncode=1, stdout="", stderr="")}
    )
    monkeypatch.setattr(subprocess, "run", git)
    with caplog.at_level(logging.WARNING):
        read_repo(str(tmp_path), pull=True)
    assert "merge" not in git.subcommands
    assert "rev-list" in git.subcommands
    assert "3 commits behind" in caplog.text


@pytest.mark.parametrize(
    "fetch_result",
    [
        SimpleNamespace(returncode=128, stdout="", stderr="could not resolve host"),
        subprocess.TimeoutExpired(cmd="git fetch", timeout=90),
    ],
    ids=["failure", "timeout"],
)
def test_pull_fetch_failure_warns_and_reads_as_is(
    tmp_path, monkeypatch, caplog, fetch_result
):
    _git_repo(tmp_path)
    git = FakeGit({"fetch": fetch_result})
    monkeypatch.setattr(subprocess, "run", git)
    with caplog.at_level(logging.WARNING):
        signals = read_repo(str(tmp_path), pull=True)
    assert git.subcommands == ["fetch", "log"]  # nothing after the failed fetch
    assert "fetch failed" in caplog.text
    assert "Local project" in signals.readme


def test_pull_without_upstream_warns_and_skips_merge(tmp_path, monkeypatch, caplog):
    _git_repo(tmp_path)
    git = FakeGit(
        {"rev-parse": SimpleNamespace(returncode=128, stdout="", stderr="no upstream")}
    )
    monkeypatch.setattr(subprocess, "run", git)
    with caplog.at_level(logging.WARNING):
        read_repo(str(tmp_path), pull=True)
    assert git.subcommands == ["fetch", "rev-parse", "log"]
    assert "no upstream" in caplog.text


def test_pull_non_git_dir_skipped_silently(tmp_path, monkeypatch, caplog):
    (tmp_path / "README.md").write_text("# no vcs here\n")
    git = FakeGit()
    monkeypatch.setattr(subprocess, "run", git)
    with caplog.at_level(logging.WARNING):
        read_repo(str(tmp_path), pull=True)
    assert git.subcommands == ["log"]  # only the pre-existing history read
    assert caplog.text == ""


def test_pull_github_url_never_touches_git(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("subprocess.run must not run for GitHub URLs")

    monkeypatch.setattr(subprocess, "run", boom)
    signals = read_repo(
        "https://github.com/o/r", session=FakeGithubSession(), pull=True
    )
    assert signals.name == "o/r"


def test_read_repos_threads_pull_flag(tmp_path, monkeypatch):
    _git_repo(tmp_path)
    git = FakeGit()
    monkeypatch.setattr(subprocess, "run", git)
    read_repos([str(tmp_path)], pull=True)
    assert git.subcommands[0] == "fetch"
    git.calls.clear()
    read_repos([str(tmp_path)])  # default stays off
    assert git.subcommands == ["log"]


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
