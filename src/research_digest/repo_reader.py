"""Stage 2 input — extract signals from GitHub repos or local paths."""
from __future__ import annotations

import base64
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Optional
from urllib.parse import quote, unquote

import requests

from .models import RepoSignals

log = logging.getLogger(__name__)

GITHUB_API = "https://api.github.com"

EXCLUDE_DIRS = {
    ".git", "node_modules", ".venv", "venv", "env", "__pycache__", "dist",
    "build", ".mypy_cache", ".pytest_cache", ".idea", ".vscode", "assets",
    "checkpoints", "wandb", "outputs", "logs", ".eggs",
}
MANIFEST_NAMES = {
    "requirements.txt", "pyproject.toml", "setup.py", "environment.yml",
    "package.json", "Cargo.toml", "go.mod", "Pipfile", "conda.yaml",
    "setup.cfg", "poetry.lock",
}
INTERESTING_NAME = re.compile(
    r"(train|config|model|policy|pipeline|agent|eval|infer|main)", re.IGNORECASE
)
SOURCE_EXTS = {".py", ".yaml", ".yml", ".toml", ".json", ".rs", ".go", ".ts", ".js", ".cpp", ".c"}
DOC_EXTS = {".md", ".rst"}
DOC_BOILERPLATE = re.compile(
    r"^(readme|changelog|license|code_of_conduct|contributing)", re.IGNORECASE
)
TODO_RE = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b[:\s]")
EXT_LANGUAGE = {
    ".py": "Python", ".ts": "TypeScript", ".tsx": "TypeScript", ".js": "JavaScript",
    ".rs": "Rust", ".go": "Go", ".cpp": "C++", ".cc": "C++", ".c": "C",
    ".java": "Java", ".rb": "Ruby", ".jl": "Julia", ".sh": "Shell", ".swift": "Swift",
}

MAX_TREE = 400
MAX_INTERESTING = 10
MAX_FILE_BYTES = 40_000
MAX_README = 20_000
MAX_TODOS = 40
MAX_COMMITS = 30
MAX_ISSUES = 30
MAX_PRS = 20
MAX_DOC_FILES = 5


def parse_github_url(url: str) -> tuple[str, str, Optional[str], str]:
    """Parse a GitHub URL into (owner, repo, branch, path_prefix).

    Plain repo URLs yield branch=None (default branch) and path_prefix=""
    (whole repo). For "/tree/" URLs the first segment after "/tree/" is the
    branch and the remainder is the directory prefix. Known limitation:
    branch names containing "/" are not supported via URL — GitHub's own
    tree URLs are ambiguous there. "/blob/" URLs name a single file and are
    rejected.
    """
    m = re.search(r"github\.com[/:]([^/]+)/([^/#?]+)(/[^#?]*)?", url)
    if not m:
        raise ValueError(f"Not a GitHub repo URL: {url}")
    # Browsers percent-encode tree URLs ("My%20Folder", non-ASCII), but the
    # tree API returns decoded paths, so decode here or the scope filter
    # silently matches nothing. Owner/repo can't legally contain "%", so
    # unquoting them too is safe and keeps the segments consistent.
    owner, repo = unquote(m.group(1)), unquote(m.group(2))
    repo = re.sub(r"\.git$", "", repo)
    branch: Optional[str] = None
    prefix = ""
    rest = (m.group(3) or "").strip("/").split("/")
    if rest[0] == "blob":
        raise ValueError(f"Not a GitHub repo URL (blob URLs name a single file): {url}")
    if rest[0] == "tree" and len(rest) > 1 and rest[1]:
        branch = unquote(rest[1])
        prefix = unquote("/".join(rest[2:]))
    return owner, repo, branch, prefix


def _excluded(path: str) -> bool:
    return any(part in EXCLUDE_DIRS for part in Path(path).parts)


def _select_doc_paths(paths: list[str]) -> list[str]:
    """Pick documentation files: root-level *.md/*.rst (minus the README and
    boilerplate), then files under a top-level docs/ directory."""
    root_docs: list[str] = []
    dir_docs: list[str] = []
    for path in paths:
        p = Path(path)
        if p.suffix.lower() not in DOC_EXTS:
            continue
        if len(p.parts) == 1 and not DOC_BOILERPLATE.match(p.name):
            root_docs.append(path)
        elif len(p.parts) > 1 and p.parts[0] == "docs":
            dir_docs.append(path)
    return (sorted(root_docs) + sorted(dir_docs))[:MAX_DOC_FILES]


def _scan_todos(contents: dict[str, str]) -> list[str]:
    todos: list[str] = []
    for fname, text in contents.items():
        for lineno, line in enumerate(text.splitlines(), 1):
            if TODO_RE.search(line):
                todos.append(f"{fname}:{lineno}: {line.strip()[:160]}")
                if len(todos) >= MAX_TODOS:
                    return todos
    return todos


# ---------------------------------------------------------------- GitHub ----

def _gh_get(session, url: str, params: Optional[dict] = None):
    try:
        resp = session.get(url, params=params, timeout=30)
    except requests.RequestException as exc:
        log.warning("GitHub request failed (%s): %s", url, exc)
        return None
    if resp.status_code != 200:
        log.warning("GitHub API %s returned %s", url, resp.status_code)
        return None
    try:
        return resp.json()
    except ValueError as exc:  # covers requests.JSONDecodeError
        log.warning("GitHub API %s returned non-JSON body: %s", url, exc)
        return None


def _gh_file(session, owner: str, repo: str, path: str, ref: Optional[str] = None) -> Optional[str]:
    params = {"ref": ref} if ref else None
    data = _gh_get(session, f"{GITHUB_API}/repos/{owner}/{repo}/contents/{quote(path)}", params)
    if not data or data.get("encoding") != "base64":
        return None
    try:
        return base64.b64decode(data.get("content", "")).decode("utf-8", errors="replace")
    except Exception:
        return None


def _read_github(url: str, token: Optional[str], session=None) -> RepoSignals:
    owner, repo, branch, prefix = parse_github_url(url)
    if session is None:
        session = requests.Session()
        session.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "codebase-aware-research-digest/0.1",
        })
        if token:
            session.headers["Authorization"] = f"Bearer {token}"

    base = f"{GITHUB_API}/repos/{owner}/{repo}"
    meta = _gh_get(session, base) or {}
    default_branch = meta.get("default_branch", "main")

    languages = list((_gh_get(session, f"{base}/languages") or {}).keys())

    commit_params = {"per_page": MAX_COMMITS}
    if branch:
        commit_params["sha"] = branch  # /commits accepts a branch name as sha
    if prefix:
        commit_params["path"] = prefix  # motion signal reflects the scoped subtree
    commits = []
    for c in (_gh_get(session, f"{base}/commits", commit_params) or []):
        lines = (c.get("commit", {}).get("message") or "").splitlines()
        msg = lines[0] if lines else ""
        date = (c.get("commit", {}).get("author") or {}).get("date", "")[:10]
        commits.append(f"{c.get('sha', '')[:7]} {date} {msg}")

    # Issues and PRs have no branch/directory dimension on GitHub, so they
    # stay repo-wide regardless of scope.
    prs = []
    for p in (_gh_get(session, f"{base}/pulls", {"state": "open", "per_page": 30}) or []):
        body = " ".join((p.get("body") or "").split())[:200]
        prs.append(f"#{p.get('number')} {p.get('title', '')} — {body}")
        if len(prs) >= MAX_PRS:
            break

    issues = []
    # /issues mixes in PRs, so over-fetch and cap after filtering them out.
    for i in (_gh_get(session, f"{base}/issues", {"state": "open", "per_page": 100}) or []):
        if "pull_request" in i:
            continue
        body = " ".join((i.get("body") or "").split())[:200]
        issues.append(f"#{i.get('number')} {i.get('title', '')} — {body}")
        if len(issues) >= MAX_ISSUES:
            break

    tree_data = _gh_get(
        session, f"{base}/git/trees/{branch or default_branch}", {"recursive": "1"}
    ) or {}
    if tree_data.get("truncated"):
        log.warning(
            "GitHub returned a truncated tree for %s/%s — file-level signals "
            "may be incomplete",
            owner, repo,
        )
    blobs = [
        t for t in tree_data.get("tree", [])
        if t.get("type") == "blob" and not _excluded(t.get("path", ""))
    ]
    if prefix:
        # Keep only the scoped subtree and re-key paths relative to the
        # prefix so the selection heuristics and the tree sample see a
        # coherent map; the scope itself is recorded in the signals name.
        blobs = [
            {**b, "path": b["path"][len(prefix) + 1:]}
            for b in blobs
            if b["path"].startswith(prefix + "/")
        ]
        if not blobs:
            log.warning(
                "Scope '%s' matched no files in %s/%s on branch %s — "
                "check the branch and directory path",
                prefix, owner, repo, branch or default_branch,
            )
    tree = [b["path"] for b in blobs][:MAX_TREE]

    def _fetch(rel_path: str) -> Optional[str]:
        full = f"{prefix}/{rel_path}" if prefix else rel_path
        return _gh_file(session, owner, repo, full, ref=branch)

    readme = ""
    if prefix:
        # Prefer a README that lives inside the scoped directory.
        candidates = sorted(
            (b["path"] for b in blobs
             if "/" not in b["path"] and b["path"].lower().startswith("readme")),
            key=lambda p: (Path(p).suffix.lower() != ".md", p.lower()),
        )
        for candidate in candidates:
            content = _fetch(candidate)
            if content:
                readme = content[:MAX_README]
                break
    if not readme:
        readme_data = _gh_get(session, f"{base}/readme", {"ref": branch} if branch else None)
        if readme_data and readme_data.get("encoding") == "base64":
            readme = base64.b64decode(readme_data.get("content", "")).decode(
                "utf-8", errors="replace"
            )[:MAX_README]

    manifests: dict[str, str] = {}
    for b in blobs:
        p = Path(b["path"])
        if p.name in MANIFEST_NAMES and len(p.parts) <= 2:
            content = _fetch(b["path"])
            if content:
                manifests[b["path"]] = content[:MAX_FILE_BYTES]

    docs: dict[str, str] = {}
    for path in _select_doc_paths([b["path"] for b in blobs]):
        content = _fetch(path)
        if content:
            docs[path] = content[:MAX_FILE_BYTES]

    interesting: dict[str, str] = {}
    for b in blobs:
        if len(interesting) >= MAX_INTERESTING:
            break
        p = Path(b["path"])
        if p.name in MANIFEST_NAMES or b["path"] in manifests or p.name.startswith("."):
            continue
        if p.suffix in SOURCE_EXTS and INTERESTING_NAME.search(p.stem) and (
            b.get("size") or 0
        ) <= MAX_FILE_BYTES:
            content = _fetch(b["path"])
            if content:
                interesting[b["path"]] = content[:MAX_FILE_BYTES]

    todos = _scan_todos({**{"README": readme}, **manifests, **interesting})

    name = f"{owner}/{repo}"
    if branch:
        name += f"@{branch}"
    if prefix:
        name += f":/{prefix}"

    return RepoSignals(
        name=name,
        source=url,
        description=meta.get("description"),
        readme=readme,
        docs=docs,
        languages=languages,
        recent_commits=commits,
        pull_requests=prs,
        open_issues=issues,
        todos=todos,
        manifests=manifests,
        interesting_files=interesting,
        tree=tree,
    )


# ----------------------------------------------------------------- Local ----

FETCH_TIMEOUT = 90  # seconds; a hung remote must not stall the whole run


def _run_git(path: Path, *args: str, timeout: int = 15, env: Optional[dict] = None):
    """subprocess.run a git command in `path`; None on OSError/timeout."""
    try:
        return subprocess.run(
            ["git", "-C", str(path), *args],
            capture_output=True, encoding="utf-8", errors="replace",
            timeout=timeout, env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _update_local_repo(path: Path) -> Optional[str]:
    """Fetch and fast-forward a local checkout when — and only when — that is
    safe. Returns a one-line status, or None when `path` is not a git repo.

    The working copy is sacred: the merge runs only if the tree is clean, an
    upstream is configured, and HEAD is strictly behind it (a pure fast-
    forward). Anything else — dirty tree, diverged branch, offline fetch,
    missing upstream — logs one warning and leaves the checkout untouched;
    the caller reads it as-is. No failure here is ever fatal.
    """
    if not (path / ".git").exists():
        return None

    # Never prompt: an auth-gated or unreachable remote should fail fast,
    # not hang a scheduled run on a hidden credentials/hostkey question.
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_SSH_COMMAND"] = "ssh -oBatchMode=yes -oConnectTimeout=15"
    fetched = _run_git(path, "fetch", "--quiet", timeout=FETCH_TIMEOUT, env=env)
    if fetched is None or fetched.returncode != 0:
        log.warning(
            "%s: git fetch failed (offline?) — reading the current checkout as-is",
            path.name,
        )
        return "fetch failed"

    upstream = _run_git(path, "rev-parse", "--abbrev-ref", "@{u}")
    if upstream is None or upstream.returncode != 0:
        log.warning("%s: no upstream branch — reading the checkout as-is", path.name)
        return "no upstream"

    status = _run_git(path, "status", "--porcelain")
    clean = status is not None and status.returncode == 0 and not status.stdout.strip()
    ancestor = _run_git(path, "merge-base", "--is-ancestor", "HEAD", "@{u}")
    fast_forwardable = ancestor is not None and ancestor.returncode == 0
    if not (clean and fast_forwardable):
        behind = _run_git(path, "rev-list", "--count", "HEAD..@{u}")
        count = behind.stdout.strip() if behind and behind.returncode == 0 else "?"
        log.warning(
            "%s: local changes/diverged — reading as-is (%s commits behind origin)",
            path.name, count,
        )
        return f"not fast-forwarded ({count} commits behind)"

    merged = _run_git(path, "merge", "--ff-only", "--quiet", "@{u}")
    if merged is None or merged.returncode != 0:
        log.warning("%s: fast-forward failed — reading the checkout as-is", path.name)
        return "fast-forward failed"
    log.info("%s: fast-forwarded to upstream", path.name)
    return "updated"


def _git_log(path: Path) -> list[str]:
    try:
        res = subprocess.run(
            ["git", "-C", str(path), "log", "-n", str(MAX_COMMITS),
             "--date=short", "--pretty=format:%h %ad %s"],
            capture_output=True, encoding="utf-8", errors="replace", timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if res.returncode != 0:
        return []
    return res.stdout.splitlines()


def _walk_tree(root: Path) -> list[str]:
    """Collect relative file paths sorted by (depth, path), shallowest first,
    pruning excluded dirs and skipping symlinks so nothing outside the repo
    root is ever read and manifests at the top level always survive the cap."""
    entries: list[tuple[int, str]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in EXCLUDE_DIRS and not Path(dirpath, d).is_symlink()
        )
        for fname in filenames:
            full = Path(dirpath, fname)
            if full.is_symlink():
                continue
            rel = str(full.relative_to(root))
            entries.append((rel.count(os.sep), rel))
    entries.sort()
    return [rel for _, rel in entries[: MAX_TREE * 3]]


def _read_local(source: str, pull: bool = False) -> RepoSignals:
    root = Path(source).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Local repo path not found: {source}")

    if pull:
        _update_local_repo(root)

    rel_paths = _walk_tree(root)

    readme = ""
    candidates = [
        f for f in sorted(root.iterdir())
        if f.is_file() and not f.is_symlink() and f.name.lower().startswith("readme")
    ]
    candidates.sort(key=lambda f: (f.suffix.lower() != ".md", f.name.lower()))
    for candidate in candidates:
        try:
            readme = candidate.read_text(errors="replace")[:MAX_README]
            break
        except OSError as exc:
            log.warning("Could not read %s: %s", candidate, exc)

    ext_counts: dict[str, int] = {}
    for rel in rel_paths:
        lang = EXT_LANGUAGE.get(Path(rel).suffix)
        if lang:
            ext_counts[lang] = ext_counts.get(lang, 0) + 1
    languages = [l for l, _ in sorted(ext_counts.items(), key=lambda kv: -kv[1])[:5]]

    manifests: dict[str, str] = {}
    for rel in rel_paths:
        p = Path(rel)
        if p.name in MANIFEST_NAMES and len(p.parts) <= 2:
            try:
                manifests[rel] = (root / rel).read_text(errors="replace")[:MAX_FILE_BYTES]
            except OSError:
                pass

    docs: dict[str, str] = {}
    for rel in _select_doc_paths(rel_paths):
        try:
            docs[rel] = (root / rel).read_text(errors="replace")[:MAX_FILE_BYTES]
        except OSError:
            pass

    interesting: dict[str, str] = {}
    for rel in rel_paths:
        if len(interesting) >= MAX_INTERESTING:
            break
        p = Path(rel)
        if rel in manifests or p.name in MANIFEST_NAMES or p.name.startswith("."):
            continue
        if p.suffix in SOURCE_EXTS and INTERESTING_NAME.search(p.stem):
            full = root / rel
            try:
                if full.stat().st_size <= MAX_FILE_BYTES:
                    interesting[rel] = full.read_text(errors="replace")
            except OSError:
                pass

    todos = _scan_todos({**{"README": readme}, **manifests, **interesting})

    return RepoSignals(
        name=root.name,
        source=str(root),
        description=None,
        readme=readme,
        docs=docs,
        languages=languages,
        recent_commits=_git_log(root),
        pull_requests=[],
        open_issues=[],
        todos=todos,
        manifests=manifests,
        interesting_files=interesting,
        tree=rel_paths[:MAX_TREE],
    )


# ------------------------------------------------------------------ API -----

def read_repo(
    source: str,
    github_token: Optional[str] = None,
    session=None,
    pull: bool = False,
    token_for=None,
) -> RepoSignals:
    """`token_for(owner, repo, github_token)` may pick a better token per repo
    (e.g. the GitHub CLI account that can actually see it)."""
    if source.startswith(("http://", "https://", "git@")):
        if token_for is not None and session is None:
            owner, repo, _, _ = parse_github_url(source)
            github_token = token_for(owner, repo, github_token)
        return _read_github(source, github_token, session=session)
    return _read_local(source, pull=pull)


def read_repos(
    sources: list[str],
    github_token: Optional[str] = None,
    pull: bool = False,
    token_for=None,
) -> list[RepoSignals]:
    out: list[RepoSignals] = []
    for source in sources:
        try:
            out.append(read_repo(source, github_token, pull=pull, token_for=token_for))
        except Exception as exc:
            log.warning("Skipping repo %s: %s", source, exc)
    return out
