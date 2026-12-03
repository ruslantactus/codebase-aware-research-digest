"""GitHub accounts via the GitHub CLI (`gh`).

Lets the tool use the logins `gh` already holds on this machine instead of a
pasted token: list the signed-in accounts, list the repos each can see (for
the UI's repo picker), and pick the right account's token for a repo read.

Read-only by construction: every request here is a GET against
api.github.com. Tokens are fetched from `gh` on demand, held in memory for a
few minutes, never written to disk and never returned to the browser.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

import requests

log = logging.getLogger(__name__)

GITHUB_API = "https://api.github.com"
_GH_FALLBACK_PATHS = ("/opt/homebrew/bin/gh", "/usr/local/bin/gh", "/usr/bin/gh")
_TOKEN_TTL = 300.0  # seconds a gh token is reused before asking gh again
_REPOS_TTL = 120.0  # seconds the picker's repo list is reused
_MAX_REPO_PAGES = 20  # 100 repos per page

_lock = threading.Lock()
_token_cache: dict[str, tuple[float, str]] = {}
_repos_cache: Optional[tuple[float, dict]] = None
_repo_token_cache: dict[tuple[str, str], Optional[str]] = {}


def gh_path() -> Optional[str]:
    """The `gh` binary, or None. Checks the usual install spots too, because a
    launchd-started run has a bare PATH."""
    found = shutil.which("gh")
    if found:
        return found
    for candidate in _GH_FALLBACK_PATHS:
        if Path(candidate).is_file():
            return candidate
    return None


def _run_gh(*args: str) -> Optional[subprocess.CompletedProcess]:
    binary = gh_path()
    if binary is None:
        return None
    try:
        return subprocess.run(
            [binary, *args], capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("gh %s failed: %s", args[0] if args else "", exc)
        return None


def gh_logins() -> list[str]:
    """Logins signed in to github.com in `gh`, active account first."""
    proc = _run_gh("auth", "status", "--json", "hosts")
    if proc is not None and proc.returncode == 0:
        try:
            entries = json.loads(proc.stdout)["hosts"].get("github.com", [])
        except (ValueError, KeyError, AttributeError, TypeError):
            entries = []
        good = [e for e in entries if e.get("state") == "success" and e.get("login")]
        good.sort(key=lambda e: not e.get("active"))
        if good:
            return [e["login"] for e in good]
    # Older gh without --json: read the human-readable status.
    proc = _run_gh("auth", "status", "--hostname", "github.com")
    if proc is None:
        return []
    text = (proc.stdout or "") + (proc.stderr or "")
    return list(dict.fromkeys(re.findall(r"Logged in to github\.com (?:account|as) (\S+)", text)))


def gh_token(login: str) -> Optional[str]:
    """The token `gh` holds for one login (memory-cached briefly)."""
    now = time.monotonic()
    with _lock:
        hit = _token_cache.get(login)
        if hit and now - hit[0] < _TOKEN_TTL:
            return hit[1]
    proc = _run_gh("auth", "token", "--hostname", "github.com", "--user", login)
    token = proc.stdout.strip() if proc is not None and proc.returncode == 0 else ""
    if not token:
        return None
    with _lock:
        _token_cache[login] = (now, token)
    return token


def _headers(token: Optional[str]) -> dict:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "codebase-aware-research-digest/0.1",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _list_account_repos(token: str) -> list[dict]:
    """Every repo this token can see (owned, collaborator, organization)."""
    out: list[dict] = []
    for page in range(1, _MAX_REPO_PAGES + 1):
        resp = requests.get(
            f"{GITHUB_API}/user/repos",
            headers=_headers(token),
            params={"per_page": 100, "page": page, "sort": "pushed"},
            timeout=20,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"GitHub returned HTTP {resp.status_code}")
        batch = resp.json()
        if not isinstance(batch, list):
            raise RuntimeError("GitHub returned an unexpected response")
        out.extend(r for r in batch if isinstance(r, dict))
        if len(batch) < 100:
            break
    return out


def list_repos(refresh: bool = False) -> dict:
    """Repos visible to the gh accounts, merged and newest-push first:
    {"available", "accounts", "repos", "errors"}. A repo seen by several
    accounts appears once, with every login that can read it."""
    global _repos_cache
    now = time.monotonic()
    with _lock:
        if not refresh and _repos_cache and now - _repos_cache[0] < _REPOS_TTL:
            return _repos_cache[1]
    if gh_path() is None:
        return {"available": False, "accounts": [], "repos": [], "errors": []}
    logins = gh_logins()
    merged: dict[str, dict] = {}
    errors: list[str] = []
    for login in logins:
        token = gh_token(login)
        if not token:
            errors.append(f"{login}: no token from gh — run `gh auth login`")
            continue
        try:
            repos = _list_account_repos(token)
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            errors.append(f"{login}: {exc}")
            continue
        for repo in repos:
            full_name = repo.get("full_name")
            if not full_name:
                continue
            entry = merged.setdefault(full_name.lower(), {
                "full_name": full_name,
                "url": f"https://github.com/{full_name}",
                "private": bool(repo.get("private")),
                "archived": bool(repo.get("archived")),
                "fork": bool(repo.get("fork")),
                "description": repo.get("description") or "",
                "pushed_at": repo.get("pushed_at") or "",
                "accounts": [],
            })
            entry["accounts"].append(login)
    result = {
        "available": True,
        "accounts": logins,
        "repos": sorted(merged.values(), key=lambda r: r["pushed_at"], reverse=True),
        "errors": errors,
    }
    if not errors:  # never pin a partial list
        with _lock:
            _repos_cache = (now, result)
    return result


def token_for_repo(owner: str, repo: str, primary: Optional[str] = None) -> Optional[str]:
    """The token to read owner/repo with: `primary` (env var / saved token)
    when it can see the repo, otherwise the first gh account that can. With a
    single candidate there is nothing to choose, so no probe request is made."""
    key = (owner.lower(), repo.lower())
    with _lock:
        if key in _repo_token_cache:
            return _repo_token_cache[key] or primary
    candidates: list[str] = [primary] if primary else []
    for login in gh_logins() if gh_path() else []:
        token = gh_token(login)
        if token and token not in candidates:
            candidates.append(token)
    if len(candidates) <= 1:
        return candidates[0] if candidates else None
    chosen: Optional[str] = None
    for token in candidates:
        try:
            resp = requests.get(
                f"{GITHUB_API}/repos/{owner}/{repo}", headers=_headers(token), timeout=15
            )
        except requests.RequestException as exc:
            log.warning("GitHub access check failed for %s/%s: %s", owner, repo, exc)
            return primary or candidates[0]  # offline: don't cache a guess
        if resp.status_code == 200:
            chosen = token
            break
    with _lock:
        _repo_token_cache[key] = chosen
    return chosen or primary


def reset_caches() -> None:
    global _repos_cache
    with _lock:
        _token_cache.clear()
        _repo_token_cache.clear()
        _repos_cache = None
