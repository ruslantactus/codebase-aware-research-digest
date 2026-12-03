"""Local web UI backend: a FastAPI app served on 127.0.0.1 by `research-digest ui`.

All request state is derived from config files at request time (cheap reads).
Every /api/* endpoint accepts ?project=<name>, resolved through the projects
registry (<RESEARCH_DIGEST_HOME>/projects.json, default ~/.research-digest);
without it, requests hit the config the UI was launched with. The only
module-level state is RUN_STATE, which serializes the one background job
(pipeline run or profile rebuild) across all projects and buffers its log.
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import anthropic
import markdown as markdown_lib
import requests
import yaml
from fastapi import FastAPI
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import llm
from .config import (
    GITHUB_TOKEN_FILE,
    Config,
    ConfigError,
    load_config,
    stored_github_token,
)
from .llm import digest_home
from .memory import Memory
from .pipeline import RunCancelled, run_pipeline
from .profiler import get_profile, is_fresh, load_cached_profile
from .report import html_to_pdf, render_report_html
from . import github_accounts
from .repo_reader import read_repos
from .templates import CONFIG_TEMPLATE

STATIC_DIR = Path(__file__).parent / "static"

log = logging.getLogger(__name__)

# The exception families cli.main() turns into one-line messages; background
# jobs report the same families as "error: …" instead of dying silently.
_EXPECTED_ERRORS = (
    FileNotFoundError,
    ConfigError,
    requests.RequestException,
    llm.CredentialsError,
    anthropic.APIError,
    RuntimeError,
)


class UnknownProjectError(Exception):
    """?project= names a project absent from the registry."""


# digest_home (imported from llm) is the cross-project home: the projects
# registry, UI-created project dirs, consent.json and usage.jsonl all live there.


def _registry_path() -> Path:
    return digest_home() / "projects.json"


def _read_registry() -> list[dict]:
    """[{"name": …, "config_path": …}, …]; a missing/corrupt file reads as empty."""
    path = _registry_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    projects = data.get("projects") if isinstance(data, dict) else None
    if not isinstance(projects, list):
        return []
    return [p for p in projects if isinstance(p, dict)]


def _write_registry(projects: list[dict]) -> None:
    path = _registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"projects": projects}, indent=2), encoding="utf-8")


def _slugify(name: str) -> str:
    """'Robo Arm 2!' -> 'robo-arm-2' (runs of non-alphanumerics collapse to '-')."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


# --- usage log (subscription metering) -------------------------------------------

USAGE_WINDOW_HOURS = 5  # Anthropic's plan-limit window is a rolling 5 hours


def _usage_log_path() -> Path:
    return digest_home() / "usage.jsonl"


def _num(value) -> float:
    """A JSONL field that should be numeric; anything else counts as 0."""
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def _empty_agg(by_model: bool = True) -> dict:
    agg = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    if by_model:
        agg["by_model"] = {}
    return agg


def _add_entry(agg: dict, entry: dict) -> None:
    agg["calls"] += 1
    agg["input_tokens"] += int(_num(entry.get("input_tokens")))
    agg["output_tokens"] += int(_num(entry.get("output_tokens")))
    agg["cost_usd"] += float(_num(entry.get("cost_usd")))
    by_model = agg.get("by_model")
    if by_model is not None:
        model = str(entry.get("model") or "unknown")
        _add_entry(by_model.setdefault(model, _empty_agg(by_model=False)), entry)


def _usage_entries(lines) -> list[dict]:
    """Parse JSONL lines into dict entries; malformed lines are skipped."""
    entries = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            entries.append(data)
    return entries


def _read_usage_lines() -> list[str]:
    path = _usage_log_path()
    if not path.exists():
        return []
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []


def _entry_ts(entry: dict) -> Optional[datetime]:
    """The entry's timestamp as an aware UTC datetime, or None when unusable."""
    try:
        ts = datetime.fromisoformat(str(entry.get("ts") or ""))
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _usage_line_count() -> int:
    return len(_read_usage_lines())


def _usage_since(start_line: int) -> Optional[dict]:
    """AGG-lite of usage lines appended after start_line; None when no log exists."""
    if not _usage_log_path().exists():
        return None
    agg = _empty_agg(by_model=False)
    for entry in _usage_entries(_read_usage_lines()[start_line:]):
        _add_entry(agg, entry)
    return agg


class RunState:
    """At most one background job at a time, with a captured log buffer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self.lines: list[str] = []
        self.result: Optional[str] = None
        self.project: Optional[str] = None  # which project the buffered log is for
        self.usage_start: Optional[int] = None  # usage-log line count at job start
        self.usage: Optional[dict] = None  # AGG-lite delta once the job completes
        self.cancel = threading.Event()  # stop request for the current job

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    @property
    def stopping(self) -> bool:
        """A stop has been requested for the still-running job."""
        return self.running and self.cancel.is_set()

    def start(self, name: str, job, project: Optional[str] = None) -> bool:
        """Run `job` on a daemon thread; False when a job is already running."""
        with self._lock:
            if self.running:
                return False
            self.lines = []
            self.result = None
            self.project = project
            self.usage_start = _usage_line_count()
            self.usage = None
            self.cancel = threading.Event()  # fresh flag; stops never leak forward
            self.thread = threading.Thread(target=job, name=name, daemon=True)
            self.thread.start()
            return True


RUN_STATE = RunState()


class _BufferHandler(logging.Handler):
    """Appends formatted records to a shared line buffer (RUN_STATE.lines)."""

    def __init__(self, lines: list[str]):
        super().__init__(level=logging.INFO)
        self.lines = lines
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.lines.append(self.format(record))
        except Exception:  # never let log formatting kill the run
            self.handleError(record)


def _run_captured(state: RunState, job) -> None:
    """Run `job` with the research_digest logger tree teed into state.lines,
    landing its outcome in state.result ("ok: …" / "error: …")."""
    logger = logging.getLogger("research_digest")
    handler = _BufferHandler(state.lines)
    prev_level = logger.level
    logger.addHandler(handler)
    if logger.getEffectiveLevel() > logging.INFO:
        logger.setLevel(logging.INFO)  # uvicorn may leave the root at WARNING
    try:
        state.result = job()
    except RunCancelled as exc:
        state.result = "cancelled: " + " ".join(str(exc).split())
    except _EXPECTED_ERRORS as exc:
        state.result = "error: " + " ".join(str(exc).split())
    except Exception as exc:  # unexpected — still surface one line, not silence
        state.result = f"error: {type(exc).__name__}: " + " ".join(str(exc).split())
    finally:
        logger.removeHandler(handler)
        logger.setLevel(prev_level)
        if state.usage_start is not None:
            state.usage = _usage_since(state.usage_start)


# --- in-app daily scheduler ------------------------------------------------------

SCHEDULER_TICK_SECONDS = 60


def _ran_today(config: Config, today) -> bool:
    """True when any digest for `today` already exists in the output dir."""
    out = Path(config.delivery.output_dir)
    if not out.exists():
        return False
    prefix = today.isoformat()
    return any(p.stem.startswith(prefix) for p in out.glob("*.md"))


_WEEKDAYS = [
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"
]


class DailyScheduler:
    """Runs the launch project's digest at schedule.daily_at — every day, or
    once a week on schedule.weekday when schedule.frequency is "weekly".

    A daemon thread re-evaluates roughly every minute, but the decision lives
    in tick() so tests drive it directly with an injected clock and trigger.
    Catch-up is deliberate: any tick at-or-after today's daily_at fires when
    today has no digest yet, so a server started at 09:00 with daily_at 07:30
    runs immediately (weekly schedules only catch up on their weekday).
    "Ran today" is derived from the digest files on disk (restart-proof), plus
    an in-memory mark after a fire so an in-flight run that hasn't written its
    file yet is not re-triggered.
    """

    def __init__(self, config_path: Path, trigger) -> None:
        self.config_path = Path(config_path)
        self.trigger = trigger  # () -> bool; False when the run slot is busy
        self.fired_on = None  # date of the last scheduler-started run
        self.warned_on = None  # date of the last missing-consent warning
        self._thread: Optional[threading.Thread] = None

    def tick(self, now: Optional[datetime] = None) -> bool:
        """One scheduler evaluation; True when a run was started."""
        now = now if now is not None else datetime.now()  # wall clock, local
        config = load_config(self.config_path)
        daily_at = config.schedule.daily_at
        if not daily_at:
            return False
        if (
            config.schedule.frequency == "weekly"
            and _WEEKDAYS[now.weekday()] != config.schedule.weekday
        ):
            return False
        hour, minute = (int(part) for part in daily_at.split(":"))
        if now < now.replace(hour=hour, minute=minute, second=0, microsecond=0):
            return False
        today = now.date()
        if self.fired_on == today or _ran_today(config, today):
            return False
        if not llm.has_consent() and llm.would_use_claude_code(config):
            if self.warned_on != today:  # once per day, not once per minute
                self.warned_on = today
                log.warning(
                    "Scheduled run for %s skipped: consent to use the Claude Code "
                    "login has not been granted — run `research-digest consent` "
                    "or use the UI's consent dialog",
                    config.project.name,
                )
            return False
        if not self.trigger():
            return False  # run slot busy — retry on the next tick
        self.fired_on = today
        return True

    def start(self) -> None:
        """Start the daemon thread; a no-op when it is already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._loop, name="daily-scheduler", daemon=True
        )
        self._thread.start()

    def _loop(self) -> None:
        while True:
            try:
                self.tick()
            except Exception:  # a broken tick must never kill the scheduler
                log.exception("Scheduler tick failed; retrying next tick")
            time.sleep(SCHEDULER_TICK_SECONDS)


# --- request/response bodies ---------------------------------------------------


class RunRequest(BaseModel):
    refresh_profile: bool = False


class RateRequest(BaseModel):
    arxiv_id: str
    verdict: Literal["up", "down", "adopted", "clear"]  # clear = undo the rating
    note: Optional[str] = None


class ConfigBody(BaseModel):
    yaml: str


class ConfigValuesBody(BaseModel):
    values: dict[str, Any]


class ProjectCreateRequest(BaseModel):
    name: str
    description: str = ""
    repos: list[str] = Field(default_factory=list)  # empty = seed-only mode, valid
    categories: list[str] = Field(default_factory=list)


class ProjectRenameRequest(BaseModel):
    name: str


class GithubTokenBody(BaseModel):
    token: str


class ReposBody(BaseModel):
    repos: list[str] = Field(max_length=200)


def _mask_token(token: str) -> str:
    """'github_pat…wxyz' — enough to recognize, never enough to use."""
    if len(token) <= 12:
        return "•••"
    return f"{token[:7]}…{token[-4:]}"


def _write_github_token(token: str) -> None:
    """Owner-only (0600) single-line file under the digest home."""
    home = digest_home()
    home.mkdir(parents=True, exist_ok=True)
    path = home / GITHUB_TOKEN_FILE
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(token + "\n")
    os.chmod(path, 0o600)  # tighten a pre-existing file too


def _verify_github_token(token: str) -> tuple[bool, str]:
    """Check the token against GitHub before saving. Returns (ok, detail).
    Network trouble does not block saving — verification is best-effort;
    only an explicit 401/403 from GitHub rejects the token."""
    try:
        resp = requests.get(
            "https://api.github.com/user",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
            },
            timeout=10,
        )
    except requests.RequestException:
        return True, "saved — could not reach GitHub to verify it right now"
    if resp.status_code == 200:
        try:
            login = resp.json().get("login") or "unknown"
        except ValueError:
            login = "unknown"
        return True, f"verified — authenticated as {login}"
    if resp.status_code in (401, 403):
        return False, (
            "GitHub rejected this token — check that it was copied completely "
            "and has not expired"
        )
    return True, f"saved — GitHub verification returned HTTP {resp.status_code}"


def _set_yaml_scalar(text: str, section: str, key: str, rendered: str) -> str:
    """Rewrite one `section.key` scalar textually so the config's comments and
    formatting survive (a yaml round-trip would drop them). The caller must
    re-validate the result through load_config before anything lands on disk."""
    lines = text.splitlines()
    out: list[str] = []
    i, done = 0, False
    while i < len(lines):
        line = lines[i]
        out.append(line)
        if not done and re.match(rf"^{re.escape(section)}\s*:\s*(#.*)?$", line):
            # Scan the block (indented or blank lines) for the key's line.
            j = i + 1
            key_idx = None
            while j < len(lines) and (not lines[j].strip() or lines[j][:1] in " \t"):
                if key_idx is None and re.match(rf"^\s+{re.escape(key)}\s*:", lines[j]):
                    key_idx = j
                j += 1
            if key_idx is not None:
                indent = re.match(r"^(\s+)", lines[key_idx]).group(1)
                for k in range(i + 1, j):
                    out.append(f"{indent}{key}: {rendered}" if k == key_idx else lines[k])
            else:
                out.append(f"  {key}: {rendered}")
                out.extend(lines[i + 1 : j])
            i, done = j, True
            continue
        i += 1
    if not done:  # section absent — the value was a pure default until now
        out = [f"{section}:", f"  {key}: {rendered}", ""] + lines
    return "\n".join(out) + ("\n" if text.endswith("\n") or not text else "")


def _set_yaml_repos(text: str, repos: list[str]) -> str:
    """Rewrite the top-level `repos:` list textually (comments elsewhere in
    the file survive). The caller re-validates through load_config."""
    block = ["repos:"] + [f"  - {json.dumps(r, ensure_ascii=False)}" for r in repos]
    if not repos:
        block = ["repos: []"]
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not re.match(r"^repos\s*:", line):
            continue
        j = i + 1
        # The old list: indented lines, "- item" lines at column 0, and blank
        # lines between them. A comment ends it (it documents what follows).
        while j < len(lines) and (
            lines[j][:1] in (" ", "\t") or re.match(r"^-(\s|$)", lines[j])
        ):
            j += 1
        lines[i:j] = block + ([""] if j < len(lines) and lines[j].strip() else [])
        break
    else:
        lines = lines + ([""] if lines and lines[-1].strip() else []) + block
    return "\n".join(lines) + "\n"


# Settings the UI's Tuning panel may write, with server-side validation.
_TUNABLES: dict[str, dict] = {
    "arxiv.lookback_days": {"kind": "int", "min": 1, "max": 30},
    "arxiv.max_results": {"kind": "int", "min": 50, "max": 2000},
    "sources.hf_daily_papers": {"kind": "bool"},
    "filter.triage_threshold": {"kind": "int", "min": 0, "max": 10},
    "filter.min_relevance": {"kind": "int", "min": 0, "max": 10},
    "filter.min_actionability": {"kind": "int", "min": 0, "max": 10},
    "filter.max_items": {"kind": "int", "min": 1, "max": 20},
    "models.backend": {"kind": "enum", "choices": ["auto", "api", "claude-code"]},
    "profile.max_age_hours": {"kind": "int", "min": 1, "max": 168},
    "profile.pull_repos": {"kind": "bool"},
    "schedule.daily_at": {"kind": "time"},  # "HH:MM"; null/"" disables
    "schedule.frequency": {"kind": "enum", "choices": ["daily", "weekly"]},
    "schedule.weekday": {
        "kind": "enum",
        "choices": [
            "monday", "tuesday", "wednesday", "thursday", "friday",
            "saturday", "sunday",
        ],
    },
}


def _validated_atomic_save(target: Path, text: str, check=None) -> Optional[str]:
    """Write `text` to `target` only if it passes load_config — via a temp
    file in the same directory plus os.replace, so the save is atomic and a
    half-write is impossible. `check(config)` may veto with an error message.
    Returns None on success, else a human-readable error."""
    tmp_dir = tempfile.mkdtemp(dir=target.parent, prefix=".config-check-")
    tmp = Path(tmp_dir) / target.name
    try:
        tmp.write_text(text, encoding="utf-8")
        try:
            config = load_config(tmp)
        except ConfigError as exc:
            return " ".join(str(exc).split()).replace(str(tmp), target.name)
        if check is not None:
            error = check(config)
            if error:
                return error
        os.replace(tmp, target)
        return None
    finally:
        try:
            tmp.unlink(missing_ok=True)
            os.rmdir(tmp_dir)
        except OSError:
            pass


def _render_tunable(dotted: str, value) -> str:
    """Validate one tunable and return its YAML scalar text; ValueError with a
    human message otherwise."""
    spec = _TUNABLES[dotted]
    kind = spec["kind"]
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("must be a whole number")
        if not spec["min"] <= value <= spec["max"]:
            raise ValueError(f"must be between {spec['min']} and {spec['max']}")
        return str(value)
    if kind == "bool":
        if not isinstance(value, bool):
            raise ValueError("must be true or false")
        return "true" if value else "false"
    if kind == "enum":
        if value not in spec["choices"]:
            raise ValueError("must be one of: " + ", ".join(spec["choices"]))
        return json.dumps(value)
    # time
    if value in (None, ""):
        return "null"
    if not isinstance(value, str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
        raise ValueError('must be a 24-hour "HH:MM" time')
    return json.dumps(value)


# --- digest file listing --------------------------------------------------------


def _stem_sort_key(stem: str) -> tuple[str, int]:
    """'2026-07-06' -> ('2026-07-06', 1); '2026-07-06-2' -> ('2026-07-06', 2)."""
    date_part, rerun = stem[:10], stem[10:]
    n = int(rerun[1:]) if rerun.startswith("-") and rerun[1:].isdigit() else 1
    return (date_part, n)


def _read_digest_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _digest_entries(config: Config) -> list[dict]:
    out = Path(config.delivery.output_dir)
    entries = []
    for md_file in out.glob("*.md") if out.exists() else []:
        stem = md_file.stem
        json_path = md_file.with_suffix(".json")
        data = _read_digest_json(json_path)
        entries.append(
            {
                "name": stem,
                "date": (data or {}).get("run_date") or stem[:10],
                "kept": len(data["items"]) if data and isinstance(data.get("items"), list) else None,
                "scanned": (data or {}).get("papers_scanned"),
                "has_json": json_path.exists(),
            }
        )
    entries.sort(key=lambda e: _stem_sort_key(e["name"]), reverse=True)
    return entries


def _timeline_days(config: Config) -> list[dict]:
    """One entry per run date, newest first, merged across same-day reruns."""
    out = Path(config.delivery.output_dir)
    if not out.exists():
        return []

    # Structured digests, grouped by run_date. Within a date, files are kept
    # in stem order ('<date>' < '<date>-2' < …) so later reruns override.
    parsed: dict[str, dict] = {}  # stem -> digest json
    json_stems: dict[str, list[str]] = {}  # date -> stems, ascending
    for path in sorted(out.glob("*.json"), key=lambda p: _stem_sort_key(p.stem)):
        data = _read_digest_json(path)
        if data is None:
            continue
        date = data.get("run_date") or path.stem[:10]
        parsed[path.stem] = data
        json_stems.setdefault(date, []).append(path.stem)

    days: list[dict] = []
    for date, stems in json_stems.items():
        merged: dict[str, dict] = {}  # arxiv_id -> item; later files win
        for stem in stems:
            items = parsed[stem].get("items")
            for i, item in enumerate(items if isinstance(items, list) else []):
                if not isinstance(item, dict):
                    continue
                item = dict(item, digest_name=stem)
                paper = item.get("paper")
                key = (paper or {}).get("arxiv_id") or f"{stem}:{i}"
                merged[key] = item
        days.append(
            {
                "date": date,
                "scanned": parsed[stems[-1]].get("papers_scanned"),
                "kept": len(merged),
                "items": list(merged.values()),
                "legacy_html": None,
            }
        )

    # Legacy digests: .md files with no .json sibling, grouped by stem date;
    # the latest-suffix one per date is rendered. A date that already has
    # structured entries ignores its stray legacy .mds — the json wins.
    legacy: dict[str, Path] = {}  # date -> latest-suffix md (ascending scan)
    for md in sorted(out.glob("*.md"), key=lambda p: _stem_sort_key(p.stem)):
        if not md.with_suffix(".json").exists():
            legacy[md.stem[:10]] = md
    for date, md in legacy.items():
        if date in json_stems:
            continue
        days.append(
            {
                "date": date,
                "scanned": None,
                "kept": None,
                "items": [],
                "legacy_html": markdown_lib.markdown(md.read_text(encoding="utf-8")),
            }
        )

    days.sort(key=lambda d: d["date"], reverse=True)
    return days


# --- app factory ----------------------------------------------------------------


def create_app(config_path: Path, start_scheduler: bool = True) -> FastAPI:
    """Build the app. start_scheduler=False skips the daily-scheduler thread
    (tests exercise DailyScheduler.tick directly instead)."""
    config_path = Path(config_path)
    app = FastAPI(title="research-digest", docs_url=None, redoc_url=None)

    # Make sure the launch project is registered — reconciled by *path*, not
    # just name. Renaming a project by editing its yaml while the server was
    # down used to append a doppelgänger entry for the same config file; here
    # the existing entry is renamed instead, and duplicates collapse.
    launch_config = load_config(config_path)
    launch_name = launch_config.project.name
    launch_resolved = config_path.expanduser().resolve()

    def _entry_resolved(entry: dict) -> Path:
        raw = Path(str(entry.get("config_path", ""))).expanduser()
        try:
            return raw.resolve()
        except OSError:
            return raw

    registry = _read_registry()
    reconciled: list[dict] = []
    seen_paths: set = set()
    found_launch = False
    for entry in registry:
        resolved = _entry_resolved(entry)
        if resolved == launch_resolved:
            if found_launch:
                continue  # a duplicate entry for the launch config
            found_launch = True
            entry = {"name": launch_name, "config_path": str(launch_resolved)}
        elif resolved in seen_paths:
            continue  # a duplicate entry for some other config
        seen_paths.add(resolved)
        reconciled.append(entry)
    # Register the launch config — unless its name already belongs to another
    # path, in which case the registry is left alone and the launch entry is
    # simply authoritative for that name at runtime (_resolve_config_path
    # checks the launch name first).
    if not found_launch and not any(
        entry.get("name") == launch_name for entry in reconciled
    ):
        reconciled.append({"name": launch_name, "config_path": str(launch_resolved)})
    if reconciled != registry:
        _write_registry(reconciled)

    @app.exception_handler(UnknownProjectError)
    def _unknown_project_handler(request, exc):
        return JSONResponse(status_code=404, content={"error": "unknown project"})

    def _resolve_config_path(project: Optional[str]) -> Path:
        """?project= -> config path via the registry; None -> the launch config."""
        if project is None or project == launch_name:
            return config_path
        for entry in _read_registry():
            if entry.get("name") == project:
                return Path(entry.get("config_path", ""))
        raise UnknownProjectError(project)

    def _config(project: Optional[str] = None) -> Config:
        return load_config(_resolve_config_path(project))

    # -- read-side API ----------------------------------------------------

    def _schedule_status() -> dict:
        """The launch project's schedule, re-read so config edits show up."""
        config = load_config(config_path)
        return {
            "daily_at": config.schedule.daily_at,
            "frequency": config.schedule.frequency,
            "weekday": config.schedule.weekday,
            "ran_today": _ran_today(config, datetime.now().date()),
        }

    @app.get("/api/status")
    def api_status(project: Optional[str] = None):
        config = _config(project)
        profile = load_cached_profile(config.state_dir)
        entries = _digest_entries(config)
        return {
            "project": config.project.name,
            "running": RUN_STATE.running,
            "last_digest_date": entries[0]["date"] if entries else None,
            "profile_generated_at": (
                profile.generated_at.isoformat() if profile else None
            ),
            "profile_fresh": bool(
                profile
                and is_fresh(profile, config.profile.max_age_hours, config.repos)
            ),
            "schedule": _schedule_status(),
            "repos": list(config.repos),
        }

    @app.get("/api/digests")
    def api_digests(project: Optional[str] = None):
        return _digest_entries(_config(project))

    @app.get("/api/timeline")
    def api_timeline(project: Optional[str] = None):
        return {"days": _timeline_days(_config(project))}

    @app.get("/api/digest/{name}")
    def api_digest(name: str, project: Optional[str] = None):
        # Digest names are file stems inside output_dir — never path fragments.
        if "/" in name or "\\" in name or ".." in name:
            return JSONResponse(status_code=404, content={"error": "unknown digest"})
        md_path = Path(_config(project).delivery.output_dir) / f"{name}.md"
        if not md_path.exists():
            return JSONResponse(status_code=404, content={"error": "unknown digest"})
        return {
            "name": name,
            "html": markdown_lib.markdown(md_path.read_text(encoding="utf-8")),
            "digest": _read_digest_json(md_path.with_suffix(".json")),
        }

    @app.get("/api/report/{date}")
    def api_report(date: str, project: Optional[str] = None, format: Optional[str] = None):
        """Peer-shareable report of one day's merged recommendations. PDF when
        Chrome can render it (attachment); plain HTML otherwise or with
        ?format=html."""
        config = _config(project)
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            return JSONResponse(status_code=404, content={"error": "unknown report"})
        day = next((d for d in _timeline_days(config) if d["date"] == date), None)
        if day is None or not day.get("items"):
            return JSONResponse(
                status_code=404,
                content={"error": "no structured digest for this date"},
            )
        html_text = render_report_html(day, config.project.name)
        if format != "html":
            pdf = html_to_pdf(html_text)
            if pdf is not None:
                return Response(
                    content=pdf,
                    media_type="application/pdf",
                    headers={
                        "Content-Disposition":
                            f'attachment; filename="digest-report-{date}.pdf"'
                    },
                )
        return HTMLResponse(
            content=html_text,
            headers={
                "Content-Disposition": f'inline; filename="digest-report-{date}.html"'
            },
        )

    @app.get("/api/profile")
    def api_profile(project: Optional[str] = None):
        config = _config(project)
        profile = load_cached_profile(config.state_dir)
        return {
            "profile": profile.model_dump(mode="json") if profile else None,
            "fresh": bool(
                profile
                and is_fresh(profile, config.profile.max_age_hours, config.repos)
            ),
        }

    @app.get("/api/memory")
    def api_memory(project: Optional[str] = None):
        memory = Memory.load(_config(project).state_dir)
        return {
            "seen_count": memory.seen_count,
            "feedback": memory.recent_feedback().splitlines(),
            "adopted": memory.adopted_papers(),
        }

    # -- projects registry --------------------------------------------------

    @app.get("/api/projects")
    def api_projects():
        projects = []
        for entry in _read_registry():
            name = entry.get("name")
            path = str(config_path) if name == launch_name else entry.get("config_path")
            projects.append({"name": name, "config_path": path})
        return {"active_default": launch_name, "projects": projects}

    @app.post("/api/projects")
    def api_projects_create(body: ProjectCreateRequest):
        def bad(message: str):
            return JSONResponse(status_code=400, content={"error": message})

        name = body.name.strip()
        if not name:
            return bad("project name is empty")
        if "/" in name or "\\" in name:
            return bad("project name may not contain path separators")
        slug = _slugify(name)
        if not slug:
            return bad("project name needs at least one letter or digit")
        registry = _read_registry()
        if name == launch_name or any(e.get("name") == name for e in registry):
            return bad(f"project '{name}' is already registered")
        project_dir = digest_home() / "projects" / slug
        config_file = project_dir / "config.yaml"
        if config_file.exists():  # distinct name, colliding slug
            return bad(f"a project already lives at {project_dir}")

        # Start from the commented starter template so the created file stays
        # self-documenting; mutate the parsed yaml rather than the text.
        data = yaml.safe_load(CONFIG_TEMPLATE)
        data["project"]["name"] = name
        data["project"]["description"] = body.description
        data["repos"] = list(body.repos)
        data["arxiv"]["categories"] = list(body.categories)
        data["state_dir"] = str(project_dir / ".digest_state")
        data["delivery"]["output_dir"] = str(project_dir / "digests")
        project_dir.mkdir(parents=True, exist_ok=True)
        config_file.write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        registry.append({"name": name, "config_path": str(config_file)})
        _write_registry(registry)
        return {"ok": True, "name": name}

    @app.post("/api/project/rename")
    def api_project_rename(body: ProjectRenameRequest, project: Optional[str] = None):
        """Rename the resolved project: rewrites project.name in its config
        (comments preserved), updates the registry, and — when the launch
        project is renamed — the in-memory launch name, so ?project= keeps
        resolving without a server restart."""
        nonlocal launch_name

        def bad(message: str):
            return JSONResponse(status_code=400, content={"error": message})

        target = _resolve_config_path(project)
        old_name = load_config(target).project.name
        new_name = body.name.strip()
        if not new_name:
            return bad("project name is empty")
        if "/" in new_name or "\\" in new_name:
            return bad("project name may not contain path separators")
        if new_name == old_name:
            return {"ok": True, "name": new_name}
        taken = {e.get("name") for e in _read_registry()} | {launch_name}
        if new_name in taken - {old_name}:
            return bad(f"project '{new_name}' is already registered")

        # Textual rewrite, verified through the real loader before an atomic
        # replace — and the new name must actually have taken effect.
        new_text = _set_yaml_scalar(
            target.read_text(encoding="utf-8"), "project", "name", json.dumps(new_name)
        )
        rewrite_failed = (
            "could not rewrite this config automatically — rename it "
            "in Settings by editing project.name"
        )
        error = _validated_atomic_save(
            target, new_text,
            check=lambda cfg: None if cfg.project.name == new_name else rewrite_failed,
        )
        if error is not None:
            return bad(rewrite_failed)

        registry = _read_registry()
        for entry in registry:
            if entry.get("name") == old_name:
                entry["name"] = new_name
        _write_registry(registry)
        if old_name == launch_name:
            launch_name = new_name
        return {"ok": True, "name": new_name}

    # -- consent and usage (account-wide, not project-scoped) ----------------

    @app.get("/api/consent")
    def api_consent():
        granted_at = llm.consent_granted_at()
        return {"granted": granted_at is not None, "granted_at": granted_at}

    @app.post("/api/consent")
    def api_consent_post():
        llm.grant_consent()
        return {"ok": True}

    # -- GitHub token (account-wide; Settings → GitHub access) --------------

    @app.get("/api/github-token")
    def api_github_token(project: Optional[str] = None):
        """Status only — the full token is never returned."""
        config = _config(project)
        env_token = os.environ.get(config.github_token_env) or None
        stored = stored_github_token()
        active = env_token or stored
        return {
            "set": active is not None,
            "source": "env" if env_token else ("stored" if stored else None),
            "env_var": config.github_token_env,
            "stored": stored is not None,
            "masked": _mask_token(active) if active else None,
        }

    @app.put("/api/github-token")
    def api_github_token_put(body: GithubTokenBody):
        token = body.token.strip()
        if not token:
            return JSONResponse(status_code=400, content={"error": "token is empty"})
        if any(c.isspace() for c in token):
            return JSONResponse(
                status_code=400,
                content={"error": "token contains whitespace — check the copy/paste"},
            )
        ok, detail = _verify_github_token(token)
        if not ok:
            return JSONResponse(status_code=400, content={"error": detail})
        _write_github_token(token)
        return {"ok": True, "detail": detail, "masked": _mask_token(token)}

    @app.delete("/api/github-token")
    def api_github_token_delete():
        try:
            (digest_home() / GITHUB_TOKEN_FILE).unlink(missing_ok=True)
        except OSError as exc:
            return JSONResponse(status_code=500, content={"error": str(exc)})
        return {"ok": True}

    # -- GitHub CLI accounts + the project's repo list ----------------------

    @app.get("/api/github/repos")
    def api_github_repos(refresh: bool = False):
        """Repos the `gh` logins on this machine can see — feeds the picker.
        Tokens stay server-side; only names and descriptions are returned."""
        return github_accounts.list_repos(refresh=refresh)

    @app.put("/api/repos")
    def api_repos_put(body: ReposBody, project: Optional[str] = None):
        repos: list[str] = []
        for raw in body.repos:
            item = raw.strip()
            if not item or item in repos:
                continue
            if "\n" in item or "\r" in item or len(item) > 500:
                return JSONResponse(
                    status_code=400, content={"error": f"not a valid repo entry: {item[:60]}"}
                )
            repos.append(item)
        target = _resolve_config_path(project)
        text = _set_yaml_repos(target.read_text(encoding="utf-8"), repos)
        error = _validated_atomic_save(
            target, text,
            check=lambda cfg: None if list(cfg.repos) == repos else "could not rewrite the repos list",
        )
        if error is not None:
            return JSONResponse(status_code=400, content={"error": error})
        return {"ok": True, "repos": repos}

    def _consent_blocked(config: Config) -> Optional[JSONResponse]:
        """403 when the job would run on the Claude Code login without consent."""
        if not llm.has_consent() and llm.would_use_claude_code(config):
            return JSONResponse(status_code=403, content={"error": "consent required"})
        return None

    @app.get("/api/usage")
    def api_usage():
        now = datetime.now(timezone.utc)
        window_start = now - timedelta(hours=USAGE_WINDOW_HOURS)
        window, today, all_time = _empty_agg(), _empty_agg(), _empty_agg()
        by_project: dict[str, dict] = {}
        for entry in _usage_entries(_read_usage_lines()):
            ts = _entry_ts(entry)
            if ts is None:
                continue
            _add_entry(all_time, entry)
            if ts >= window_start:
                _add_entry(window, entry)
            if ts.date() == now.date():
                _add_entry(today, entry)
            name = str(entry.get("project") or "unknown")
            _add_entry(by_project.setdefault(name, _empty_agg(by_model=False)), entry)
        return {
            "window_hours": USAGE_WINDOW_HOURS,
            "window": window,
            "today": today,
            "all_time": all_time,
            "by_project": by_project,
            "note": (
                "Counts this tool's own consumption only; interactive Claude Code "
                "shares the same plan window — run /usage inside Claude Code for "
                "the plan-wide gauge."
            ),
        }

    # -- background jobs ---------------------------------------------------

    def _start_pipeline_run(
        run_config_path: Path, project_name: str, refresh_profile: bool = False
    ) -> bool:
        """Kick off a pipeline run in the shared slot; False when it's busy.
        Shared by POST /api/run and the daily scheduler."""

        def job() -> str:
            config = load_config(run_config_path)
            path = run_pipeline(
                config,
                refresh_profile=refresh_profile,
                stop_requested=RUN_STATE.cancel.is_set,
            )
            return f"ok: {path}" if path else "ok: no digest written"

        return RUN_STATE.start(
            "digest-run", lambda: _run_captured(RUN_STATE, job), project=project_name
        )

    @app.post("/api/run")
    def api_run(body: Optional[RunRequest] = None, project: Optional[str] = None):
        refresh_profile = body.refresh_profile if body else False
        run_config_path = _resolve_config_path(project)
        run_config = load_config(run_config_path)
        blocked = _consent_blocked(run_config)
        if blocked is not None:
            return blocked
        if not _start_pipeline_run(
            run_config_path, run_config.project.name, refresh_profile
        ):
            return JSONResponse(status_code=409, content={"error": "run in progress"})
        return JSONResponse(status_code=202, content={"started": True})

    @app.post("/api/profile/refresh")
    def api_profile_refresh(project: Optional[str] = None):
        run_config_path = _resolve_config_path(project)
        run_config = load_config(run_config_path)
        project_name = run_config.project.name
        blocked = _consent_blocked(run_config)
        if blocked is not None:
            return blocked

        def job() -> str:
            config = load_config(run_config_path)
            backend = llm.get_backend(config)
            get_profile(
                backend,
                config,
                lambda: read_repos(
                    config.repos, config.github_token(), pull=config.profile.pull_repos,
                    token_for=github_accounts.token_for_repo,
                ),
                force_refresh=True,
            )
            return "ok: profile rebuilt"

        if not RUN_STATE.start(
            "profile-refresh", lambda: _run_captured(RUN_STATE, job), project=project_name
        ):
            return JSONResponse(status_code=409, content={"error": "run in progress"})
        return JSONResponse(status_code=202, content={"started": True})

    @app.post("/api/run/stop")
    def api_run_stop(project: Optional[str] = None):
        """Request a stop of the in-flight job. Cancellation is cooperative:
        pipeline runs abort at the next stage boundary (the stage currently
        talking to the model finishes first); profile rebuilds are one LLM
        call and simply run to completion."""
        _resolve_config_path(project)  # only to 404 on unknown names
        if not RUN_STATE.running:
            return JSONResponse(status_code=409, content={"error": "no run in progress"})
        RUN_STATE.cancel.set()
        return JSONResponse(status_code=202, content={"stopping": True})

    @app.get("/api/run/log")
    def api_run_log(project: Optional[str] = None):
        _resolve_config_path(project)  # only to 404 on unknown names
        return {
            "running": RUN_STATE.running,
            "stopping": RUN_STATE.stopping,  # stop requested, job winding down
            "lines": list(RUN_STATE.lines),
            "result": RUN_STATE.result,
            "project": RUN_STATE.project,
            "usage": RUN_STATE.usage,  # AGG-lite delta; null while running/no log
        }

    # -- feedback and config ------------------------------------------------

    @app.post("/api/rate")
    def api_rate(body: RateRequest, project: Optional[str] = None):
        memory = Memory.load(_config(project).state_dir)
        if body.verdict == "clear":
            removed = memory.remove_ratings(body.arxiv_id)
            memory.save()
            return {"ok": True, "removed": removed}
        memory.add_rating(body.arxiv_id, body.verdict, note=body.note or "")
        memory.save()
        return {"ok": True}

    @app.get("/api/config")
    def api_config(project: Optional[str] = None):
        return {"yaml": _resolve_config_path(project).read_text(encoding="utf-8")}

    @app.get("/api/config/values")
    def api_config_values(project: Optional[str] = None):
        """Current values of the Tuning panel's settings."""
        config = _config(project)
        return {
            "values": {
                "arxiv.lookback_days": config.arxiv.lookback_days,
                "arxiv.max_results": config.arxiv.max_results,
                "sources.hf_daily_papers": config.sources.hf_daily_papers,
                "filter.triage_threshold": config.filter.triage_threshold,
                "filter.min_relevance": config.filter.min_relevance,
                "filter.min_actionability": config.filter.min_actionability,
                "filter.max_items": config.filter.max_items,
                "models.backend": config.models.backend,
                "profile.max_age_hours": config.profile.max_age_hours,
                "profile.pull_repos": config.profile.pull_repos,
                "schedule.daily_at": config.schedule.daily_at,
                "schedule.frequency": config.schedule.frequency,
                "schedule.weekday": config.schedule.weekday,
            }
        }

    @app.patch("/api/config/values")
    def api_config_values_patch(body: ConfigValuesBody, project: Optional[str] = None):
        """Apply Tuning-panel changes as targeted textual edits — comments and
        formatting in config.yaml survive; unknown keys and bad values 400."""
        target = _resolve_config_path(project)
        text = target.read_text(encoding="utf-8")
        for dotted, value in body.values.items():
            if dotted not in _TUNABLES:
                return JSONResponse(
                    status_code=400, content={"error": f"unknown setting '{dotted}'"}
                )
            try:
                rendered = _render_tunable(dotted, value)
            except ValueError as exc:
                return JSONResponse(
                    status_code=400, content={"error": f"{dotted}: {exc}"}
                )
            section, key = dotted.split(".", 1)
            text = _set_yaml_scalar(text, section, key, rendered)
        error = _validated_atomic_save(target, text)
        if error is not None:
            return JSONResponse(status_code=400, content={"error": error})
        return {"ok": True}

    @app.put("/api/config")
    def api_config_put(body: ConfigBody, project: Optional[str] = None):
        nonlocal launch_name
        target = _resolve_config_path(project)
        error = _validated_atomic_save(target, body.yaml)
        if error is not None:
            return JSONResponse(status_code=400, content={"error": error})
        # A raw-yaml edit may have renamed the project — keep the registry and
        # the live launch name in sync, or the dropdown splits into two
        # "projects" for the same config.
        new_name = load_config(target).project.name
        target_resolved = target.expanduser().resolve()
        registry = _read_registry()
        renamed = False
        for entry in registry:
            if _entry_resolved(entry) == target_resolved and entry.get("name") != new_name:
                entry["name"] = new_name
                renamed = True
        if renamed:
            _write_registry(registry)
        if target == config_path:
            launch_name = new_name
        return {"ok": True}

    # -- static frontend ----------------------------------------------------

    @app.middleware("http")
    async def _revalidate_frontend(request, call_next):
        """Cache-Control: no-cache on the frontend files. Without it, browsers
        heuristically cache app.js/style.css and a plain refresh can keep
        showing stale UI after an update; no-cache keeps the ETag/304 fast
        path but forces revalidation on every load."""
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/", include_in_schema=False)
    def index():
        index_html = STATIC_DIR / "index.html"
        if index_html.exists():
            return FileResponse(index_html)
        return PlainTextResponse(
            "research-digest UI: static/index.html is not built yet. "
            "The API is live under /api/."
        )

    # check_dir=False: the static dir may not exist yet; requests 404 until it does.
    app.mount("/static", StaticFiles(directory=STATIC_DIR, check_dir=False), name="static")

    # -- daily scheduler (launch project only) --------------------------------
    # The consent gate is enforced inside tick(); a missing consent logs one
    # warning per day instead of running.
    scheduler = DailyScheduler(
        config_path, trigger=lambda: _start_pipeline_run(config_path, launch_name)
    )
    app.state.scheduler = scheduler
    if start_scheduler and launch_config.schedule.daily_at:
        scheduler.start()
    return app
