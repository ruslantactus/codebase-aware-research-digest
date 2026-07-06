"""Local web UI backend: a FastAPI app served on 127.0.0.1 by `research-digest ui`.

All request state is derived from the config file at request time (cheap
reads); the only module-level state is RUN_STATE, which serializes the one
background job (pipeline run or profile rebuild) and buffers its log lines.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Literal, Optional

import anthropic
import markdown as markdown_lib
import requests
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import llm
from .config import Config, ConfigError, load_config
from .memory import Memory
from .pipeline import run_pipeline
from .profiler import get_profile, is_fresh, load_cached_profile
from .repo_reader import read_repos

STATIC_DIR = Path(__file__).parent / "static"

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


class RunState:
    """At most one background job at a time, with a captured log buffer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self.lines: list[str] = []
        self.result: Optional[str] = None

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, name: str, job) -> bool:
        """Run `job` on a daemon thread; False when a job is already running."""
        with self._lock:
            if self.running:
                return False
            self.lines = []
            self.result = None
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
    except _EXPECTED_ERRORS as exc:
        state.result = "error: " + " ".join(str(exc).split())
    except Exception as exc:  # unexpected — still surface one line, not silence
        state.result = f"error: {type(exc).__name__}: " + " ".join(str(exc).split())
    finally:
        logger.removeHandler(handler)
        logger.setLevel(prev_level)


# --- request/response bodies ---------------------------------------------------


class RunRequest(BaseModel):
    refresh_profile: bool = False


class RateRequest(BaseModel):
    arxiv_id: str
    verdict: Literal["up", "down", "adopted"]
    note: Optional[str] = None


class ConfigBody(BaseModel):
    yaml: str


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


# --- app factory ----------------------------------------------------------------


def create_app(config_path: Path) -> FastAPI:
    config_path = Path(config_path)
    app = FastAPI(title="research-digest", docs_url=None, redoc_url=None)

    def _config() -> Config:
        return load_config(config_path)

    # -- read-side API ----------------------------------------------------

    @app.get("/api/status")
    def api_status():
        config = _config()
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
        }

    @app.get("/api/digests")
    def api_digests():
        return _digest_entries(_config())

    @app.get("/api/digest/{name}")
    def api_digest(name: str):
        # Digest names are file stems inside output_dir — never path fragments.
        if "/" in name or "\\" in name or ".." in name:
            return JSONResponse(status_code=404, content={"error": "unknown digest"})
        md_path = Path(_config().delivery.output_dir) / f"{name}.md"
        if not md_path.exists():
            return JSONResponse(status_code=404, content={"error": "unknown digest"})
        return {
            "name": name,
            "html": markdown_lib.markdown(md_path.read_text(encoding="utf-8")),
            "digest": _read_digest_json(md_path.with_suffix(".json")),
        }

    @app.get("/api/profile")
    def api_profile():
        config = _config()
        profile = load_cached_profile(config.state_dir)
        return {
            "profile": profile.model_dump(mode="json") if profile else None,
            "fresh": bool(
                profile
                and is_fresh(profile, config.profile.max_age_hours, config.repos)
            ),
        }

    @app.get("/api/memory")
    def api_memory():
        memory = Memory.load(_config().state_dir)
        return {
            "seen_count": memory.seen_count,
            "feedback": memory.recent_feedback().splitlines(),
            "adopted": memory.adopted_papers(),
        }

    # -- background jobs ---------------------------------------------------

    @app.post("/api/run")
    def api_run(body: Optional[RunRequest] = None):
        refresh_profile = body.refresh_profile if body else False

        def job() -> str:
            path = run_pipeline(_config(), refresh_profile=refresh_profile)
            return f"ok: {path}" if path else "ok: no digest written"

        if not RUN_STATE.start("digest-run", lambda: _run_captured(RUN_STATE, job)):
            return JSONResponse(status_code=409, content={"error": "run in progress"})
        return JSONResponse(status_code=202, content={"started": True})

    @app.post("/api/profile/refresh")
    def api_profile_refresh():
        def job() -> str:
            config = _config()
            backend = llm.get_backend(config)
            get_profile(
                backend,
                config,
                lambda: read_repos(config.repos, config.github_token()),
                force_refresh=True,
            )
            return "ok: profile rebuilt"

        if not RUN_STATE.start("profile-refresh", lambda: _run_captured(RUN_STATE, job)):
            return JSONResponse(status_code=409, content={"error": "run in progress"})
        return JSONResponse(status_code=202, content={"started": True})

    @app.get("/api/run/log")
    def api_run_log():
        return {
            "running": RUN_STATE.running,
            "lines": list(RUN_STATE.lines),
            "result": RUN_STATE.result,
        }

    # -- feedback and config ------------------------------------------------

    @app.post("/api/rate")
    def api_rate(body: RateRequest):
        memory = Memory.load(_config().state_dir)
        memory.add_rating(body.arxiv_id, body.verdict, note=body.note or "")
        memory.save()
        return {"ok": True}

    @app.get("/api/config")
    def api_config():
        return {"yaml": config_path.read_text(encoding="utf-8")}

    @app.put("/api/config")
    def api_config_put(body: ConfigBody):
        # Validate through the exact yaml+Config path load_config uses, via a
        # temp file in the same directory; on success the temp file itself is
        # os.replace()d over the config — an atomic save, never a half-write.
        tmp_dir = tempfile.mkdtemp(dir=config_path.parent, prefix=".config-check-")
        tmp = Path(tmp_dir) / config_path.name
        try:
            tmp.write_text(body.yaml, encoding="utf-8")
            try:
                load_config(tmp)
            except ConfigError as exc:
                message = " ".join(str(exc).split()).replace(str(tmp), config_path.name)
                return JSONResponse(status_code=400, content={"error": message})
            os.replace(tmp, config_path)
        finally:
            try:
                tmp.unlink(missing_ok=True)
                os.rmdir(tmp_dir)
            except OSError:
                pass
        return {"ok": True}

    # -- static frontend ----------------------------------------------------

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
    return app
