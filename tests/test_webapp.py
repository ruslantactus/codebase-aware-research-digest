import json
import logging
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import research_digest.webapp as webapp
from research_digest import report
from research_digest import llm
from research_digest.config import load_config
from research_digest.deliver import deliver
from research_digest.digest import render_digest
from research_digest.memory import Memory
from research_digest.models import Digest, DigestItem, PaperAssessment, ProjectProfile
from research_digest.profiler import save_profile


@pytest.fixture
def rd_home(tmp_path, monkeypatch):
    home = tmp_path / "rd-home"
    monkeypatch.setenv("RESEARCH_DIGEST_HOME", str(home))
    return home


@pytest.fixture
def config_path(tmp_path, rd_home, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "config.yaml"
    path.write_text(
        "project:\n"
        "  name: webproj\n"
        f'state_dir: "{tmp_path / "state"}"\n'
        "delivery:\n"
        f'  output_dir: "{tmp_path / "digests"}"\n',
        encoding="utf-8",
    )
    # Job endpoints are consent-gated; tests run pre-consented by default and
    # consent tests unlink rd_home/"consent.json" to exercise the gate.
    llm.grant_consent()
    # Fresh module-level run state per test.
    monkeypatch.setattr(webapp, "RUN_STATE", webapp.RunState())
    return path


@pytest.fixture
def client(config_path):
    return TestClient(webapp.create_app(config_path))


def _digest(items=(), run_date=date(2026, 7, 5), scanned=42):
    return Digest(
        run_date=run_date,
        project_name="webproj",
        profile_summary="ACT imitation learning on a 6-DoF arm.",
        categories=["cs.RO"],
        papers_scanned=scanned,
        papers_triaged=3,
        items=list(items),
    )


def _item(make_paper, arxiv_id="2507.00001", title="Consistency Policies"):
    return DigestItem(
        paper=make_paper(arxiv_id=arxiv_id, title=title),
        assessment=PaperAssessment(
            include=True, relevance=9, actionability=8, impact_vs_effort=7,
            what_it_is="w", why_it_matters="y", how_to_try="h",
        ),
    )


def _create_project(client, name, **overrides):
    body = {"name": name, "description": "d", "repos": [], "categories": ["cs.LG"]}
    body.update(overrides)
    return client.post("/api/projects", json=body)


def _profile(generated_at):
    return ProjectProfile(
        summary="cached summary",
        mission="cached mission",
        progress="cached progress",
        generated_at=generated_at,
        sources=["x"],
        repos=[],
    )


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


# --- status ---------------------------------------------------------------


def test_status_empty_state(client):
    resp = client.get("/api/status")
    assert resp.status_code == 200
    assert resp.json() == {
        "project": "webproj",
        "running": False,
        "last_digest_date": None,
        "profile_generated_at": None,
        "profile_fresh": False,
        "schedule": {
            "daily_at": None,
            "frequency": "daily",
            "weekday": "monday",
            "ran_today": False,
        },
        "repos": [],
    }


def test_status_lists_repos(client, config_path):
    text = config_path.read_text(encoding="utf-8")
    config_path.write_text(
        text + 'repos:\n  - https://github.com/o/r\n  - "~/code/local-repo"\n',
        encoding="utf-8",
    )
    assert client.get("/api/status").json()["repos"] == [
        "https://github.com/o/r", "~/code/local-repo",
    ]


def test_status_reflects_digests_and_profile(client, config_path, make_paper):
    cfg = load_config(config_path)
    d = _digest([_item(make_paper)])
    deliver(render_digest(d), d, cfg)
    save_profile(_profile(datetime.now(timezone.utc)), cfg.state_dir)
    body = client.get("/api/status").json()
    assert body["last_digest_date"] == "2026-07-05"
    assert body["profile_generated_at"] is not None
    assert body["profile_fresh"] is True


# --- digest listing and detail ---------------------------------------------


def test_digests_listing_enriches_from_json_and_tolerates_legacy(
    client, config_path, make_paper
):
    cfg = load_config(config_path)
    d = _digest([_item(make_paper)])
    deliver(render_digest(d), d, cfg)          # 2026-07-05.md + .json
    deliver(render_digest(d), d, cfg)          # same-day rerun: 2026-07-05-2
    legacy = Path(cfg.delivery.output_dir) / "2026-07-01.md"
    legacy.write_text("# old digest\n", encoding="utf-8")

    entries = client.get("/api/digests").json()
    assert [e["name"] for e in entries] == ["2026-07-05-2", "2026-07-05", "2026-07-01"]
    newest = entries[0]
    assert newest == {
        "name": "2026-07-05-2",
        "date": "2026-07-05",
        "kept": 1,
        "scanned": 42,
        "has_json": True,
    }
    assert entries[2] == {
        "name": "2026-07-01",
        "date": "2026-07-01",
        "kept": None,
        "scanned": None,
        "has_json": False,
    }


def test_digest_detail_renders_html_and_returns_json(client, config_path, make_paper):
    cfg = load_config(config_path)
    d = _digest([_item(make_paper)])
    deliver(render_digest(d), d, cfg)
    body = client.get("/api/digest/2026-07-05").json()
    assert body["name"] == "2026-07-05"
    assert "<h1>Research Digest — 2026-07-05</h1>" in body["html"]
    assert "Consistency Policies" in body["html"]
    assert body["digest"]["papers_scanned"] == 42
    assert len(body["digest"]["items"]) == 1


def test_digest_detail_legacy_md_only_has_null_json(client, config_path):
    out = Path(load_config(config_path).delivery.output_dir)
    out.mkdir(parents=True)
    (out / "2026-07-01.md").write_text("# old digest\n", encoding="utf-8")
    body = client.get("/api/digest/2026-07-01").json()
    assert "<h1>old digest</h1>" in body["html"]
    assert body["digest"] is None


def test_digest_detail_unknown_name_404(client):
    assert client.get("/api/digest/2099-01-01").status_code == 404


def test_digest_detail_rejects_path_traversal(client, config_path):
    out = Path(load_config(config_path).delivery.output_dir)
    out.mkdir(parents=True)
    # Even an existing file is unreachable when its name smells like traversal.
    (out / "a..b.md").write_text("# sneaky\n", encoding="utf-8")
    assert client.get("/api/digest/a..b").status_code == 404
    assert client.get("/api/digest/..%2Fconfig").status_code == 404
    assert client.get("/api/digest/%2e%2e%2fconfig").status_code == 404


# --- rate + memory -----------------------------------------------------------


def test_rate_roundtrips_into_memory(client, config_path):
    resp = client.post(
        "/api/rate",
        json={"arxiv_id": "2507.00001v2", "verdict": "up", "note": "solid"},
    )
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
    ratings = Memory.load(load_config(config_path).state_dir).data["ratings"]
    assert ratings[0]["arxiv_id"] == "2507.00001"  # version suffix normalized
    assert ratings[0]["rating"] == "up"
    assert ratings[0]["note"] == "solid"

    body = client.get("/api/memory").json()
    assert body["seen_count"] == 0
    assert any("[UP]" in line for line in body["feedback"])


def test_rate_rejects_bad_verdict(client, config_path):
    resp = client.post(
        "/api/rate", json={"arxiv_id": "2507.00001", "verdict": "banana"}
    )
    assert resp.status_code == 422
    assert Memory.load(load_config(config_path).state_dir).data["ratings"] == []


def test_rate_clear_removes_rating_end_to_end(client, config_path):
    client.post("/api/rate", json={"arxiv_id": "2507.00001", "verdict": "up", "note": "solid"})
    client.post("/api/rate", json={"arxiv_id": "2507.00002", "verdict": "adopted"})
    resp = client.post("/api/rate", json={"arxiv_id": "2507.00001", "verdict": "clear"})
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "removed": 1}
    # gone from disk — the merge-on-save must not resurrect it
    ratings = Memory.load(load_config(config_path).state_dir).data["ratings"]
    assert [r["arxiv_id"] for r in ratings] == ["2507.00002"]
    body = client.get("/api/memory").json()
    assert all("2507.00001" not in line for line in body["feedback"])
    # clearing an adopted paper retracts the adoption too
    client.post("/api/rate", json={"arxiv_id": "2507.00002", "verdict": "clear"})
    assert client.get("/api/memory").json()["adopted"] == []
    # clearing something unrated is a harmless no-op
    resp = client.post("/api/rate", json={"arxiv_id": "2507.09999", "verdict": "clear"})
    assert resp.json() == {"ok": True, "removed": 0}


def test_memory_lists_adopted(client, config_path):
    client.post(
        "/api/rate",
        json={"arxiv_id": "2507.00001", "verdict": "adopted", "note": "in prod"},
    )
    body = client.get("/api/memory").json()
    assert body["adopted"] == ["- 2507.00001 (2507.00001) — in prod"]


# --- config GET/PUT ----------------------------------------------------------


def test_config_get_returns_raw_yaml(client, config_path):
    body = client.get("/api/config").json()
    assert body == {"yaml": config_path.read_text(encoding="utf-8")}


def test_config_put_valid_saves_atomically(client, config_path, tmp_path):
    new_yaml = "project:\n  name: renamed\n"
    resp = client.put("/api/config", json={"yaml": new_yaml})
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
    assert config_path.read_text(encoding="utf-8") == new_yaml
    assert client.get("/api/status").json()["project"] == "renamed"
    # no validation temp dirs left behind
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".config-check-")] == []


@pytest.mark.parametrize(
    "bad_yaml, fragment",
    [
        ("project: [unclosed\n", "not valid YAML"),
        ("projeect:\n  name: x\n", "projeect"),
    ],
)
def test_config_put_invalid_400_leaves_file_untouched(
    client, config_path, tmp_path, bad_yaml, fragment
):
    original = config_path.read_text(encoding="utf-8")
    resp = client.put("/api/config", json={"yaml": bad_yaml})
    assert resp.status_code == 400
    error = resp.json()["error"]
    assert fragment in error
    assert "\n" not in error  # one-line message
    assert config_path.read_text(encoding="utf-8") == original
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".config-check-")] == []


# --- GitHub token (Settings → GitHub access) ----------------------------------


def test_github_token_status_empty(client, monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert client.get("/api/github-token").json() == {
        "set": False, "source": None, "env_var": "GITHUB_TOKEN",
        "stored": False, "masked": None,
    }


def test_github_token_save_verify_and_remove(client, config_path, rd_home, monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(
        webapp, "_verify_github_token",
        lambda token: (True, "verified — authenticated as testuser"),
    )
    resp = client.put(
        "/api/github-token", json={"token": "github_pat_11AAAA_secretsecret"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert "testuser" in body["detail"]
    assert "secretsecret" not in body["masked"]  # masked, never echoed whole

    token_file = rd_home / "github_token"
    assert token_file.read_text(encoding="utf-8").strip() == "github_pat_11AAAA_secretsecret"
    assert (token_file.stat().st_mode & 0o777) == 0o600  # owner-only

    status = client.get("/api/github-token").json()
    assert status["set"] is True
    assert status["source"] == "stored"
    assert status["stored"] is True

    # the pipeline-facing accessor picks it up (env var absent)
    assert load_config(config_path).github_token() == "github_pat_11AAAA_secretsecret"

    assert client.delete("/api/github-token").json() == {"ok": True}
    assert not token_file.exists()
    assert client.get("/api/github-token").json()["set"] is False


def test_github_token_env_var_outranks_stored(client, config_path, rd_home, monkeypatch):
    rd_home.mkdir(parents=True, exist_ok=True)
    (rd_home / "github_token").write_text("ghp_storedtoken12345\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_envtoken1234567")
    status = client.get("/api/github-token").json()
    assert status["source"] == "env"
    assert status["stored"] is True
    cfg = load_config(config_path)
    assert cfg.github_token() == "ghp_envtoken1234567"
    # without the env var the stored token takes over
    monkeypatch.delenv("GITHUB_TOKEN")
    assert cfg.github_token() == "ghp_storedtoken12345"


def test_github_token_rejects_bad_input(client, monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert client.put("/api/github-token", json={"token": "   "}).status_code == 400
    resp = client.put("/api/github-token", json={"token": "two words"})
    assert resp.status_code == 400
    assert "whitespace" in resp.json()["error"]
    # a token GitHub rejects (401/403) is never written to disk
    monkeypatch.setattr(
        webapp, "_verify_github_token",
        lambda token: (False, "GitHub rejected this token"),
    )
    resp = client.put("/api/github-token", json={"token": "ghp_expiredtoken123"})
    assert resp.status_code == 400
    assert "rejected" in resp.json()["error"]
    assert client.get("/api/github-token").json()["stored"] is False


# --- tuning panel (structured config values) ---------------------------------


def test_config_values_get_returns_current_settings(client):
    values = client.get("/api/config/values").json()["values"]
    assert values["filter.triage_threshold"] == 6
    assert values["arxiv.lookback_days"] == 4
    assert values["sources.hf_daily_papers"] is True
    assert values["models.backend"] == "auto"
    assert values["schedule.daily_at"] is None
    assert values["profile.pull_repos"] is False


def test_config_values_patch_preserves_comments(client, config_path):
    config_path.write_text(
        "# keep me\n"
        "project:\n"
        "  name: webproj\n"
        "filter:\n"
        "  triage_threshold: 6  # and me\n"
        f'state_dir: "{load_config(config_path).state_dir}"\n',
        encoding="utf-8",
    )
    resp = client.patch("/api/config/values", json={"values": {
        "filter.triage_threshold": 8,
        "schedule.daily_at": "07:30",
        "profile.pull_repos": True,
        "sources.hf_daily_papers": False,
    }})
    assert resp.status_code == 200
    text = config_path.read_text(encoding="utf-8")
    assert "# keep me" in text
    assert "triage_threshold: 8" in text
    cfg = load_config(config_path)
    assert cfg.filter.triage_threshold == 8
    assert cfg.schedule.daily_at == "07:30"
    assert cfg.profile.pull_repos is True
    assert cfg.sources.hf_daily_papers is False
    # clearing the schedule writes null
    assert client.patch(
        "/api/config/values", json={"values": {"schedule.daily_at": None}}
    ).status_code == 200
    assert load_config(config_path).schedule.daily_at is None


def test_config_values_patch_weekly_schedule(client, config_path):
    resp = client.patch("/api/config/values", json={"values": {
        "schedule.daily_at": "08:00",
        "schedule.frequency": "weekly",
        "schedule.weekday": "friday",
    }})
    assert resp.status_code == 200
    cfg = load_config(config_path)
    assert cfg.schedule.daily_at == "08:00"
    assert cfg.schedule.frequency == "weekly"
    assert cfg.schedule.weekday == "friday"
    schedule = client.get("/api/status").json()["schedule"]
    assert schedule["frequency"] == "weekly"
    assert schedule["weekday"] == "friday"
    # bad weekday is rejected server-side
    resp = client.patch(
        "/api/config/values", json={"values": {"schedule.weekday": "someday"}}
    )
    assert resp.status_code == 400
    assert "one of" in resp.json()["error"]


@pytest.mark.parametrize("values, fragment", [
    ({"nope.nothing": 1}, "unknown setting"),
    ({"filter.triage_threshold": 11}, "between 0 and 10"),
    ({"filter.triage_threshold": "high"}, "whole number"),
    ({"models.backend": "openai"}, "one of"),
    ({"schedule.daily_at": "7:30pm"}, "HH:MM"),
    ({"profile.pull_repos": "yes"}, "true or false"),
])
def test_config_values_patch_rejects_bad_input(client, config_path, values, fragment):
    original = config_path.read_text(encoding="utf-8")
    resp = client.patch("/api/config/values", json={"values": values})
    assert resp.status_code == 400
    assert fragment in resp.json()["error"]
    assert config_path.read_text(encoding="utf-8") == original  # nothing written


# --- run endpoint -------------------------------------------------------------


def test_run_endpoint_lifecycle(client, monkeypatch):
    started, release = threading.Event(), threading.Event()
    calls = {}

    def fake_run_pipeline(config, *, refresh_profile=False, stop_requested=None):
        calls["refresh_profile"] = refresh_profile
        calls["project"] = config.project.name
        logging.getLogger("research_digest.pipeline").info("Stage 1 — fetching…")
        started.set()
        assert release.wait(timeout=5)
        return Path("digests/2026-07-06.md")

    monkeypatch.setattr(webapp, "run_pipeline", fake_run_pipeline)

    resp = client.post("/api/run", json={"refresh_profile": True})
    assert resp.status_code == 202
    assert resp.json() == {"started": True}
    assert started.wait(timeout=5)

    log = client.get("/api/run/log").json()
    assert log["running"] is True
    assert "Stage 1 — fetching…" in log["lines"]
    assert log["result"] is None
    assert log["project"] == "webproj"
    assert log["usage"] is None  # null while running
    assert client.get("/api/status").json()["running"] is True

    # the single RunState slot is shared: both job endpoints 409 while busy
    second = client.post("/api/run", json={})
    assert second.status_code == 409
    assert second.json() == {"error": "run in progress"}
    assert client.post("/api/profile/refresh").status_code == 409

    release.set()
    assert _wait_for(lambda: not client.get("/api/run/log").json()["running"])
    log = client.get("/api/run/log").json()
    assert log["result"] == "ok: digests/2026-07-06.md"
    assert log["usage"] is None  # no usage.jsonl was ever written
    assert calls == {"refresh_profile": True, "project": "webproj"}


def test_run_endpoint_reports_error_result(client, monkeypatch):
    def fake_run_pipeline(config, *, refresh_profile=False, stop_requested=None):
        raise RuntimeError("Claude Code CLI exited\nwith code 1")

    monkeypatch.setattr(webapp, "run_pipeline", fake_run_pipeline)
    assert client.post("/api/run", json={}).status_code == 202
    assert _wait_for(lambda: client.get("/api/run/log").json()["result"] is not None)
    log = client.get("/api/run/log").json()
    assert log["result"] == "error: Claude Code CLI exited with code 1"
    assert log["running"] is False
    # the slot is free again
    assert client.post("/api/run", json={}).status_code == 202
    _wait_for(lambda: client.get("/api/run/log").json()["result"] is not None)


# --- stop endpoint --------------------------------------------------------------


def test_stop_endpoint_409_when_idle(client):
    resp = client.post("/api/run/stop")
    assert resp.status_code == 409
    assert resp.json() == {"error": "no run in progress"}
    assert client.post("/api/run/stop?project=nope").status_code == 404


def test_stop_cancels_run_and_frees_slot(client, monkeypatch):
    started, release = threading.Event(), threading.Event()

    def fake_run_pipeline(config, *, refresh_profile=False, stop_requested=None):
        started.set()
        assert release.wait(timeout=5)  # hold the run while the test observes state
        deadline = time.monotonic() + 5
        while not stop_requested():  # what the real stage-boundary check polls
            assert time.monotonic() < deadline, "stop flag never became visible"
            time.sleep(0.01)
        raise webapp.RunCancelled("stopped before Stage 3 (triage)")

    monkeypatch.setattr(webapp, "run_pipeline", fake_run_pipeline)
    assert client.post("/api/run", json={}).status_code == 202
    assert started.wait(timeout=5)
    assert client.get("/api/run/log").json()["stopping"] is False

    resp = client.post("/api/run/stop")
    assert resp.status_code == 202
    assert resp.json() == {"stopping": True}
    log = client.get("/api/run/log").json()
    assert log["running"] is True
    assert log["stopping"] is True  # job still winding down

    release.set()
    assert _wait_for(lambda: not client.get("/api/run/log").json()["running"])
    log = client.get("/api/run/log").json()
    assert log["result"] == "cancelled: stopped before Stage 3 (triage)"
    assert log["stopping"] is False

    # the slot is free again and the old stop flag does not leak into a new run
    seen = {}

    def next_run(config, *, refresh_profile=False, stop_requested=None):
        seen["stop_at_start"] = stop_requested()
        return None

    monkeypatch.setattr(webapp, "run_pipeline", next_run)
    assert client.post("/api/run", json={}).status_code == 202
    assert _wait_for(lambda: client.get("/api/run/log").json()["result"] is not None)
    assert client.get("/api/run/log").json()["result"] == "ok: no digest written"
    assert seen["stop_at_start"] is False


# --- profile endpoints ---------------------------------------------------------


def test_profile_endpoint_without_cache(client):
    assert client.get("/api/profile").json() == {"profile": None, "fresh": False}


def test_profile_endpoint_with_fresh_and_stale_cache(client, config_path):
    state_dir = load_config(config_path).state_dir
    save_profile(_profile(datetime.now(timezone.utc)), state_dir)
    body = client.get("/api/profile").json()
    assert body["fresh"] is True
    assert body["profile"]["summary"] == "cached summary"
    assert body["profile"]["mission"] == "cached mission"

    save_profile(_profile(datetime.now(timezone.utc) - timedelta(hours=48)), state_dir)
    assert client.get("/api/profile").json()["fresh"] is False


def test_profile_refresh_endpoint(client, monkeypatch):
    calls = {}
    monkeypatch.setattr(webapp.llm, "get_backend", lambda config: "backend-sentinel")

    def fake_get_profile(backend, config, loader, *, force_refresh=False):
        calls["backend"] = backend
        calls["force_refresh"] = force_refresh
        return _profile(datetime.now(timezone.utc))

    monkeypatch.setattr(webapp, "get_profile", fake_get_profile)
    resp = client.post("/api/profile/refresh")
    assert resp.status_code == 202
    assert resp.json() == {"started": True}
    assert _wait_for(lambda: client.get("/api/run/log").json()["result"] is not None)
    assert client.get("/api/run/log").json()["result"] == "ok: profile rebuilt"
    assert calls == {"backend": "backend-sentinel", "force_refresh": True}


# --- root/static ---------------------------------------------------------------


def test_root_serves_placeholder_when_frontend_missing(client, monkeypatch, tmp_path):
    monkeypatch.setattr(webapp, "STATIC_DIR", tmp_path / "static")
    resp = client.get("/")
    assert resp.status_code == 200
    assert "not built yet" in resp.text


def test_frontend_responses_demand_revalidation(client):
    # Stale-JS refreshes: the frontend must always revalidate (ETag/304 still
    # apply), while API responses are left alone.
    assert client.get("/").headers.get("cache-control") == "no-cache"
    resp = client.get("/static/app.js")
    if resp.status_code == 200:  # the built frontend ships in the repo
        assert resp.headers.get("cache-control") == "no-cache"
    assert "cache-control" not in {k.lower() for k in client.get("/api/status").headers}


# --- projects registry ----------------------------------------------------------


def test_registry_auto_created_with_launch_project(client, config_path, rd_home):
    registry = json.loads((rd_home / "projects.json").read_text(encoding="utf-8"))
    assert registry == {
        "projects": [{"name": "webproj", "config_path": str(config_path)}]
    }
    body = client.get("/api/projects").json()
    assert body == {
        "active_default": "webproj",
        "projects": [{"name": "webproj", "config_path": str(config_path)}],
    }


def test_registry_existing_name_left_as_is_launch_config_wins(config_path, rd_home):
    rd_home.mkdir(parents=True, exist_ok=True)  # consent grant may have created it
    stale = {"projects": [{"name": "webproj", "config_path": "/somewhere/else.yaml"}]}
    (rd_home / "projects.json").write_text(json.dumps(stale), encoding="utf-8")
    client = TestClient(webapp.create_app(config_path))
    # file untouched; the launch entry is authoritative for the name at runtime
    assert json.loads((rd_home / "projects.json").read_text(encoding="utf-8")) == stale
    body = client.get("/api/projects").json()
    assert body["projects"] == [{"name": "webproj", "config_path": str(config_path)}]
    assert client.get("/api/status?project=webproj").json()["project"] == "webproj"


def test_create_project_writes_config_and_registers(client, rd_home):
    resp = _create_project(
        client,
        "Robo Arm 2",
        description="Grasping experiments.",
        repos=["https://github.com/x/y"],
        categories=["cs.RO", "cs.LG"],
    )
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "name": "Robo Arm 2"}

    project_dir = rd_home / "projects" / "robo-arm-2"
    cfg = load_config(project_dir / "config.yaml")  # must parse cleanly
    assert cfg.project.name == "Robo Arm 2"
    assert cfg.project.description == "Grasping experiments."
    assert cfg.repos == ["https://github.com/x/y"]
    assert cfg.arxiv.categories == ["cs.RO", "cs.LG"]
    assert Path(cfg.state_dir) == project_dir / ".digest_state"
    assert Path(cfg.delivery.output_dir) == project_dir / "digests"
    assert Path(cfg.state_dir).is_absolute()
    assert Path(cfg.delivery.output_dir).is_absolute()

    body = client.get("/api/projects").json()
    assert {"name": "Robo Arm 2", "config_path": str(project_dir / "config.yaml")} in (
        body["projects"]
    )
    # and the new project resolves through ?project=
    assert client.get("/api/status?project=Robo Arm 2").json()["project"] == "Robo Arm 2"


def test_create_project_slug_sanitization(client, rd_home):
    assert _create_project(client, "My  Cool___Project!").status_code == 200
    assert (rd_home / "projects" / "my-cool-project" / "config.yaml").exists()


@pytest.mark.parametrize("name", ["", "   ", "a/b", "a\\b", "!!!"])
def test_create_project_rejects_bad_names(client, name):
    resp = _create_project(client, name)
    assert resp.status_code == 400
    assert "error" in resp.json()


def test_create_project_duplicate_name_400(client):
    assert _create_project(client, "twin").status_code == 200
    resp = _create_project(client, "twin")
    assert resp.status_code == 400
    assert "already registered" in resp.json()["error"]
    # the launch project's name is taken too
    assert _create_project(client, "webproj").status_code == 400


# --- registry hygiene: renames must not spawn duplicate projects ------------------


def test_startup_reconciles_registry_after_offline_rename(config_path, rd_home):
    # Simulate the real-world bug: the project was registered as "oldname",
    # its yaml was renamed to "webproj" while no server ran, and a stale
    # relative-path duplicate entry exists. Startup must collapse all of it
    # into one entry with the current name and an absolute path.
    registry = rd_home / "projects.json"
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(json.dumps({"projects": [
        {"name": "oldname", "config_path": str(config_path)},
        {"name": "webproj", "config_path": "config.yaml"},  # relative dup
    ]}), encoding="utf-8")
    client = TestClient(webapp.create_app(config_path, start_scheduler=False))
    body = client.get("/api/projects").json()
    assert [p["name"] for p in body["projects"]] == ["webproj"]
    stored = json.loads(registry.read_text(encoding="utf-8"))["projects"]
    assert stored == [
        {"name": "webproj", "config_path": str(config_path.resolve())}
    ]
    # the old name no longer resolves; the current one does
    assert client.get("/api/status?project=oldname").status_code == 404


def test_put_config_syncs_registry_when_yaml_renames_project(client, config_path):
    new_yaml = config_path.read_text(encoding="utf-8").replace(
        "name: webproj", "name: fresh-name"
    )
    assert client.put("/api/config", json={"yaml": new_yaml}).status_code == 200
    body = client.get("/api/projects").json()
    assert body["active_default"] == "fresh-name"
    names = [p["name"] for p in body["projects"]]
    assert names.count("fresh-name") == 1 and "webproj" not in names
    assert client.get("/api/status?project=fresh-name").status_code == 200


# --- project rename ---------------------------------------------------------------


def test_rename_launch_project_preserves_comments_and_updates_everything(
    client, config_path, rd_home
):
    config_path.write_text(
        "# my precious comment\n"
        "project:\n"
        "  name: webproj  # inline note\n"
        "  description: desc stays\n"
        "state_dir: state\n",
        encoding="utf-8",
    )
    resp = client.post("/api/project/rename", json={"name": "Tactus Research"})
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "name": "Tactus Research"}

    text = config_path.read_text(encoding="utf-8")
    assert '  name: "Tactus Research"' in text
    assert "# my precious comment" in text  # comments survive the rewrite
    assert "description: desc stays" in text
    assert load_config(config_path).project.name == "Tactus Research"

    # live resolution follows without a restart: registry, default, ?project=
    body = client.get("/api/projects").json()
    assert body["active_default"] == "Tactus Research"
    assert any(p["name"] == "Tactus Research" for p in body["projects"])
    assert all(p["name"] != "webproj" for p in body["projects"])
    assert client.get("/api/status?project=Tactus Research").status_code == 200
    assert client.get("/api/status").json()["project"] == "Tactus Research"


def test_rename_registered_project_via_project_param(client):
    assert _create_project(client, "other").status_code == 200
    resp = client.post("/api/project/rename?project=other", json={"name": "other2"})
    assert resp.status_code == 200
    assert client.get("/api/status?project=other2").json()["project"] == "other2"
    assert client.get("/api/status?project=other").status_code == 404  # old name gone


def test_rename_validation_errors(client):
    assert _create_project(client, "twin").status_code == 200
    for name, fragment in [
        ("", "empty"),
        ("   ", "empty"),
        ("a/b", "path separators"),
        ("twin", "already registered"),  # collides with another project
    ]:
        resp = client.post("/api/project/rename", json={"name": name})
        assert resp.status_code == 400, name
        assert fragment in resp.json()["error"]
    # renaming to your own current name is a no-op, not an error
    assert client.post("/api/project/rename", json={"name": "webproj"}).status_code == 200
    assert client.post("/api/project/rename?project=nope", json={"name": "x"}).status_code == 404


def test_rename_inserts_name_when_project_block_is_missing(client, config_path):
    config_path.write_text(
        f'state_dir: "{load_config(config_path).state_dir}"\n', encoding="utf-8"
    )
    # the launch name is still "webproj" in the registry; default name on disk
    resp = client.post("/api/project/rename?project=webproj", json={"name": "named"})
    assert resp.status_code == 200
    assert load_config(config_path).project.name == "named"


# --- ?project= resolution ---------------------------------------------------------


def test_project_param_resolves_per_project_data(client, config_path, make_paper):
    assert _create_project(client, "other").status_code == 200
    launch_cfg = load_config(config_path)
    d1 = _digest([_item(make_paper)])
    deliver(render_digest(d1), d1, launch_cfg)

    other_cfg = load_config(
        Path(client.get("/api/projects").json()["projects"][1]["config_path"])
    )
    d2 = _digest([], run_date=date(2026, 7, 1), scanned=7)
    deliver(render_digest(d2), d2, other_cfg)

    assert client.get("/api/status").json()["project"] == "webproj"
    assert client.get("/api/status?project=other").json()["project"] == "other"
    assert client.get("/api/status?project=other").json()["last_digest_date"] == "2026-07-01"

    assert [e["name"] for e in client.get("/api/digests").json()] == ["2026-07-05"]
    assert [e["name"] for e in client.get("/api/digests?project=other").json()] == (
        ["2026-07-01"]
    )
    assert [e["name"] for e in client.get("/api/digests?project=webproj").json()] == (
        ["2026-07-05"]
    )


def test_project_param_unknown_404(client):
    for path in ["/api/status", "/api/digests", "/api/timeline", "/api/run/log"]:
        resp = client.get(f"{path}?project=nope")
        assert resp.status_code == 404
        assert resp.json() == {"error": "unknown project"}
    assert client.post("/api/run?project=nope", json={}).status_code == 404


# --- timeline ---------------------------------------------------------------------


def test_timeline_empty_output_dir(client):
    assert client.get("/api/timeline").json() == {"days": []}


def test_timeline_multi_day_sorted_desc(client, config_path, make_paper):
    cfg = load_config(config_path)
    for day in (3, 5, 4):
        d = _digest([_item(make_paper)], run_date=date(2026, 7, day))
        deliver(render_digest(d), d, cfg)
    days = client.get("/api/timeline").json()["days"]
    assert [day["date"] for day in days] == ["2026-07-05", "2026-07-04", "2026-07-03"]
    assert all(day["kept"] == 1 and day["scanned"] == 42 for day in days)
    assert days[0]["items"][0]["digest_name"] == "2026-07-05"
    assert days[0]["legacy_html"] is None


def test_timeline_same_day_merge_dedupes_later_file_wins(client, config_path, make_paper):
    cfg = load_config(config_path)
    first = _digest(
        [_item(make_paper, "2507.00001", "Old Title"), _item(make_paper, "2507.00002", "Kept")],
        scanned=42,
    )
    deliver(render_digest(first), first, cfg)  # 2026-07-05
    second = _digest(
        [_item(make_paper, "2507.00001", "New Title"), _item(make_paper, "2507.00003", "Added")],
        scanned=99,
    )
    deliver(render_digest(second), second, cfg)  # 2026-07-05-2

    days = client.get("/api/timeline").json()["days"]
    assert len(days) == 1
    day = days[0]
    assert day["date"] == "2026-07-05"
    assert day["scanned"] == 99  # the latest file's value
    assert day["kept"] == 3
    by_id = {item["paper"]["arxiv_id"]: item for item in day["items"]}
    assert set(by_id) == {"2507.00001", "2507.00002", "2507.00003"}
    assert by_id["2507.00001"]["paper"]["title"] == "New Title"
    assert by_id["2507.00001"]["digest_name"] == "2026-07-05-2"
    assert by_id["2507.00002"]["digest_name"] == "2026-07-05"
    assert by_id["2507.00003"]["digest_name"] == "2026-07-05-2"


def test_timeline_legacy_md_only_day_renders_latest_md(client, config_path):
    out = Path(load_config(config_path).delivery.output_dir)
    out.mkdir(parents=True)
    (out / "2026-07-01.md").write_text("# first pass\n", encoding="utf-8")
    (out / "2026-07-01-2.md").write_text("# second pass\n", encoding="utf-8")
    days = client.get("/api/timeline").json()["days"]
    assert len(days) == 1
    day = days[0]
    assert day["date"] == "2026-07-01"
    assert day["scanned"] is None
    assert day["kept"] is None
    assert day["items"] == []
    assert "<h1>second pass</h1>" in day["legacy_html"]


def test_timeline_mixed_day_json_wins_over_stray_legacy(client, config_path, make_paper):
    cfg = load_config(config_path)
    d = _digest([_item(make_paper)])
    deliver(render_digest(d), d, cfg)  # 2026-07-05.md + .json
    out = Path(cfg.delivery.output_dir)
    (out / "2026-07-05-9.md").write_text("# stray legacy\n", encoding="utf-8")
    days = client.get("/api/timeline").json()["days"]
    assert len(days) == 1
    assert days[0]["kept"] == 1
    assert days[0]["legacy_html"] is None


# --- run endpoints against a resolved project --------------------------------------


def test_run_endpoint_uses_resolved_project_config(client, monkeypatch):
    assert _create_project(client, "other").status_code == 200
    assert client.get("/api/run/log").json()["project"] is None  # nothing ran yet

    seen = {}

    def fake_run_pipeline(config, *, refresh_profile=False, stop_requested=None):
        seen["project"] = config.project.name
        seen["output_dir"] = config.delivery.output_dir
        return None

    monkeypatch.setattr(webapp, "run_pipeline", fake_run_pipeline)
    resp = client.post("/api/run?project=other", json={})
    assert resp.status_code == 202
    assert _wait_for(lambda: client.get("/api/run/log").json()["result"] is not None)
    log = client.get("/api/run/log").json()
    assert log["result"] == "ok: no digest written"
    assert log["project"] == "other"
    assert seen["project"] == "other"
    assert "rd-home" in seen["output_dir"]  # the created project's own output dir


def test_profile_refresh_uses_resolved_project_config(client, monkeypatch):
    assert _create_project(client, "other").status_code == 200
    seen = {}
    monkeypatch.setattr(webapp.llm, "get_backend", lambda config: "backend-sentinel")

    def fake_get_profile(backend, config, loader, *, force_refresh=False):
        seen["project"] = config.project.name
        return _profile(datetime.now(timezone.utc))

    monkeypatch.setattr(webapp, "get_profile", fake_get_profile)
    assert client.post("/api/profile/refresh?project=other").status_code == 202
    assert _wait_for(lambda: client.get("/api/run/log").json()["result"] is not None)
    assert client.get("/api/run/log").json()["project"] == "other"
    assert seen["project"] == "other"
    assert client.post("/api/profile/refresh?project=nope").status_code == 404


# --- daily scheduler -------------------------------------------------------------


def _add_schedule(config_path, daily_at="07:30", frequency=None, weekday=None):
    text = config_path.read_text(encoding="utf-8")
    block = f'schedule:\n  daily_at: "{daily_at}"\n'
    if frequency:
        block += f"  frequency: {frequency}\n"
    if weekday:
        block += f"  weekday: {weekday}\n"
    config_path.write_text(text + block, encoding="utf-8")


class _Trigger:
    """Stands in for the run-start callback; returns .result and counts calls."""

    def __init__(self, result=True):
        self.result = result
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.result


def test_scheduler_fires_late_start_catches_up_and_marks_day(config_path):
    _add_schedule(config_path)  # daily_at 07:30
    trigger = _Trigger()
    sched = webapp.DailyScheduler(config_path, trigger)
    # catch-up: first tick at 09:00 fires immediately
    assert sched.tick(now=datetime(2026, 7, 6, 9, 0)) is True
    assert trigger.calls == 1
    # in-memory mark: the same day never fires twice, even before the digest
    # file has landed on disk
    assert sched.tick(now=datetime(2026, 7, 6, 9, 1)) is False
    assert trigger.calls == 1
    # a new day fires again
    assert sched.tick(now=datetime(2026, 7, 7, 7, 30)) is True
    assert trigger.calls == 2


def test_scheduler_skips_before_time(config_path):
    _add_schedule(config_path)
    trigger = _Trigger()
    sched = webapp.DailyScheduler(config_path, trigger)
    assert sched.tick(now=datetime(2026, 7, 6, 7, 29)) is False
    assert trigger.calls == 0


def test_scheduler_skips_when_digest_already_on_disk(config_path):
    _add_schedule(config_path)
    out = Path(load_config(config_path).delivery.output_dir)
    out.mkdir(parents=True)
    (out / "2026-07-06.md").write_text("# digest\n", encoding="utf-8")
    trigger = _Trigger()
    sched = webapp.DailyScheduler(config_path, trigger)
    assert sched.tick(now=datetime(2026, 7, 6, 9, 0)) is False
    assert trigger.calls == 0
    # a same-day rerun file counts as "ran today" too
    (out / "2026-07-06.md").unlink()
    (out / "2026-07-06-2.md").write_text("# rerun\n", encoding="utf-8")
    assert sched.tick(now=datetime(2026, 7, 6, 9, 0)) is False
    assert trigger.calls == 0


def test_scheduler_without_consent_warns_once_per_day(
    config_path, rd_home, monkeypatch, caplog
):
    _add_schedule(config_path)
    _revoke_consent(rd_home)
    monkeypatch.setattr(webapp.llm, "would_use_claude_code", lambda config: True)
    trigger = _Trigger()
    sched = webapp.DailyScheduler(config_path, trigger)
    with caplog.at_level(logging.WARNING):
        assert sched.tick(now=datetime(2026, 7, 6, 9, 0)) is False
        assert sched.tick(now=datetime(2026, 7, 6, 9, 1)) is False  # no re-warn
        assert sched.tick(now=datetime(2026, 7, 7, 9, 0)) is False  # new day warns
    assert trigger.calls == 0
    warnings = [r for r in caplog.records if "consent" in r.getMessage()]
    assert len(warnings) == 2


def test_scheduler_retries_next_tick_when_slot_busy(config_path):
    _add_schedule(config_path)
    trigger = _Trigger(result=False)  # the shared run slot is busy
    sched = webapp.DailyScheduler(config_path, trigger)
    assert sched.tick(now=datetime(2026, 7, 6, 9, 0)) is False
    assert trigger.calls == 1
    # the day was not marked as fired: the next tick tries again
    trigger.result = True
    assert sched.tick(now=datetime(2026, 7, 6, 9, 1)) is True
    assert trigger.calls == 2


def test_scheduler_noop_without_daily_at(config_path):
    trigger = _Trigger()
    sched = webapp.DailyScheduler(config_path, trigger)
    assert sched.tick(now=datetime(2026, 7, 6, 9, 0)) is False
    assert trigger.calls == 0


def test_scheduler_weekly_fires_only_on_its_weekday(config_path):
    _add_schedule(config_path, frequency="weekly", weekday="monday")
    trigger = _Trigger()
    sched = webapp.DailyScheduler(config_path, trigger)
    # 2026-07-07 is a Tuesday: a weekly Monday schedule stays quiet all day
    assert sched.tick(now=datetime(2026, 7, 7, 9, 0)) is False
    assert trigger.calls == 0
    # the following Monday fires (with catch-up after the time), exactly once
    assert sched.tick(now=datetime(2026, 7, 13, 8, 15)) is True
    assert sched.tick(now=datetime(2026, 7, 13, 8, 16)) is False
    assert trigger.calls == 1


def test_scheduler_trigger_runs_the_api_run_code_path(config_path, monkeypatch):
    _add_schedule(config_path)
    app = webapp.create_app(config_path, start_scheduler=False)
    client = TestClient(app)
    monkeypatch.setattr(
        webapp, "run_pipeline", lambda config, *, refresh_profile=False, stop_requested=None: None
    )
    assert app.state.scheduler.tick(now=datetime(2026, 7, 6, 9, 0)) is True
    assert _wait_for(lambda: client.get("/api/run/log").json()["result"] is not None)
    log = client.get("/api/run/log").json()
    assert log["result"] == "ok: no digest written"
    assert log["project"] == "webproj"


def test_status_schedule_reports_daily_at_and_ran_today(config_path):
    _add_schedule(config_path, daily_at="07:30")
    client = TestClient(webapp.create_app(config_path, start_scheduler=False))
    assert client.get("/api/status").json()["schedule"] == {
        "daily_at": "07:30",
        "frequency": "daily",
        "weekday": "monday",
        "ran_today": False,
    }
    out = Path(load_config(config_path).delivery.output_dir)
    out.mkdir(parents=True)
    (out / f"{date.today().isoformat()}.md").write_text("# d\n", encoding="utf-8")
    assert client.get("/api/status").json()["schedule"]["ran_today"] is True


# --- per-day report --------------------------------------------------------------


def _report_item(make_paper):
    return DigestItem(
        paper=make_paper(arxiv_id="2507.00042", title="Consistency Policies"),
        assessment=PaperAssessment(
            include=True, relevance=9, actionability=8, impact_vs_effort=7,
            whats_new="One-step [[action decoding]] replaces 30-step sampling.",
            what_it_is="Distills the diffusion sampler.",
            why_it_matters="- Targets the slow sampling loop.\n- More detail here.",
            how_to_try="h",
            code_url="https://github.com/x/y",
        ),
    )


def _write_report_day(config_path, make_paper):
    cfg = load_config(config_path)
    d = _digest([_report_item(make_paper)])  # run_date 2026-07-05
    deliver(render_digest(d), d, cfg)


def test_report_html_when_pdf_unavailable(client, config_path, make_paper, monkeypatch):
    _write_report_day(config_path, make_paper)
    monkeypatch.setattr(webapp, "html_to_pdf", lambda html: None)
    resp = client.get("/api/report/2026-07-05")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    text = resp.text
    assert "Consistency Policies" in text
    assert "What’s new:" in text
    # jargon markers stripped, full sentence kept
    assert "One-step action decoding replaces 30-step sampling." in text
    assert "Distills the diffusion sampler." in text
    assert "Why it matters:" in text
    assert "Targets the slow sampling loop." in text
    assert "More detail here" not in text  # first bullet only — stays concise
    assert "published 2026-07-04" in text
    assert "arXiv:2507.00042" in text
    assert "https://github.com/x/y" in text
    assert "webproj" in text  # project name in the header


def test_report_pdf_attachment_when_renderer_available(
    client, config_path, make_paper, monkeypatch
):
    _write_report_day(config_path, make_paper)
    monkeypatch.setattr(webapp, "html_to_pdf", lambda html: b"%PDF-1.4 fake")
    resp = client.get("/api/report/2026-07-05")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.headers["content-disposition"] == (
        'attachment; filename="digest-report-2026-07-05.pdf"'
    )
    assert resp.content == b"%PDF-1.4 fake"
    # ?format=html bypasses the PDF renderer entirely
    resp = client.get("/api/report/2026-07-05?format=html")
    assert resp.headers["content-type"].startswith("text/html")
    assert "Consistency Policies" in resp.text


def test_report_404s(client, config_path):
    assert client.get("/api/report/2099-01-01").status_code == 404  # no digest
    assert client.get("/api/report/not-a-date").status_code == 404  # bad format
    assert client.get("/api/report/2026-07-05?project=nope").status_code == 404
    # a legacy markdown-only day has no structured items to report on
    out = Path(load_config(config_path).delivery.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "2026-07-01.md").write_text("# old digest\n", encoding="utf-8")
    assert client.get("/api/report/2026-07-01").status_code == 404


def test_html_to_pdf_uses_headless_chrome(monkeypatch):
    monkeypatch.setattr(report, "find_chrome", lambda: "/fake/chrome")
    calls = {}

    def fake_run(cmd, **kwargs):
        calls["cmd"] = cmd
        calls["timeout"] = kwargs.get("timeout")
        out = next(a for a in cmd if a.startswith("--print-to-pdf=")).split("=", 1)[1]
        Path(out).write_bytes(b"%PDF-fake")
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(report.subprocess, "run", fake_run)
    assert report.html_to_pdf("<html></html>") == b"%PDF-fake"
    assert calls["cmd"][0] == "/fake/chrome"
    assert "--headless" in calls["cmd"]
    assert calls["timeout"] == report.PDF_TIMEOUT


def test_html_to_pdf_without_chrome_returns_none(monkeypatch):
    monkeypatch.setattr(report, "find_chrome", lambda: None)
    monkeypatch.setattr(
        report.subprocess, "run",
        lambda *a, **k: pytest.fail("no subprocess without a chrome binary"),
    )
    assert report.html_to_pdf("<html></html>") is None


def test_html_to_pdf_render_failure_is_nonfatal(monkeypatch, caplog):
    monkeypatch.setattr(report, "find_chrome", lambda: "/fake/chrome")
    monkeypatch.setattr(
        report.subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout=b"", stderr=b"boom"),
    )
    with caplog.at_level(logging.WARNING):
        assert report.html_to_pdf("<html></html>") is None
    assert "serving HTML instead" in caplog.text


# --- consent ------------------------------------------------------------------


def _revoke_consent(rd_home):
    (rd_home / "consent.json").unlink()


def test_consent_get_post_roundtrip(client, rd_home):
    _revoke_consent(rd_home)
    assert client.get("/api/consent").json() == {"granted": False, "granted_at": None}
    assert client.post("/api/consent").json() == {"ok": True}
    body = client.get("/api/consent").json()
    assert body["granted"] is True
    assert isinstance(body["granted_at"], str)
    # written to the same file the CLI/backend consult
    data = json.loads((rd_home / "consent.json").read_text(encoding="utf-8"))
    assert data == {"granted_at": body["granted_at"]}


def test_run_403_without_consent_before_spawning(client, rd_home, monkeypatch):
    _revoke_consent(rd_home)
    monkeypatch.setattr(webapp.llm, "would_use_claude_code", lambda config: True)
    monkeypatch.setattr(
        webapp, "run_pipeline",
        lambda *a, **k: pytest.fail("run_pipeline must not be reached without consent"),
    )
    for post in (
        lambda: client.post("/api/run", json={}),
        lambda: client.post("/api/profile/refresh"),
    ):
        resp = post()
        assert resp.status_code == 403
        assert resp.json() == {"error": "consent required"}
    # nothing was spawned: the job slot is untouched
    log = client.get("/api/run/log").json()
    assert log["running"] is False
    assert log["lines"] == []
    assert log["result"] is None

    # granting through the API unblocks the retry (the frontend's dialog flow)
    assert client.post("/api/consent").json() == {"ok": True}
    monkeypatch.setattr(
        webapp, "run_pipeline", lambda config, *, refresh_profile=False, stop_requested=None: None
    )
    assert client.post("/api/run", json={}).status_code == 202
    assert _wait_for(lambda: client.get("/api/run/log").json()["result"] is not None)


def test_run_without_consent_api_backend_not_blocked(client, rd_home, monkeypatch):
    _revoke_consent(rd_home)
    monkeypatch.setattr(webapp.llm, "would_use_claude_code", lambda config: False)
    monkeypatch.setattr(
        webapp, "run_pipeline", lambda config, *, refresh_profile=False, stop_requested=None: None
    )
    assert client.post("/api/run", json={}).status_code == 202
    assert _wait_for(lambda: client.get("/api/run/log").json()["result"] is not None)


def test_run_with_consent_never_asks_backend_question(client, monkeypatch):
    # consent granted (fixture): the would-use predicate must not even run
    monkeypatch.setattr(
        webapp.llm, "would_use_claude_code",
        lambda config: pytest.fail("must short-circuit on granted consent"),
    )
    monkeypatch.setattr(
        webapp, "run_pipeline", lambda config, *, refresh_profile=False, stop_requested=None: None
    )
    assert client.post("/api/run", json={}).status_code == 202
    assert _wait_for(lambda: client.get("/api/run/log").json()["result"] is not None)


# --- usage --------------------------------------------------------------------


NOW = datetime(2026, 7, 6, 12, 0, tzinfo=timezone.utc)


def _freeze_utc_now(monkeypatch, fixed):
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed if tz is not None else fixed.replace(tzinfo=None)

    monkeypatch.setattr(webapp, "datetime", FrozenDateTime)


def _usage_line(ts, project, model, inp, out, cost):
    return json.dumps({
        "ts": ts, "project": project, "model": model,
        "input_tokens": inp, "output_tokens": out,
        "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
        "cost_usd": cost,
    })


def test_usage_missing_file_returns_zero_aggregates(client):
    body = client.get("/api/usage").json()
    empty = {
        "calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
        "by_model": {},
    }
    assert body["window_hours"] == 5
    assert body["window"] == empty
    assert body["today"] == empty
    assert body["all_time"] == empty
    assert body["by_project"] == {}
    assert "Claude Code" in body["note"]


def test_usage_aggregates_window_today_all_time(client, rd_home, monkeypatch):
    _freeze_utc_now(monkeypatch, NOW)  # NOW = 2026-07-06 12:00 UTC; window >= 07:00
    haiku, opus = "claude-haiku-4-5", "claude-opus-4-8"
    lines = [
        _usage_line("2026-07-06T11:30:00+00:00", "webproj", haiku, 100, 10, 0.25),
        _usage_line("2026-07-06T11:45:00+00:00", "other", opus, 200, 20, 0.5),
        # today but older than the rolling 5h window
        _usage_line("2026-07-06T06:30:00+00:00", "webproj", haiku, 50, 5, 0.125),
        # yesterday: all_time only
        _usage_line("2026-07-05T23:00:00+00:00", "webproj", haiku, 7, 3, 2.0),
        # exactly on the window boundary: included
        _usage_line("2026-07-06T07:00:00+00:00", "webproj", haiku, 4, 2, 0.25),
        # naive timestamp reads as UTC; missing project buckets under "unknown"
        json.dumps({"ts": "2026-07-06T11:00:00", "model": haiku,
                    "input_tokens": 1, "output_tokens": 1, "cost_usd": 1.0}),
        "{malformed jsonl",                                    # skipped
        json.dumps({"model": haiku, "input_tokens": 999}),     # no ts: skipped
        json.dumps([1, 2, 3]),                                 # not an object: skipped
    ]
    (rd_home / "usage.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    body = client.get("/api/usage").json()
    assert body["window_hours"] == 5
    assert body["window"] == {
        "calls": 4, "input_tokens": 305, "output_tokens": 33, "cost_usd": 2.0,
        "by_model": {
            haiku: {"calls": 3, "input_tokens": 105, "output_tokens": 13, "cost_usd": 1.5},
            opus: {"calls": 1, "input_tokens": 200, "output_tokens": 20, "cost_usd": 0.5},
        },
    }
    assert body["today"] == {
        "calls": 5, "input_tokens": 355, "output_tokens": 38, "cost_usd": 2.125,
        "by_model": {
            haiku: {"calls": 4, "input_tokens": 155, "output_tokens": 18, "cost_usd": 1.625},
            opus: {"calls": 1, "input_tokens": 200, "output_tokens": 20, "cost_usd": 0.5},
        },
    }
    assert body["all_time"] == {
        "calls": 6, "input_tokens": 362, "output_tokens": 41, "cost_usd": 4.125,
        "by_model": {
            haiku: {"calls": 5, "input_tokens": 162, "output_tokens": 21, "cost_usd": 3.625},
            opus: {"calls": 1, "input_tokens": 200, "output_tokens": 20, "cost_usd": 0.5},
        },
    }
    # by_project is AGG-lite: no by_model nesting
    assert body["by_project"] == {
        "webproj": {"calls": 4, "input_tokens": 161, "output_tokens": 20, "cost_usd": 2.625},
        "other": {"calls": 1, "input_tokens": 200, "output_tokens": 20, "cost_usd": 0.5},
        "unknown": {"calls": 1, "input_tokens": 1, "output_tokens": 1, "cost_usd": 1.0},
    }
    assert "/usage" in body["note"]


def test_usage_entries_with_garbage_values_count_as_zero(client, rd_home):
    (rd_home / "usage.jsonl").write_text(
        json.dumps({
            "ts": datetime.now(timezone.utc).isoformat(), "project": "webproj",
            "model": "claude-haiku-4-5", "input_tokens": "many",
            "output_tokens": None, "cost_usd": "free",
        }) + "\n",
        encoding="utf-8",
    )
    body = client.get("/api/usage").json()
    assert body["all_time"]["calls"] == 1
    assert body["all_time"]["input_tokens"] == 0
    assert body["all_time"]["output_tokens"] == 0
    assert body["all_time"]["cost_usd"] == 0


def test_run_log_reports_usage_delta_for_the_job(client, rd_home, monkeypatch):
    usage_path = rd_home / "usage.jsonl"
    ts = datetime.now(timezone.utc).isoformat()
    # a pre-existing line from an earlier run must not count toward this job
    usage_path.write_text(
        _usage_line(ts, "webproj", "claude-haiku-4-5", 1000, 100, 9.0) + "\n",
        encoding="utf-8",
    )

    def fake_run_pipeline(config, *, refresh_profile=False, stop_requested=None):
        with usage_path.open("a", encoding="utf-8") as fh:
            fh.write(_usage_line(ts, "webproj", "claude-haiku-4-5", 10, 2, 0.25) + "\n")
            fh.write("garbage line\n")  # malformed lines don't break the delta
            fh.write(_usage_line(ts, "webproj", "claude-opus-4-8", 30, 4, 0.5) + "\n")
        return None

    monkeypatch.setattr(webapp, "run_pipeline", fake_run_pipeline)
    assert client.post("/api/run", json={}).status_code == 202
    assert _wait_for(lambda: client.get("/api/run/log").json()["result"] is not None)
    log = client.get("/api/run/log").json()
    assert log["usage"] == {
        "calls": 2, "input_tokens": 40, "output_tokens": 6, "cost_usd": 0.75,
    }


def test_repos_put_rewrites_only_the_repos_list(client, config_path):
    config_path.write_text(
        config_path.read_text(encoding="utf-8")
        + "# keep me\nrepos:\n  - /old/one\n\narxiv:\n  lookback_days: 3\n",
        encoding="utf-8",
    )
    wanted = ["https://github.com/o/r", "/Users/me/My Repos/x"]
    resp = client.put("/api/repos", json={"repos": wanted + ["  ", wanted[0]]})
    assert resp.status_code == 200 and resp.json()["repos"] == wanted
    cfg = load_config(config_path)
    assert cfg.repos == wanted and cfg.arxiv.lookback_days == 3
    assert "# keep me" in config_path.read_text(encoding="utf-8")
    assert client.put("/api/repos", json={"repos": []}).status_code == 200
    assert load_config(config_path).repos == []
