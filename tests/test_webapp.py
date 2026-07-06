import logging
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import research_digest.webapp as webapp
from research_digest.config import load_config
from research_digest.deliver import deliver
from research_digest.digest import render_digest
from research_digest.memory import Memory
from research_digest.models import Digest, DigestItem, PaperAssessment, ProjectProfile
from research_digest.profiler import save_profile


@pytest.fixture
def config_path(tmp_path, monkeypatch):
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
    # Fresh module-level run state per test.
    monkeypatch.setattr(webapp, "RUN_STATE", webapp.RunState())
    return path


@pytest.fixture
def client(config_path):
    return TestClient(webapp.create_app(config_path))


def _digest(items=(), run_date=date(2026, 7, 5)):
    return Digest(
        run_date=run_date,
        project_name="webproj",
        profile_summary="ACT imitation learning on a 6-DoF arm.",
        categories=["cs.RO"],
        papers_scanned=42,
        papers_triaged=3,
        items=list(items),
    )


def _item(make_paper):
    return DigestItem(
        paper=make_paper(title="Consistency Policies"),
        assessment=PaperAssessment(
            include=True, relevance=9, actionability=8, impact_vs_effort=7,
            what_it_is="w", why_it_matters="y", how_to_try="h",
        ),
    )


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
    }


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


# --- run endpoint -------------------------------------------------------------


def test_run_endpoint_lifecycle(client, monkeypatch):
    started, release = threading.Event(), threading.Event()
    calls = {}

    def fake_run_pipeline(config, *, refresh_profile=False):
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
    assert calls == {"refresh_profile": True, "project": "webproj"}


def test_run_endpoint_reports_error_result(client, monkeypatch):
    def fake_run_pipeline(config, *, refresh_profile=False):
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
