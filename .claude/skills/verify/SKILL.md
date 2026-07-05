---
name: verify
description: How to verify research-digest changes end-to-end — build/launch/drive recipe for the CLI, including the fake-Anthropic-server trick for exercising LLM stages without credentials.
---

# Verifying research-digest

## Handle

```bash
cd "<repo root>"                       # path contains spaces — always quote
.venv/bin/pip install -e ".[dev]"      # once; venv is Python 3.12
BIN="$PWD/.venv/bin/research-digest"
```

Unit suite (CI territory, not verification): `.venv/bin/python -m pytest -q`.

## Drive it (sandbox)

Work in a scratch dir so repo state (`.digest_state/`, `digests/`, `config.yaml`) stays clean:

```bash
mkdir -p /tmp/rd-sandbox && cd /tmp/rd-sandbox
"$BIN" init                                   # writes config.yaml
# edit config.yaml: set repos to a real public repo, lookback_days 3-4
"$BIN" run --dry-run                          # live arXiv fetch, no LLM, no writes
"$BIN" rate 2507.00001 up --note "..."        # feedback loop
"$BIN" history && "$BIN" schedule             # inspection commands
```

Note: arXiv has no announcements on weekends/holidays — a 1-day lookback
legitimately returning 0 papers is not a bug; widen to 3–4 days.

## Exercising the LLM stages without credentials

`scripts/`-free trick: run a fake Anthropic server and point the SDK at it.
A reference implementation lives in the session scratchpad pattern below —
a ~70-line `http.server` that returns schema-valid JSON, branching on the
request's `system` prompt (`"triage"` → TriageBatch first; the analyzer's
system prompt ALSO contains "project state profile", so match the profiler
on `'producing a "project state profile"'`). Triage results must echo real
`arxiv_id`s regex-scraped from the request body.

```bash
python3 fake_anthropic.py &                    # listens on 127.0.0.1:8971
ANTHROPIC_API_KEY=sk-ant-fake ANTHROPIC_BASE_URL=http://127.0.0.1:8971 "$BIN" run
```

This drives: live arXiv → live GitHub repo read → real SDK request path →
triage → analysis → digest written to `digests/YYYY-MM-DD.md`.

## Evidence tricks

- GitHub read really happened: `curl -s https://api.github.com/rate_limit`
  before/after — a profile build consumes ~18 unauthenticated calls
  (60/hr cap; exhaustion exercises the graceful-degradation warnings).
- Same-day rerun must NOT clobber an existing digest ("No new papers;
  keeping today's existing digest …").
- Missing credentials must print a one-line error, not a traceback.

## Gotchas

- Unauthenticated GitHub = 60 req/hr; two profile builds nearly exhaust it.
  Export `GITHUB_TOKEN` for repeated runs.
- `run --dry-run` deliberately stops before Stage 2 — it does not exercise
  repo reading; use `profile --refresh` for that.
