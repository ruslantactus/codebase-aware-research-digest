# Codebase-Aware Research Digest

A daily research-monitoring system that understands what your team is actually
building, filters the day's new arXiv papers against your real code, and tells
you specifically how each relevant paper could help your current work.

Existing paper recommenders model you from your *reading history*. This tool
models you from your *repositories* — README, recent commits, open issues,
TODOs, configs, and dependency manifests — so relevance tracks what you are
building **this week**, not what you liked six months ago. Every
recommendation comes with a code-aware "how to try it" note and cites the
profile evidence (pain point, issue, file) that drove it.

## How it works

Each run executes four stages:

1. **Ingest** — pull the day's new submissions from the arXiv API for your
   categories (`cs.RO`, `cs.LG`, …).
2. **Model our state** — read your repos (GitHub URLs, public or private, or
   local paths) and distill the signals into a compact **project state
   profile**: summary, current focus, pain points, stack, search keywords, and
   cross-domain research hints. The profile is cached and auto-refreshed when
   older than `profile.max_age_hours`, so it always reflects today's work.
3. **Filter & rank** — a cheap triage pass (Claude Haiku) scores every new
   paper for *fit to your current problems* (not topical similarity; papers
   from adjacent fields that address a stated pain point score high). The
   survivors get a deep review (Claude Opus, adaptive thinking) scoring
   relevance, actionability, and impact-vs-effort.
4. **Annotate & deliver** — each keeper gets a note: what it is, why it
   matters *to your system*, how to try it (which file/module, the minimal
   experiment, expected effect, rough effort), evidence, and links (abstract,
   PDF, code when released). Delivered as `digests/YYYY-MM-DD.md`, optionally
   also to Slack.

A day with nothing genuinely relevant produces an honest "nothing cleared the
bar" digest — no filler.

On top of the daily loop:

- **Memory** — every scanned paper is remembered; nothing is resurfaced on
  later runs.
- **Feedback** — `research-digest rate <id> up|down --note "…"` records what
  you found useful; recent feedback is injected into future triage and
  analysis prompts to sharpen the filter.

## Quickstart

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e .

# Anthropic credentials: export ANTHROPIC_API_KEY=…  (or use `ant auth login`)
# Private repos / higher rate limits (optional): export GITHUB_TOKEN=…

.venv/bin/research-digest init      # writes config.yaml — edit it
.venv/bin/research-digest run --dry-run   # sanity check: fetch + counts, no LLM calls
.venv/bin/research-digest profile   # build & inspect the project state profile
.venv/bin/research-digest run       # produce today's digest
```

Edit `config.yaml` (see `config.example.yaml`) to set your project seed
description, repositories, arXiv categories, and filter aggressiveness.

## Commands

| Command | Purpose |
|---|---|
| `research-digest init` | Create a starter `config.yaml`. |
| `research-digest profile [--refresh]` | Build (or show the cached) project state profile. |
| `research-digest run [--dry-run] [--refresh-profile]` | Run the full pipeline and write the digest. |
| `research-digest rate <arxiv_id> up\|down [--note …]` | Record feedback on a recommendation. |
| `research-digest history` | List past digests, memory size, recent feedback. |
| `research-digest schedule` | Print cron / macOS launchd instructions for the daily run. |

Every command accepts `--config path/to/config.yaml` (before or after the
subcommand); the default is `./config.yaml`. Unknown keys in the config file
are rejected with an error naming the key, so typos fail fast.

## Repo access & trust

- **Read-only.** The tool reads repos to understand them; it never writes.
- **Scoped.** Only the repos listed in `config.yaml` are ever accessed; remove
  one and it disappears from the next profile rebuild.
- **Private repos** use a token from the env var named by `github_token_env`
  (a fine-grained PAT with read-only *Contents* + *Issues* is enough). The
  token never leaves your machine except in requests to `api.github.com`.
- **Transparent.** Every digest item lists the profile evidence that drove it.

## Cost notes

Triage uses `claude-haiku-4-5` in batches of 20 abstracts, so scanning a few
hundred papers is cheap. Deep review (`claude-opus-4-8`) runs only on triage
survivors and the profile rebuild runs at most once per `max_age_hours`. A
typical day is a handful of Opus calls. Models are configurable in
`config.yaml`.

## Scheduling

`research-digest schedule` prints a ready-to-paste crontab line and a macOS
LaunchAgent plist. Point it at the morning hour you want the digest waiting in
`digests/`.

## Development

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

All LLM- and network-dependent modules are tested against fakes; the test
suite needs no API keys and makes no network calls.
