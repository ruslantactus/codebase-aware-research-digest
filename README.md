# Codebase-Aware Research Digest

A daily research-monitoring system that understands what you are actually
building, filters the day's new papers against your real code, and tells
you specifically how each relevant paper could help your current work.

Existing paper recommenders model you from your *reading history*. This tool
models you from your *repositories* — README, design docs, recent commits,
open pull requests, open issues, TODOs, configs, and dependency manifests —
so relevance tracks what you are building **this week**, not what you liked
six months ago. Every recommendation comes with a code-aware "how to try it"
note and cites the profile evidence (pain point, issue, file) that drove it.

## How it works

Each run executes four stages:

1. **Ingest** — pull new submissions from the arXiv API for your categories
   (`cs.RO`, `cs.LG`, …), merged with Hugging Face's curated
   [daily papers](https://huggingface.co/papers) feed (the successor to
   Papers with Code), deduped by arXiv id. The HF feed also contributes
   verified code links for papers that ship implementations.
2. **Model your state** — read your repos (GitHub URLs, public or private, or
   local paths) and distill the signals into a compact **project state
   profile**: summary, current focus, pain points, stack, search keywords,
   and cross-domain research hints. The profile is cached and rebuilt when
   older than `profile.max_age_hours` — or immediately when you change the
   repo list, so removed repos stop influencing digests at once.
3. **Filter & rank** — a cheap triage pass (Claude Haiku) scores every new
   paper for *fit to your current problems* (not topical similarity; papers
   from adjacent fields that address a stated pain point score high). The
   survivors get a deep review (Claude Opus) scoring relevance,
   actionability, and impact-vs-effort.
4. **Annotate & deliver** — each keeper gets a note: what it is, why it
   matters *to your system* (including when it builds on a paper you've
   already adopted), how to try it — which file/module, the minimal
   experiment, expected effect, rough effort, and whether it drops cleanly
   into your stack — plus evidence and links (abstract, PDF, code when it
   exists). Delivered as `digests/YYYY-MM-DD.md`, and optionally to Slack,
   email, or Notion.

A day with nothing genuinely relevant produces an honest "nothing cleared the
bar" digest — no filler.

On top of the daily loop:

- **Memory** — every scanned paper is remembered; nothing is resurfaced on
  later runs.
- **Feedback** — `research-digest rate <id> up|down|adopted --note "…"`
  records what you found useful; recent feedback sharpens future triage, and
  papers marked `adopted` (you actually use them in your code) are tracked
  forever so new work that extends them is called out explicitly.

## No API key needed

The tool talks to Claude through one of two backends (`models.backend`):

- **`claude-code`** — runs headless [Claude Code](https://claude.com/claude-code)
  calls using the login you already have. Usage counts against your Claude
  Pro/Max plan's allowance instead of API billing. A typical daily run —
  one profile build, a dozen Haiku triage calls, a handful of Opus deep
  reads — fits comfortably in a Max plan's window.
- **`api`** — the Anthropic SDK with `ANTHROPIC_API_KEY` (token-billed).

The default, **`auto`**, uses an API key if one is exported and otherwise
falls back to your Claude Code login. When the backend is explicitly
`claude-code`, API-key env vars are scrubbed from the subprocess so a
subscription run can never silently bill a key. (The tool always drives the
official `claude` CLI; it never extracts or replays login tokens.)

## Quickstart

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e .

# Credentials: none needed if you're logged in to Claude Code.
# Otherwise: export ANTHROPIC_API_KEY=…
# Private repos / higher rate limits (optional): export GITHUB_TOKEN=…

.venv/bin/research-digest init      # writes config.yaml — edit it
.venv/bin/research-digest ui        # or do everything from the browser instead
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
| `research-digest rate <arxiv_id> up\|down\|adopted [--note …]` | Record feedback; `adopted` = you actually use it. |
| `research-digest history` | List past digests, memory size, feedback, adopted papers. |
| `research-digest schedule` | Print cron / macOS launchd instructions for the daily run. |
| `research-digest ui [--port 8377]` | Open the local web UI — digests, ratings, profile, settings, runs. |

Every command accepts `--config path/to/config.yaml` (before or after the
subcommand); the default is `./config.yaml`. Unknown keys in the config file
are rejected with an error naming the key, so typos fail fast.

## Web UI

`research-digest ui` starts a local server (127.0.0.1 only) and opens the
browser — no terminal needed after that:

- **Digest** — one continuous timeline: dates on the left (Today /
  Yesterday / older) with each day's recommendations as concise cards —
  "Helps with" chips naming the component or pain point a paper advances,
  score meters, bulleted why-it-matters / how-to-try, evidence, links, and
  👍 / 👎 / ★ Adopted rating buttons. The "Run today's digest" button and
  its live log live at the top of this page; a Stop button cancels an
  in-flight run at the next stage boundary (the stage currently talking to
  the model finishes first — a stopped run writes nothing and marks nothing
  as seen, so the next run retries everything from scratch). Each day also
  has a "Download report" button: a concise, peer-shareable summary of that
  day's recommendations (what's new, why it matters, clickable links) —
  delivered as a PDF when Chrome is installed, otherwise as printable HTML.
- **Projects** — the project name (top-left) is a dropdown: switch between
  projects or create a new one (name, repos, categories) without touching
  the terminal; each project keeps its own profile, memory, and timeline.
- **Profile** — the inferred mission, progress, component pillars with
  status chips, and next steps, with a rebuild button.
- **Settings** — edit the config with validation (bad YAML is rejected with
  the error shown, nothing is saved), plus memory and feedback stats.

Runs started from the UI (and the CLI) persist a structured `.json` next to
each digest `.md`; older markdown-only digests still render read-only.

## Repo access & trust

- **Read-only.** The tool reads repos to understand them; it never writes.
- **Scoped.** Only the repos listed in `config.yaml` are ever accessed. To
  scope a repo to a branch or subdirectory, paste a tree URL:
  `https://github.com/owner/repo/tree/mybranch/policy` reads only that
  branch and subtree (issues and PRs stay repo-wide; branch names containing
  `/` aren't supported in URLs). Removing a repo invalidates the cached
  profile immediately.
- **GitHub CLI login.** If `gh` is signed in on this machine, the web UI's
  **Add or remove repos** button (under the header) lists every repo those
  accounts can see — tick the ones the project should read. With several
  `gh` accounts, each repo is read with the account that has access. Tokens
  are fetched from `gh` when needed and never written to disk.
- **Private repos** without `gh` need a GitHub token (a fine-grained PAT with read-only
  *Contents*, *Issues*, and *Pull requests* is enough). Easiest: paste it into the web UI under
  **Settings → GitHub access** — it's verified against GitHub, then stored in
  `~/.research-digest/github_token` with owner-only permissions. Alternatively
  export it in the env var named by `github_token_env` (default
  `GITHUB_TOKEN`), which takes precedence over the stored one. Either way the
  token never leaves your machine except in requests to `api.github.com`.
- **Transparent.** Every digest item lists the profile evidence that drove
  it, and profiles record exactly which repos (and scopes) they were built
  from.

## Paper sources

- **arXiv** — the primary feed; categories and lookback are configurable.
- **Hugging Face daily papers** (`sources.hf_daily_papers`, on by default) —
  community-curated, adds papers category search can miss plus code links.
  It's an unofficial API: if it ever fails, the run continues arXiv-only.
- **Conference proceedings** are deliberately not a source: ~83% of accepted
  papers at major ML venues appear on arXiv as preprints (usually months
  earlier), and OpenReview now gates guest API access behind a browser
  challenge. If you want acceptance signals later, `papers.nips.cc` and
  ICLR's static JSON are zero-auth options worth wiring in.

## Delivery

The markdown file in `delivery.output_dir` is always written and is the
source of truth. Optional broadcasts (each independently fail-soft — a
broken webhook can never eat your digest):

- **Slack** — `slack_webhook_env` names an env var holding a webhook URL.
- **Email** — stdlib SMTP; see the commented `email:` block in the example
  config. Credentials come from env vars; leave them out for internal relays.
- **Notion** — creates a page per digest under `notion.parent_page_id`.
  Export an internal-integration token (default env var `NOTION_TOKEN`) and
  share the parent page with the integration.

## Cost notes

Triage uses `claude-haiku-5-5` in batches of 20 abstracts, so scanning a few
hundred papers is cheap. Deep review (`claude-opus-5-5`) runs only on triage
survivors, and the profile rebuild runs at most once per `max_age_hours`. On
the `claude-code` backend this all draws from your subscription allowance; on
the `api` backend a typical day is a handful of Opus calls.

## Scheduling

The built-in scheduler is the easiest way to get a daily digest. Set a time
in `config.yaml`:

```yaml
schedule:
  daily_at: "07:30"   # 24-hour local time
```

and keep `research-digest ui` running. The server checks about once a minute
and runs the digest for the project it was launched with at — or, crucially,
*after* — the configured time: if the laptop was asleep (or the server was
down) at 07:30, the digest runs as soon as the server is up again and sees
that today's digest is missing. Scheduled runs share the UI's single run
slot, so nothing fires while another run or profile rebuild is in progress,
and they appear in the same timeline and live log as the "Run today's
digest" button. On the `claude-code` backend the one-time consent
(`research-digest consent`, or the UI's dialog) must already be granted;
otherwise the scheduler logs a warning and skips that day.

### True unattended runs (optional)

`research-digest schedule` still prints a ready-to-paste crontab line and a
macOS LaunchAgent plist for running with no UI server at all. Two macOS
caveats:

- **TCC file access.** macOS blocks background agents (cron/launchd) from
  reading `~/Desktop` and `~/Documents`. If your project or repos live
  there, grant **Full Disk Access** to the Python interpreter that runs
  `research-digest` (System Settings → Privacy & Security → Full Disk
  Access) — a one-time, manual step. The in-app scheduler above needs none
  of this, because the UI server runs as a normal foreground app.
- **PATH.** cron and launchd start with a minimal `PATH` that usually lacks
  the `claude` binary, so `schedule` embeds its directory into the printed
  lines automatically when it can find it.

## Development

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

All LLM- and network-dependent modules are tested against fakes; the test
suite needs no API keys and makes no network calls.
