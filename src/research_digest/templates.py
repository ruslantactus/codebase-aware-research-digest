"""Text templates (config starter)."""

CONFIG_TEMPLATE = """\
# Codebase-Aware Research Digest — configuration
# Edit this file, then run: research-digest run

project:
  name: My project
  # Seed description: one short paragraph on what you're building and this
  # sprint's priorities. The profile built from your repos refines this.
  description: >
    Describe what your team is building and its current priorities here.

# Repositories to model (Stage 2). GitHub URLs and/or local paths.
# For private repos, export a token in the env var named below
# (a fine-grained PAT with read-only Contents + Issues is enough).
repos: []
#  - https://github.com/your-org/your-repo
#  - ~/code/your-local-repo

github_token_env: GITHUB_TOKEN

arxiv:
  # Categories to watch: https://arxiv.org/category_taxonomy
  categories: [cs.RO, cs.LG]
  # arXiv announces papers with up to several days of lag (weekends and
  # holidays especially), so look back further than a day or two. Memory
  # dedup keeps already-seen papers out of digests, so a generous window
  # is cheap — 4-7 days is recommended.
  lookback_days: 4
  max_results: 500      # hard cap per run

sources:
  # Hugging Face daily papers (https://huggingface.co/papers), the community-
  # curated successor to Papers with Code. Adds papers arXiv category search
  # can miss, plus code links for papers that ship code. Unofficial API — if
  # it fails, the run continues on arXiv alone. Set false to disable.
  hf_daily_papers: true

filter:
  triage_threshold: 6   # 0-10; papers below this never reach deep review
  min_relevance: 6      # deep-review score bars (0-10)
  min_actionability: 5
  max_items: 5          # max recommendations per digest

models:
  triage: claude-haiku-5-5     # cheap pre-rank over all new papers
  analysis: claude-opus-5-5    # profile building + deep assessment
  # How to reach Claude. "auto" (default) uses ANTHROPIC_API_KEY when set,
  # otherwise your Claude Code login (Pro/Max subscription — no API key
  # needed, usage counts against your plan). Force with "api"/"claude-code".
  backend: auto

profile:
  max_age_hours: 24     # rebuild the project profile when older than this
  # Run `git fetch` and fast-forward local repos before reading them, so the
  # profile reflects what's on origin. Fast-forward only: uncommitted work is
  # never touched — a dirty tree or diverged branch is read as-is (with a
  # warning), and an offline/failed fetch falls back to the current checkout.
  pull_repos: false

# Optional in-app scheduler: with a time set, `research-digest ui` runs this
# project's digest daily at that time (24-hour local "HH:MM") while the
# server is up — and catches up on late starts (server started at 09:00 with
# daily_at 07:30 runs immediately if today's digest is missing).
# schedule:
#   daily_at: "07:30"

delivery:
  output_dir: digests
  # Optional: name of an env var holding a Slack incoming-webhook URL.
  slack_webhook_env: null
  # Optional: email the digest via SMTP. Credentials come from the env vars
  # named below — secrets never live in this file. Leave username_env and
  # password_env out for unauthenticated relays (e.g. an internal smarthost).
  # Port 465 uses implicit TLS; any other port upgrades via STARTTLS unless
  # starttls is false.
  # email:
  #   smtp_host: smtp.example.com
  #   smtp_port: 587
  #   starttls: true
  #   username_env: SMTP_USERNAME
  #   password_env: SMTP_PASSWORD
  #   from_addr: digest@example.com
  #   to: [you@example.com]
  # Optional: publish each digest as a Notion page under the parent page
  # below. Export an internal-integration token in the env var named by
  # token_env (default NOTION_TOKEN), and share the parent page with the
  # integration — unshared pages are invisible to it and creation fails.
  # notion:
  #   token_env: NOTION_TOKEN
  #   parent_page_id: 00000000-0000-0000-0000-000000000000

state_dir: .digest_state
"""
