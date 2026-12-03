"""Command-line interface."""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Optional

import anthropic
import requests

from . import llm
from .config import ConfigError, load_config
from .memory import Memory
from .models import ProjectProfile
from .pipeline import run_pipeline
from .profiler import get_profile, is_fresh, load_cached_profile
from . import github_accounts
from .repo_reader import read_repos
from .templates import CONFIG_TEMPLATE


def cmd_init(args) -> int:
    path = Path(args.config)
    if path.exists():
        print(f"{path} already exists — not overwriting.", file=sys.stderr)
        return 1
    path.write_text(CONFIG_TEMPLATE)
    print(f"Wrote {path}.")
    print("Edit it (project description, repos, arXiv categories), then run:")
    print("  research-digest run")
    return 0


def _render_profile(profile: ProjectProfile) -> str:
    """Human-readable layout for the `profile` command."""
    lines = [
        f"Mission: {profile.mission}",
        "",
        f"Progress: {profile.progress}",
        "",
        "Components:",
    ]
    lines += [f"  - {c.name} [{c.status}]: {c.needs}" for c in profile.components]
    lines += ["", "Next steps:"]
    lines += [f"  - {s}" for s in profile.next_steps]
    lines += ["", f"Summary: {profile.summary}", "", "Current focus:"]
    lines += [f"  - {f}" for f in profile.current_focus]
    lines += ["", "Pain points:"]
    lines += [f"  - {p}" for p in profile.pain_points]
    lines += [
        "",
        f"Stack: {', '.join(profile.stack)}",
        f"Keywords: {', '.join(profile.keywords)}",
        f"Adjacent research areas: {', '.join(profile.cross_domain_hints)}",
    ]
    return "\n".join(lines)


def cmd_profile(args) -> int:
    config = load_config(args.config)
    profile = None if args.refresh else load_cached_profile(config.state_dir)
    if profile is not None and not is_fresh(
        profile, config.profile.max_age_hours, config.repos
    ):
        profile = None  # stale cache: rebuild below
    if profile is None:
        backend = llm.get_backend(config)
        profile = get_profile(
            backend,
            config,
            lambda: read_repos(
                config.repos, config.github_token(), pull=config.profile.pull_repos,
                token_for=github_accounts.token_for_repo,
            ),
            force_refresh=args.refresh,
        )
    print(_render_profile(profile))
    print(
        f"\n(generated {profile.generated_at:%Y-%m-%d %H:%M} UTC "
        f"from {len(profile.sources)} source(s))"
    )
    return 0


def cmd_run(args) -> int:
    config = load_config(args.config)
    path = run_pipeline(
        config, refresh_profile=args.refresh_profile, dry_run=args.dry_run
    )
    if path:
        print(f"Digest written: {path}")
    return 0


def cmd_consent(args) -> int:
    granted = llm.consent_granted_at()
    if granted:
        print(f"Consent already granted at {granted} ({llm.consent_path()}).")
        return 0
    if args.yes:
        print(llm.CONSENT_EXPLANATION)
        llm.grant_consent()
        print("Consent granted.")
        return 0
    if not sys.stdin.isatty():
        print(llm.CONSENT_EXPLANATION)
        print(
            "Error: stdin is not a terminal — rerun as `research-digest consent --yes` "
            "to grant consent non-interactively.",
            file=sys.stderr,
        )
        return 1
    if llm.prompt_for_consent():
        print("Consent granted.")
        return 0
    print("Consent not granted.")
    return 1


def cmd_rate(args) -> int:
    config = load_config(args.config)
    memory = Memory.load(config.state_dir)
    memory.add_rating(args.arxiv_id, args.rating, note=args.note)
    memory.save()
    print(f"Recorded '{args.rating}' for {args.arxiv_id}. Future runs will use this feedback.")
    return 0


def cmd_history(args) -> int:
    config = load_config(args.config)
    out = Path(config.delivery.output_dir)
    digests = sorted(out.glob("*.md")) if out.exists() else []
    print(f"Digests ({len(digests)}):")
    for d in digests:
        print(f"  {d}")
    memory = Memory.load(config.state_dir)
    print(f"Papers in memory: {memory.seen_count}")
    feedback = memory.recent_feedback(5)
    if feedback:
        print("Recent feedback:")
        print(feedback)
    adopted = memory.adopted_papers()
    if adopted:
        print("Adopted papers:")
        print("\n".join(adopted))
    return 0


def cmd_schedule(args) -> int:
    config = load_config(args.config)
    exe = shutil.which("research-digest") or str(Path(sys.prefix) / "bin" / "research-digest")
    cwd = Path.cwd()
    config_path = Path(args.config).resolve()
    state_dir = Path(config.state_dir)
    log_dir = state_dir if state_dir.is_absolute() else cwd / state_dir
    # cron and launchd run with a minimal PATH (/usr/bin:/bin) that misses the
    # `claude` binary, so subscription-backend scheduled runs would die. Embed
    # its directory when we can resolve it; api-backend users without the CLI
    # get the plain lines.
    claude = shutil.which("claude")
    sched_path = f"{Path(claude).parent}:/usr/bin:/bin" if claude else None
    cron_env = f'PATH="{sched_path}" ' if sched_path else ""
    print("Run the digest every morning at 07:30 with cron (crontab -e):\n")
    print(
        f'  30 7 * * * mkdir -p "{log_dir}" && cd "{cwd}" && '
        f'{cron_env}"{exe}" --config "{config_path}" run >> "{log_dir}/cron.log" 2>&1\n'
    )
    env_block = ""
    if sched_path:
        env_block = (
            "\n    <key>EnvironmentVariables</key>"
            f"\n    <dict><key>PATH</key><string>{sched_path}</string></dict>"
        )
    print("On macOS, a LaunchAgent survives sleep/reboots better. Save this as")
    print("~/Library/LaunchAgents/com.research-digest.daily.plist and run")
    print("`launchctl load ~/Library/LaunchAgents/com.research-digest.daily.plist`:\n")
    print(f"""  <?xml version="1.0" encoding="UTF-8"?>
  <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
    "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
  <plist version="1.0"><dict>
    <key>Label</key><string>com.research-digest.daily</string>
    <key>ProgramArguments</key>
    <array><string>{exe}</string><string>--config</string><string>{config_path}</string><string>run</string></array>
    <key>WorkingDirectory</key><string>{cwd}</string>{env_block}
    <key>StartCalendarInterval</key>
    <dict><key>Hour</key><integer>7</integer><key>Minute</key><integer>30</integer></dict>
    <key>StandardOutPath</key><string>{log_dir}/launchd.log</string>
    <key>StandardErrorPath</key><string>{log_dir}/launchd.log</string>
  </dict></plist>""")
    return 0


def cmd_ui(args) -> int:
    # Lazy imports: the rest of the CLI must keep working when the web extras
    # are missing, and this failure should name the absent package.
    try:
        import uvicorn

        from .webapp import create_app
    except ModuleNotFoundError as exc:
        print(
            f"Error: the web UI needs the '{exc.name}' package. "
            'Install it with:  pip install "fastapi>=0.115" "uvicorn>=0.30" "markdown>=3.5"',
            file=sys.stderr,
        )
        return 1
    import threading
    import webbrowser

    config_path = Path(args.config).resolve()
    load_config(config_path)  # fail fast with the usual friendly config errors
    app = create_app(config_path)
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        timer = threading.Timer(1.0, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()
    print(f"research-digest UI: {url}  (Ctrl-C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    # Shared --config option, accepted both before and after the subcommand.
    # SUPPRESS keeps the subparser from clobbering a value (or the default)
    # already parsed at the top level.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="path to config.yaml (may also be given before the subcommand)",
    )
    parser = argparse.ArgumentParser(
        prog="research-digest",
        description="Codebase-aware daily research digest: reads your repos, filters "
        "new arXiv papers by fit to your current problems, and tells you how to use them.",
    )
    parser.add_argument("--config", default="config.yaml", help="path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", parents=[common], help="create a starter config.yaml")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("profile", parents=[common],
                       help="build or show the project state profile")
    p.add_argument("--refresh", action="store_true", help="force a rebuild from the repos")
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("run", parents=[common], help="run the full daily pipeline")
    p.add_argument("--dry-run", action="store_true",
                   help="fetch and count papers only; no LLM calls, no writes")
    p.add_argument("--refresh-profile", action="store_true",
                   help="rebuild the project profile before running")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("consent", parents=[common],
                       help="grant the one-time consent to run LLM calls on your "
                            "Claude subscription (Claude Code login)")
    p.add_argument("--yes", action="store_true",
                   help="grant consent without prompting (for scripts/non-TTY)")
    p.set_defaults(func=cmd_consent)

    p = sub.add_parser("rate", parents=[common],
                       help="record feedback on a recommended paper (phase 3)")
    p.add_argument("arxiv_id")
    p.add_argument("rating", choices=["up", "down", "adopted"],
                   help='adopted = "we actually used this in our code"')
    p.add_argument("--note", default="", help="why it was/wasn't useful")
    p.set_defaults(func=cmd_rate)

    p = sub.add_parser("history", parents=[common],
                       help="list past digests, memory size, recent feedback")
    p.set_defaults(func=cmd_history)

    p = sub.add_parser("schedule", parents=[common],
                       help="print cron/launchd instructions for the daily run")
    p.set_defaults(func=cmd_schedule)

    p = sub.add_parser("ui", parents=[common],
                       help="serve the local web UI on 127.0.0.1")
    p.add_argument("--port", type=int, default=8377, help="port to listen on")
    p.add_argument("--no-browser", action="store_true",
                   help="do not open a browser tab automatically")
    p.set_defaults(func=cmd_ui)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1
    except requests.RequestException as exc:
        print(f"Network error talking to arXiv/GitHub: {exc}", file=sys.stderr)
        return 1
    except llm.CredentialsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except anthropic.APIError as exc:
        print(f"Anthropic API error: {exc}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        # e.g. Claude Code CLI failures or all-chunks-failed aborts.
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
