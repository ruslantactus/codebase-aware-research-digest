"""Seen-paper memory and feedback ratings (build phases 3-4)."""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Union

from .models import Paper

log = logging.getLogger(__name__)

MEMORY_FILENAME = "memory.json"


class Memory:
    def __init__(self, path: Path, data: dict):
        self.path = path
        self.data = data
        self.data.setdefault("seen", {})
        self.data.setdefault("ratings", [])

    # -- persistence ---------------------------------------------------

    @classmethod
    def load(cls, state_dir: Union[str, Path]) -> "Memory":
        path = Path(state_dir) / MEMORY_FILENAME
        data: dict = {}
        if path.exists():
            try:
                data = json.loads(path.read_text())
            except json.JSONDecodeError as exc:
                log.warning("Ignoring corrupt memory file %s: %s", path, exc)
        return cls(path, data)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2))

    # -- seen papers ---------------------------------------------------

    @property
    def seen_count(self) -> int:
        return len(self.data["seen"])

    def filter_unseen(self, papers: list[Paper]) -> list[Paper]:
        return [p for p in papers if p.arxiv_id not in self.data["seen"]]

    def record_run(
        self, run_date: date, scanned: list[Paper], included_ids: set[str]
    ) -> None:
        for paper in scanned:
            self.data["seen"][paper.arxiv_id] = {
                "date": run_date.isoformat(),
                "title": paper.title,
                "included": paper.arxiv_id in included_ids,
            }

    # -- feedback (phase 3) ---------------------------------------------

    def add_rating(self, arxiv_id: str, rating: str, note: str = "") -> None:
        title = self.data["seen"].get(arxiv_id, {}).get("title", "")
        self.data["ratings"].append(
            {
                "arxiv_id": arxiv_id,
                "rating": rating,
                "note": note,
                "title": title,
                "date": datetime.now(timezone.utc).isoformat(),
            }
        )

    def recent_feedback(self, n: int = 20) -> str:
        lines = []
        for r in self.data["ratings"][-n:]:
            label = r.get("rating", "").upper()
            title = r.get("title") or r.get("arxiv_id", "")
            note = f" — {r['note']}" if r.get("note") else ""
            lines.append(f"- [{label}] {title}{note}")
        return "\n".join(lines)
