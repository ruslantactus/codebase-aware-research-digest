"""Seen-paper memory and feedback ratings (build phases 3-4)."""
from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Union

from .arxiv_client import strip_version
from .models import Paper

log = logging.getLogger(__name__)

MEMORY_FILENAME = "memory.json"


class Memory:
    def __init__(self, path: Path, data: dict):
        self.path = path
        self.data = data
        self.data.setdefault("seen", {})
        self.data.setdefault("ratings", [])
        # Ratings present at load time — used by save() to merge only the
        # ratings *this* process appended on top of whatever is on disk.
        self._loaded_ratings_count = len(self.data["ratings"])
        # Papers whose ratings this process deleted; save() filters them out
        # of the on-disk list too, or the merge would resurrect them.
        self._removed_ids: set[str] = set()

    # -- persistence ---------------------------------------------------

    @staticmethod
    def _read_file(path: Path) -> dict:
        """Read memory.json, tolerating a missing, corrupt, or non-dict file."""
        if not path.exists():
            return {}
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            log.warning("Ignoring corrupt memory file %s: %s", path, exc)
            return {}
        if not isinstance(parsed, dict):
            log.warning(
                "Ignoring non-dict memory file %s (got %s)",
                path, type(parsed).__name__,
            )
            return {}
        return parsed

    @classmethod
    def load(cls, state_dir: Union[str, Path]) -> "Memory":
        path = Path(state_dir) / MEMORY_FILENAME
        return cls(path, cls._read_file(path))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Merge-on-save: re-read the current file so a concurrent writer
        # (e.g. a `rate` while a `run` is in flight) isn't silently lost.
        # A small race remains — two processes that both re-read before
        # either replaces the file can still drop one side's update — but
        # the window shrinks from the whole process lifetime to the few
        # milliseconds between the re-read and the os.replace below.
        disk = self._read_file(self.path)
        disk_seen = disk.get("seen")
        if not isinstance(disk_seen, dict):
            disk_seen = {}
        disk_ratings = disk.get("ratings")
        if not isinstance(disk_ratings, list):
            disk_ratings = []
        if self._removed_ids:
            disk_ratings = [
                r for r in disk_ratings
                if strip_version(str(r.get("arxiv_id", ""))) not in self._removed_ids
            ]
        merged = dict(self.data)
        merged["seen"] = {**disk_seen, **self.data["seen"]}
        merged["ratings"] = disk_ratings + self.data["ratings"][self._loaded_ratings_count:]
        self.data = merged
        self._loaded_ratings_count = len(merged["ratings"])
        # Atomic write: temp file in the same directory, then os.replace(),
        # so an interrupt can never leave a truncated memory.json behind.
        fd, tmp_path = tempfile.mkstemp(
            dir=self.path.parent, prefix=self.path.name + ".", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(merged, indent=2))
            os.replace(tmp_path, self.path)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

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
        arxiv_id = strip_version(arxiv_id)  # '2507.00001v2' -> '2507.00001'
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

    def remove_ratings(self, arxiv_id: str) -> int:
        """Delete every rating for a paper (the UI's undo). Returns the count
        removed. The prefix/suffix bookkeeping keeps save()'s merge exact:
        items loaded from disk stay 'disk-owned', later additions stay ours."""
        arxiv_id = strip_version(arxiv_id)

        def keeps(r: dict) -> bool:
            return strip_version(str(r.get("arxiv_id", ""))) != arxiv_id

        prefix = [r for r in self.data["ratings"][: self._loaded_ratings_count] if keeps(r)]
        suffix = [r for r in self.data["ratings"][self._loaded_ratings_count :] if keeps(r)]
        removed = len(self.data["ratings"]) - len(prefix) - len(suffix)
        if removed:
            self.data["ratings"] = prefix + suffix
            self._loaded_ratings_count = len(prefix)
            self._removed_ids.add(arxiv_id)
        return removed

    def recent_feedback(self, n: int = 20) -> str:
        lines = []
        for r in self.data["ratings"][-n:]:
            label = r.get("rating", "").upper()
            title = r.get("title") or r.get("arxiv_id", "")
            note = f" — {r['note']}" if r.get("note") else ""
            lines.append(f"- [{label}] {title}{note}")
        return "\n".join(lines)

    def adopted_papers(self) -> list[str]:
        """Papers whose LATEST rating is 'adopted' — durable state, never
        windowed like recent_feedback, but revisitable: ratings are folded in
        chronological order keeping one verdict per paper, so re-rating an
        adopted paper 'adopted' with a new note updates its line (no
        duplicates), and a later 'up'/'down' rating retracts the adoption."""
        latest: dict[str, dict] = {}
        for r in self.data["ratings"]:
            latest[strip_version(str(r.get("arxiv_id", "")))] = r
        lines = []
        for r in latest.values():
            if r.get("rating") != "adopted":
                continue
            title = r.get("title") or r.get("arxiv_id", "")
            note = f" — {r['note']}" if r.get("note") else ""
            lines.append(f"- {title} ({r.get('arxiv_id', '')}){note}")
        return lines
