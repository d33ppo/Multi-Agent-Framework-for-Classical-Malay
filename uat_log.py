"""
Task log for the unsupervised hands-on UAT (QATD amendment of 17 Dec 2026).

With nobody watching, each participant reports their own task results in the Google Form, and
the server keeps this log as the objective side: which participant code logged in, uploaded,
followed a run to its end, opened the page image, saved a review and downloaded the Word file,
and when. scripts/uat_log_report.py turns it into one row per participant.

On only when UAT_LOG=true. The participant code (P1, P2, ...) is typed on the login page and
kept in a cookie; nothing else about the person is stored (no name, no IP address, no device).
The log is one JSON object per line in <STORAGE_DIR>/uat_log/events.jsonl, append-only.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llm_text_runtime import env_flag

PARTICIPANT_COOKIE = "qalam_participant"
PARTICIPANT_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,12}$")
LOG_KEY = "uat_log/events.jsonl"
NO_CODE = "-"


def uat_log_enabled() -> bool:
    return env_flag("UAT_LOG")


def clean_participant(code: str | None) -> str | None:
    """The code in upper case, or None when it is empty. Raises ValueError when it is not a code."""
    code = (code or "").strip()
    if not code:
        return None
    if not PARTICIPANT_PATTERN.match(code):
        raise ValueError("A participant code has 1 to 12 letters, digits, '-' or '_' (for example P3).")
    return code.upper()


class UatLog:
    """Appends one line per event. Safe to call from several request threads."""

    def __init__(self, root: str | Path):
        self.path = Path(root) / LOG_KEY
        self._lock = threading.Lock()
        self._seen: set[tuple] = set()  # events recorded once only (a run followed to its end)

    def record(self, event: str, participant: str | None, once: bool = False, **fields: Any) -> None:
        if not uat_log_enabled():
            return
        if once:
            key = (event, participant, tuple(sorted(fields.items())))
            with self._lock:
                if key in self._seen:
                    return
                self._seen.add(key)
        line = {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "participant": participant or NO_CODE,
            "event": event,
            **fields,
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(line, ensure_ascii=False) + "\n")

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        events = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue  # a line cut by a crash is skipped, the rest still counts
        return events
