"""
Turn the UAT task log into one row per participant: the server-side evidence for the hands-on
UAT tasks (QATD amendment of 17 Dec 2026), to set beside each participant's Google Form answers.

    python scripts/uat_log_report.py                           # STORAGE_DIR from .env or the terminal
    python scripts/uat_log_report.py --storage data\\storage_uat_handson --out data\\uat_evidence.csv

Evidence per task (UAT-02 and UAT-03 are reading tasks: their evidence is the Form answer, checked
against the run by the researcher):

    UAT-01  uploaded a document and the page received the end of that run (run_end_seen)
    UAT-04  opened a page image of a run (page_image)
    UAT-05  saved a review under their own code (review record with reviewer = code)
    UAT-06  downloaded the Word file after their review (export docx with that review number)

`errors_seen` counts the errors on the participant's device (client_error: a message the page
showed, or a script error), to check against a Form answer that says something failed.

Minutes are counted from the participant's first login. A participant without a code is "-".
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from document_storage import LocalStorage  # noqa: E402
from uat_log import UatLog  # noqa: E402

FIELDS = ("participant", "first_login", "uat01_upload_and_end", "uat01_status", "uat04_page_image",
          "uat05_review", "uat05_decision", "uat06_word_after_review", "minutes_to_end", "minutes_to_review",
          "minutes_to_word", "runs_uploaded", "errors_seen", "events")


def _minutes(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    return round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 60, 1)


def evidence(events: list[dict], run_reviews: dict[str, list[dict]]) -> list[dict]:
    """One row per participant code, from the log events and the saved reviews of each run."""
    by_code = defaultdict(list)
    for event in sorted(events, key=lambda e: e.get("time", "")):
        by_code[event.get("participant", "-")].append(event)

    rows = []
    for code, items in sorted(by_code.items()):
        first_login = next((e["time"] for e in items if e["event"] == "login"), None)
        uploads = {e["run_id"] for e in items if e["event"] == "upload"}
        ends = [e for e in items if e["event"] == "run_end_seen" and e.get("run_id") in uploads]
        own_reviews = [
            (run_id, review) for run_id, reviews in run_reviews.items() for review in reviews
            if review.get("reviewer", "").strip().upper() == code
        ]
        logged_reviews = [e for e in items if e["event"] == "review"]
        reviewed = {(e["run_id"], e.get("number")) for e in logged_reviews}
        words = [
            e for e in items
            if e["event"] == "export" and e.get("format") == "docx" and (e["run_id"], e.get("review_number")) in reviewed
        ]
        review_time = logged_reviews[0]["time"] if logged_reviews else None
        rows.append({
            "participant": code,
            "first_login": first_login,
            "uat01_upload_and_end": "yes" if ends else "no",
            "uat01_status": ends[0].get("status") if ends else None,
            "uat04_page_image": "yes" if any(e["event"] == "page_image" for e in items) else "no",
            "uat05_review": "yes" if own_reviews and logged_reviews else "no",
            "uat05_decision": logged_reviews[0].get("decision") if logged_reviews else None,
            "uat06_word_after_review": "yes" if words else "no",
            "minutes_to_end": _minutes(first_login, ends[0]["time"] if ends else None),
            "minutes_to_review": _minutes(first_login, review_time),
            "minutes_to_word": _minutes(first_login, words[0]["time"] if words else None),
            "runs_uploaded": len(uploads),
            "errors_seen": sum(1 for e in items if e["event"] == "client_error"),
            "events": len(items),
        })
    return rows


def saved_reviews(storage: LocalStorage) -> dict[str, list[dict]]:
    """Every run's reviews: from Supabase when it is the store (STORAGE_BACKEND=supabase), else from the folder."""
    from document_storage import storage_backend

    if storage_backend() == "supabase":
        from supabase_store import build_supabase_store

        return build_supabase_store()[1].reviews_by_run()
    from job_runner import LocalRunStore

    return LocalRunStore(storage).reviews_by_run()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--storage", help="the session's STORAGE_DIR (default: from .env)")
    parser.add_argument("--out", type=Path, help="CSV file for the rows")
    args = parser.parse_args(argv)

    storage = LocalStorage(args.storage)
    events = UatLog(storage.root).read()
    if not events:
        print(f"No UAT log in {storage.root}. Was UAT_LOG=true when the server ran?")
        return 1
    rows = evidence(events, saved_reviews(storage))
    for row in rows:
        print(f"{row['participant']}: UAT-01 {row['uat01_upload_and_end']} ({row['uat01_status']}), "
              f"UAT-04 {row['uat04_page_image']}, UAT-05 {row['uat05_review']} ({row['uat05_decision']}), "
              f"UAT-06 {row['uat06_word_after_review']}; minutes to end {row['minutes_to_end']}, "
              f"to review {row['minutes_to_review']}, to Word {row['minutes_to_word']}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
