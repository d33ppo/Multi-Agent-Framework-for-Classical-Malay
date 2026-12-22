"""
Rehearse the UAT load: several simulated librarians upload the same article at once through the
real server (and the tunnel), and the time each one waits is measured. For the rehearsal of
21 to 23 Dec, and as performance evidence for the report (NFR03).

    python scripts/load_rehearsal.py --url https://<words>.trycloudflare.com --users 6 ^
        --file data\\uat\\1950_07_003.pdf --out data\\rehearsal\\load_6users.csv

Each simulated user logs in with ACCESS_PASSWORD (from .env, or asked for), uploads the file,
follows the run with the polling route like the page does, and records: when it was accepted,
its place in the queue, the queue wait and processing time from the server's own timestamps, the
total time the user waited, the final status and any error. --stagger spaces the uploads out
(seconds between users); 0 sends them all at the same moment, the worst case.

It sends the article through the full pipeline, so every user is one real run: OCR on the laptop
GPU and three OpenRouter calls (translation, summary, knowledge). Uploads go to the server's
STORAGE_DIR; use a rehearsal folder (data\\storage_rehearsal), not the UAT one.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests  # noqa: E402

from llm_text_runtime import env_value  # noqa: E402  (also loads .env)

FIELDS = ("user", "accepted", "http_status", "run_id", "queue_position", "queue_wait_s", "processing_s",
          "user_wait_s", "status", "error", "poll_calls", "poll_retries")
POLL_WAIT_SECONDS = 10
MAX_POLL_RETRIES = 18  # the page retries about 3 minutes
REQUEST_TIMEOUT_SECONDS = 60


def seconds_between(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    return round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(), 1)


def simulate_user(number: int, base: str, password: str, data: bytes, file_name: str,
                  start_at: float, results: list, session_factory=requests.Session) -> None:
    row = {field: None for field in FIELDS}
    row.update(user=number, poll_calls=0, poll_retries=0)
    results[number - 1] = row
    session = session_factory()
    try:
        if password:
            # A code is required while UAT_LOG=true; SIM1, SIM2, ... are never a participant's.
            login = session.post(f"{base}/api/login", json={"password": password, "participant": f"SIM{number}"},
                                 timeout=REQUEST_TIMEOUT_SECONDS)
            if login.status_code != 204:
                row.update(error=f"login {login.status_code}")
                return
        time.sleep(max(0.0, start_at - time.time()))
        started = time.time()
        upload = session.post(f"{base}/api/documents", files={"file": (file_name, data, "application/pdf")},
                              timeout=REQUEST_TIMEOUT_SECONDS)
        row.update(http_status=upload.status_code, accepted=datetime.now().isoformat(timespec="seconds"))
        if upload.status_code != 202:
            row.update(error=_detail(upload))
            return
        job = upload.json()
        row.update(run_id=job["run_id"], queue_position=(job.get("queue") or {}).get("position", 1))

        after, retries = 0, 0
        while True:
            try:
                poll = session.get(f"{base}/api/runs/{job['run_id']}/events/poll",
                                   params={"after": after, "wait": POLL_WAIT_SECONDS}, timeout=REQUEST_TIMEOUT_SECONDS)
                row["poll_calls"] += 1
                if poll.status_code >= 500:
                    raise requests.ConnectionError(f"HTTP {poll.status_code}")
                body = poll.json()
            except (requests.RequestException, ValueError):
                retries += 1
                row["poll_retries"] += 1
                if retries > MAX_POLL_RETRIES:
                    row.update(error="gave up following the run (connection)")
                    return
                time.sleep(min(10, 2 * retries))
                continue
            retries = 0
            after = body["next"]
            if body["finished"]:
                break
        row["user_wait_s"] = round(time.time() - started, 1)
        record = session.get(f"{base}/api/runs/{job['run_id']}", timeout=REQUEST_TIMEOUT_SECONDS).json()
        row.update(
            status=record.get("status"),
            error=record.get("error"),
            queue_wait_s=seconds_between(record.get("created_at"), record.get("started_at")),
            processing_s=seconds_between(record.get("started_at"), record.get("finished_at")),
        )
    except Exception as exc:  # noqa: BLE001 - one user's failure is a result, not a crash
        row.update(error=f"{type(exc).__name__}: {exc}")


def _detail(response) -> str:
    try:
        return str(response.json().get("detail"))[:200]
    except ValueError:
        return f"HTTP {response.status_code}"


def summary(rows: list[dict]) -> str:
    done = [row for row in rows if row["status"] in ("completed", "needs_review")]
    lines = [f"{len(rows)} users, {len(done)} runs finished (completed or needs_review), "
             f"{sum(row['status'] == 'failed' for row in rows)} failed, "
             f"{sum(row['http_status'] not in (None, 202) for row in rows)} uploads refused, "
             f"{sum(bool(row['error']) and row['status'] is None for row in rows)} other errors."]
    for field, label in (("processing_s", "Processing per run"), ("queue_wait_s", "Queue wait"),
                         ("user_wait_s", "Total wait per user")):
        values = [row[field] for row in done if row[field] is not None]
        if values:
            lines.append(f"{label}: mean {mean(values):.0f} s, min {min(values):.0f} s, max {max(values):.0f} s.")
    retries = sum(row["poll_retries"] or 0 for row in rows)
    lines.append(f"Connection retries while following: {retries}.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="server address, e.g. the trycloudflare.com address")
    parser.add_argument("--file", required=True, type=Path, help="the article to upload (PDF, PNG or JPEG)")
    parser.add_argument("--users", type=int, default=6)
    parser.add_argument("--stagger", type=float, default=0.0, help="seconds between one user's upload and the next")
    parser.add_argument("--out", type=Path, help="CSV file for one row per user")
    args = parser.parse_args(argv)

    password = env_value("ACCESS_PASSWORD") or getpass.getpass("Session password (empty if the gate is off): ")
    data = args.file.read_bytes()
    base = args.url.rstrip("/")
    results: list = [None] * args.users
    start_at = time.time() + 3  # every user logs in first, then the uploads start together
    threads = [
        threading.Thread(target=simulate_user, args=(n, base, password, data, args.file.name,
                                                       start_at + (n - 1) * args.stagger, results))
        for n in range(1, args.users + 1)
    ]
    print(f"{args.users} simulated users upload {args.file.name} to {base} "
          f"({'all at once' if not args.stagger else f'{args.stagger:g} s apart'}). This takes a while.")
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    for row in results:
        print(f"user {row['user']}: {row['status'] or 'no run'}, place {row['queue_position']}, "
              f"waited {row['user_wait_s']} s (queue {row['queue_wait_s']} s, processing {row['processing_s']} s)"
              + (f", error: {row['error']}" if row["error"] else ""))
    print(summary(results))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(results)
        print(f"Written to {args.out}")
    finished = sum(row["status"] in ("completed", "needs_review") for row in results)
    return 0 if finished == args.users else 1


if __name__ == "__main__":
    sys.exit(main())
