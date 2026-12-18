"""
Copy run records to the Supabase database (Postgres), as four tables:

    documents       one row per uploaded file
    pipeline_runs   one row per pipeline run of a document (status, error, outputs)
    stage_results   one row per stage of a run (status, duration, error, details)
    reviews         one row per librarian decision on a run

The tables are created by supabase/schema.sql (paste it into the Supabase SQL Editor once).

Two ways of using these tables:

- STORAGE_BACKEND=supabase (the deployed setting since 18 Dec 2026): Supabase is the only store.
  supabase_store.py writes the tables directly, with the full run record, and files go to a
  private Storage bucket. See that module.
- STORAGE_BACKEND=local (the default, used by the tests and the CLI): local storage is the main
  store and this module sends a copy of each run to Supabase in the background (SupabaseMirror):
  when the run is created, when it finishes, and when a librarian reviews it. A failed copy is
  logged and kept as the last error; it never fails or slows a run. The next copy of the same run
  sends its full state again (an upsert), so a run that missed one copy is complete after the next.

Every request has a connect and a read time limit and is retried on a timeout, a lost connection,
HTTP 429 or a 5xx answer (`send`), because one Supabase copy on 12 Dec 2026 hit a 10 s read timeout
and was not retried.

Turned on by SUPABASE_URL and SUPABASE_SECRET_KEY in .env (the secret key is used by the backend
only and never reaches the browser). Manuscript text (OCR text and the agents' outputs) is only
copied when ALLOW_EXTERNAL_MANUSCRIPT_API=true, the same switch that allows sending it to
OpenRouter; otherwise only statuses, timings and error messages are copied. Uploaded files and
page images are never copied.

The calls go to Supabase's REST API (PostgREST) with `requests`, already a dependency.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

import requests

from document_storage import StorageUnavailableError
from llm_text_runtime import env_flag, env_value, external_api_allowed

logger = logging.getLogger(__name__)

TABLES = ("documents", "pipeline_runs", "stage_results", "reviews")
# (connect, read) seconds. Reading allows for a slow upload of a 25 MB scan on a home connection.
REQUEST_TIMEOUT_SECONDS = (5, 30)
# Waits between the three attempts of one request.
RETRY_DELAYS_SECONDS = (1.0, 3.0)
RETRY_STATUSES = {408, 429, 500, 502, 503, 504}
MAX_ERROR_CHARS = 500
_sleep = time.sleep  # replaced in tests


class SupabaseError(StorageUnavailableError):
    """Supabase refused a request or could not be reached. Its message never contains the key."""


def send(session: Any, method: str, url: str, **kwargs: Any) -> tuple[Any, bool]:
    """
    One HTTP request to Supabase, tried up to three times on a timeout, a lost connection, HTTP 429
    or a 5xx answer. Returns the last response and whether an earlier attempt was lost (so a
    write-once upload that answers "already exists" after a retry is known to be our own).
    Raises SupabaseError when every attempt failed to connect or ended in a retryable status.
    """
    kwargs.setdefault("timeout", REQUEST_TIMEOUT_SECONDS)
    call = getattr(session, method.lower())
    retried = False
    for attempt in range(len(RETRY_DELAYS_SECONDS) + 1):
        last = attempt == len(RETRY_DELAYS_SECONDS)
        try:
            response = call(url, **kwargs)
        except (requests.ConnectionError, requests.Timeout) as exc:
            if last:
                raise SupabaseError(f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]) from exc
        except requests.RequestException as exc:  # e.g. a body that is not valid JSON: retrying cannot help
            raise SupabaseError(f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]) from exc
        else:
            if response.status_code not in RETRY_STATUSES:
                return response, retried
            if last:
                raise SupabaseError(f"HTTP {response.status_code} {response.text[:300]}")
        retried = True
        _sleep(RETRY_DELAYS_SECONDS[attempt])
    raise AssertionError("unreachable")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _uuid(hex_id: str) -> str:
    """Our ids are 32 hex characters; Postgres uuid columns accept them in the dashed form."""
    h = hex_id.replace("-", "")
    return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def _text(value: Any) -> str | None:
    if isinstance(value, dict):  # an upload run stores the whole romanisation result
        value = value.get("text")
    return None if value in (None, "") else str(value)


# ── Rows (pure functions, so they are easy to test) ─────────────────────


def document_row(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": _uuid(record["document_id"]),
        "file_name": record.get("file_name") or "",
        # Uploads say "jpg" (pdf_render.detect_file_type); the table's check allows pdf, png and jpeg.
        "file_type": {"jpg": "jpeg"}.get(record.get("file_type"), record.get("file_type")),
        "page_count": record.get("page_count"),
        "storage_key": f"documents/{record['document_id']}/original.{record.get('file_type')}",
        "created_at": record.get("created_at"),
    }


def run_row(record: dict[str, Any], *, include_text: bool) -> dict[str, Any]:
    outputs = record.get("outputs") or {}
    row = {
        "id": _uuid(record["run_id"]),
        "document_id": _uuid(record["document_id"]),
        "status": record.get("status"),
        "needs_human_review": bool(record.get("needs_human_review")),
        "incomplete_stages": list(record.get("incomplete_stages") or []),
        "error": record.get("error"),
        "model": record.get("model"),
        "mode": record.get("mode"),
        "ocr_provider": record.get("ocr_provider"),
        "ocr_mean_confidence": outputs.get("ocr_mean_confidence"),
        "output_checks": record.get("output_checks") or {},
        "provenance": record.get("provenance") or {},
        "created_at": record.get("created_at"),
        "started_at": record.get("started_at"),
        "finished_at": record.get("finished_at"),
        "ocr_text": None,
        "romanisation": None,
        "translation": None,
        "summary": None,
        "knowledge": None,
    }
    if include_text:
        knowledge = outputs.get("knowledge")
        row.update(
            ocr_text=_text(outputs.get("ocr_text")),
            romanisation=_text(outputs.get("romanisation")),
            translation=_text(outputs.get("translation")),
            summary=_text(outputs.get("summary")),
            knowledge=knowledge if isinstance(knowledge, dict) else None,
        )
    return row


STAGE_COLUMNS = {"status", "duration", "error", "attempts"}


def stage_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for order, (name, stage) in enumerate((record.get("stages") or {}).items(), start=1):
        details = {key: value for key, value in stage.items() if key not in STAGE_COLUMNS}
        rows.append({
            "run_id": _uuid(record["run_id"]),
            "stage": name,
            "stage_order": order,
            "status": stage.get("status"),
            "duration_seconds": stage.get("duration"),
            "error": stage.get("error") or stage.get("reason"),
            "attempts": stage.get("attempts"),
            "details": details,
        })
    return rows


def review_row(run_id: str, review: dict[str, Any], *, include_text: bool) -> dict[str, Any]:
    return {
        "run_id": _uuid(run_id),
        "review_number": review["number"],
        "decision": review["decision"],
        "reviewer": review["reviewer"],
        "note": review.get("note") or "",
        # Corrected text is manuscript text too, so it follows the same switch.
        "corrections": (review.get("corrections") or {}) if include_text else {},
        "corrected_outputs": sorted(review.get("corrections") or {}),
        "run_status_at_review": review.get("run_status_at_review"),
        "created_at": review.get("created_at"),
    }


# ── Client ──────────────────────────────────────────────────────────────


class SupabaseMirror:
    """Sends run records to Supabase in one background thread. Disabled when not configured."""

    def __init__(self, url: str | None = None, key: str | None = None, *, session: Any = None):
        self.url = (url if url is not None else env_value("SUPABASE_URL")).rstrip("/")
        self.key = key if key is not None else env_value("SUPABASE_SECRET_KEY")
        self.enabled = bool(self.url and self.key) and not env_flag("SUPABASE_DISABLED")
        self._session = session or requests.Session()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="supabase-sync") if self.enabled else None
        self._lock = threading.Lock()
        self.last_success: str | None = None
        self.last_error: str | None = None
        self.last_error_at: str | None = None

    # Status for /api/health and the technical view. Never contains the key.
    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": "supabase" if self.enabled else "local_only",
                "enabled": self.enabled,
                "copies_manuscript_text": self.enabled and external_api_allowed(),
                "last_success": self.last_success,
                "last_error": self.last_error,
                "last_error_at": self.last_error_at,
            }

    def _headers(self) -> dict[str, str]:
        headers = {
            "apikey": self.key,
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates,return=minimal",
        }
        if self.key.startswith("eyJ"):  # a legacy service_role JWT also needs the Authorization header
            headers["Authorization"] = f"Bearer {self.key}"
        return headers

    def _upsert(self, table: str, rows: list[dict[str, Any]], conflict: str) -> None:
        if not rows:
            return
        response, _ = send(
            self._session, "POST", f"{self.url}/rest/v1/{table}",
            params={"on_conflict": conflict}, json=rows, headers=self._headers(),
        )
        if response.status_code >= 300:
            raise SupabaseError(f"{table}: HTTP {response.status_code} {response.text[:300]}")

    def push_run(self, record: dict[str, Any], *, extra_run_fields: dict[str, Any] | None = None,
                 include_text: bool | None = None) -> None:
        """
        Upsert the document, the run and its stages and reviews. Runs in the caller's thread.
        `extra_run_fields` adds columns to the run row (the full record when Supabase is the store).
        """
        include_text = external_api_allowed() if include_text is None else include_text
        self._upsert("documents", [document_row(record)], "id")
        self._upsert("pipeline_runs", [{**run_row(record, include_text=include_text), **(extra_run_fields or {})}], "id")
        self._upsert("stage_results", stage_rows(record), "run_id,stage")
        reviews = [review_row(record["run_id"], review, include_text=include_text) for review in record.get("reviews") or []]
        self._upsert("reviews", reviews, "run_id,review_number")

    def _push_and_record(self, record: dict[str, Any]) -> None:
        try:
            self.push_run(record)
        except Exception as exc:  # noqa: BLE001 - a copy must never break the app
            message = f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]
            logger.warning("Supabase copy of run %s failed: %s", record.get("run_id"), message)
            with self._lock:
                self.last_error, self.last_error_at = message, _now()
        else:
            with self._lock:
                self.last_success = _now()

    def submit(self, record: dict[str, Any]) -> Future | None:
        """Queue a copy of this run record. Returns at once; None when Supabase is not configured."""
        if not self.enabled:
            return None
        return self._pool.submit(self._push_and_record, record)

    def check(self) -> dict[str, Any]:
        """Read one row from each table, to prove the URL, key and tables are right. For the CLI."""
        if not self.enabled:
            raise SupabaseError("SUPABASE_URL and SUPABASE_SECRET_KEY are not both set in .env.")
        counts = {}
        for table in TABLES:
            response, _ = send(
                self._session, "GET", f"{self.url}/rest/v1/{table}",
                params={"select": "*", "limit": "1"}, headers={**self._headers(), "Prefer": "count=exact"},
            )
            if response.status_code >= 300:
                raise SupabaseError(f"{table}: HTTP {response.status_code} {response.text[:300]}")
            total = response.headers.get("content-range", "*/?").rsplit("/", 1)[-1]
            counts[table] = int(total) if total.isdigit() else total
        return counts

    def shutdown(self) -> None:
        if self._pool:
            self._pool.shutdown(wait=True)


class DisabledMirror(SupabaseMirror):
    """A mirror that never sends anything, for tests and for code that runs without .env."""

    def __init__(self):
        super().__init__(url="", key="")
