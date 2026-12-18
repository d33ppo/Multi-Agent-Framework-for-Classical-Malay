"""
Supabase as the only store (STORAGE_BACKEND=supabase).

Two parts, both reached over HTTPS with the secret key, which only the backend holds:

    SupabaseStorage   files in one private Storage bucket: the uploaded original, the JPEG copy of
                      each page shown on screen, the OCR output of each page and each review, all
                      write-once under the same keys as the local folder (documents/..., runs/...)
    SupabaseRunStore  the run record in the database: one pipeline_runs row per run holds the whole
                      record and its progress events (columns `record` and `events`), next to the
                      columns the history list and the report read, plus documents, stage_results
                      and reviews rows (supabase/schema.sql)

Why the run record is a database row and not a file in the bucket: it changes after every stage,
and the Storage CDN can serve the old copy of a replaced file for a while. A row is read back as
written. Bucket files are never replaced, so their copies are never stale.

The OCR models still need the page images on the machine that runs them: each run renders its
pages into a temporary folder that is deleted when the run ends (job_runner). Nothing else is kept
on that machine except the UAT task log, which is a server log, not system data.

This sends the scans and the manuscript text to Supabase. Setting STORAGE_BACKEND=supabase is the
explicit configuration CLAUDE.md asks for; the bucket is private and Row Level Security blocks the
public key (supabase/schema.sql).

Failures: every request has a time limit and three attempts (supabase_sync.send). An upload or a
read that still fails raises SupabaseError, which the API turns into HTTP 503 with a Malay message.
A progress save during a run is sent by a background thread, so the
run never waits for the network, and it is not allowed to stop the run: a failure is logged and the
next save sends the full state again. A final save that fails is retried in the background every 30 seconds until
it lands, and the run stays readable from memory meanwhile.
"""

from __future__ import annotations

import logging
import mimetypes
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import quote

import requests

from document_storage import StorageUnavailableError
from llm_text_runtime import env_value
from supabase_sync import (
    MAX_ERROR_CHARS,
    SupabaseError,
    SupabaseMirror,
    _now,
    _uuid,
    run_row,
    send,
)

logger = logging.getLogger(__name__)

DEFAULT_BUCKET = "qalam"
RETRY_LATER_SECONDS = 30
UNFINISHED_STATUSES = ("pending", "running")
CONTENT_TYPES = {".json": "application/json", ".txt": "text/plain; charset=utf-8", ".jpg": "image/jpeg"}


def bucket_name() -> str:
    return env_value("SUPABASE_BUCKET", DEFAULT_BUCKET)


def _hex(uuid_text: str) -> str:
    return uuid_text.replace("-", "")


def _check_key(key: str) -> str:
    parts = key.split("/")
    if not key or key.startswith("/") or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Storage key is not a plain relative path: {key!r}")
    return key


def _is_duplicate(response: Any) -> bool:
    """Storage answers an upload to an existing key with 409, or 400 carrying statusCode 409."""
    if response.status_code == 409:
        return True
    text = (response.text or "")[:500]
    return response.status_code == 400 and ('"409"' in text or "Duplicate" in text or "already exists" in text)


def _is_missing(response: Any) -> bool:
    if response.status_code == 404:
        return True
    text = (response.text or "")[:500]
    return response.status_code == 400 and ('"404"' in text or "not_found" in text or "not found" in text.lower())


class SupabaseStorage:
    """The Storage interface (document_storage.Storage) on one private Supabase Storage bucket."""

    def __init__(self, client: SupabaseMirror, bucket: str | None = None):
        if not client.enabled:
            raise ValueError("STORAGE_BACKEND=supabase needs SUPABASE_URL and SUPABASE_SECRET_KEY in .env.")
        self.client = client
        self.bucket = bucket or bucket_name()

    def _object_url(self, key: str, *, authenticated: bool = False) -> str:
        kind = "object/authenticated" if authenticated else "object"
        return f"{self.client.url}/storage/v1/{kind}/{quote(self.bucket)}/{quote(_check_key(key))}"

    def _headers(self) -> dict[str, str]:
        headers = self.client._headers()
        headers.pop("Prefer", None)
        headers.pop("Content-Type", None)
        return headers

    def save(self, key: str, data: bytes, *, overwrite: bool = False) -> None:
        suffix = "." + key.rsplit(".", 1)[-1].lower() if "." in key else ""
        content_type = CONTENT_TYPES.get(suffix) or mimetypes.guess_type(key)[0] or "application/octet-stream"
        response, retried = send(
            self.client._session, "POST", self._object_url(key), data=data,
            headers={**self._headers(), "Content-Type": content_type, "x-upsert": "true" if overwrite else "false"},
        )
        if response.status_code < 300:
            return
        if _is_duplicate(response):
            if retried:  # our own earlier attempt landed but its answer was lost
                return
            raise FileExistsError(f"Storage key already exists and is write-once: {key}")
        raise SupabaseError(f"Storage upload of {key}: HTTP {response.status_code} {response.text[:300]}")

    def load(self, key: str) -> bytes:
        response, _ = send(self.client._session, "GET", self._object_url(key, authenticated=True),
                           headers=self._headers())
        if response.status_code < 300:
            return response.content
        if _is_missing(response):
            raise FileNotFoundError(key)
        raise SupabaseError(f"Storage download of {key}: HTTP {response.status_code} {response.text[:300]}")

    def exists(self, key: str) -> bool:
        response, _ = send(self.client._session, "HEAD", self._object_url(key, authenticated=True),
                           headers=self._headers())
        if response.status_code < 300:
            return True
        if response.status_code in (400, 404):  # a HEAD answer has no body to tell the two apart
            return False
        raise SupabaseError(f"Storage check of {key}: HTTP {response.status_code}")

    def list(self, prefix: str) -> list[str]:
        """Keys of the stored files under a folder prefix such as "runs/", sorted. For scripts only."""
        keys: list[str] = []
        folders = [prefix.strip("/")]
        while folders:
            folder = folders.pop()
            offset = 0
            while True:
                response, _ = send(
                    self.client._session, "POST", f"{self.client.url}/storage/v1/object/list/{quote(self.bucket)}",
                    json={"prefix": folder, "limit": 1000, "offset": offset, "sortBy": {"column": "name", "order": "asc"}},
                    headers={**self._headers(), "Content-Type": "application/json"},
                )
                if response.status_code >= 300:
                    raise SupabaseError(f"Storage list of {folder}: HTTP {response.status_code} {response.text[:300]}")
                entries = response.json()
                for entry in entries:
                    path = f"{folder}/{entry['name']}" if folder else entry["name"]
                    (keys if entry.get("id") else folders).append(path)
                if len(entries) < 1000:
                    break
                offset += 1000
        return sorted(keys)

    def probe(self) -> None:
        """Upload, read back and delete one tiny file, to prove the key can use the bucket. For the setup checks."""
        key = f"healthcheck/{uuid.uuid4().hex}.txt"
        self.save(key, b"ok")
        if self.load(key) != b"ok":
            raise SupabaseError("The test file read back from the bucket differs from what was written.")
        response, _ = send(self.client._session, "DELETE", self._object_url(key), headers=self._headers())
        if response.status_code >= 300:
            raise SupabaseError(f"Storage delete of {key}: HTTP {response.status_code} {response.text[:300]}")

    def check(self) -> dict[str, Any]:
        """Prove the bucket exists and is private. For preflight and supabase_check."""
        response, _ = send(self.client._session, "GET", f"{self.client.url}/storage/v1/bucket/{quote(self.bucket)}",
                           headers=self._headers())
        if response.status_code >= 300:
            raise SupabaseError(
                f"Bucket '{self.bucket}' not found (HTTP {response.status_code}). Run supabase/schema.sql again."
            )
        info = response.json()
        return {"bucket": self.bucket, "public": bool(info.get("public"))}


class SupabaseRunStore:
    """Run records in the Supabase tables. Same methods as job_runner.LocalRunStore."""

    name = "supabase"

    def __init__(self, client: SupabaseMirror, storage: SupabaseStorage | None = None):
        if not client.enabled:
            raise ValueError("STORAGE_BACKEND=supabase needs SUPABASE_URL and SUPABASE_SECRET_KEY in .env.")
        self.client = client
        self.storage = storage
        # One write at a time, with the state read inside the lock, so an older state of a run can
        # never land after a newer one.
        self._send_lock = threading.Lock()
        self._lock = threading.Lock()
        self._unsaved: dict[str, Any] = {}  # run_id -> Run whose final save has not landed yet
        # Progress saves go through one background thread. A run with a save already waiting is not
        # queued again: that save reads the run's state when it is sent, so it carries the newest.
        self._saver = ThreadPoolExecutor(max_workers=1, thread_name_prefix="supabase-save")
        self._waiting_saves: set[str] = set()
        self._timer: threading.Timer | None = None
        self.last_success: str | None = None
        self.last_error: str | None = None
        self.last_error_at: str | None = None

    # ── Writing ──────────────────────────────────────────────────

    def _note(self, error: Exception | None) -> None:
        with self._lock:
            if error is None:
                self.last_success = _now()
            else:
                self.last_error, self.last_error_at = f"{type(error).__name__}: {error}"[:MAX_ERROR_CHARS], _now()

    def _push(self, run: Any, *, full: bool) -> None:
        with self._send_lock:
            record, events = run.state()
            fields = {"record": record, "events": events}
            if full:
                self.client.push_run(record, extra_run_fields=fields, include_text=True)
            else:
                self.client._upsert("pipeline_runs", [{**run_row(record, include_text=True), **fields}], "id")

    def create(self, run: Any) -> None:
        """The first save of a new run (document row first). Raises when Supabase cannot be reached."""
        try:
            self._push(run, full=True)
        except StorageUnavailableError as exc:
            self._note(exc)
            raise
        self._note(None)

    def save(self, run: Any) -> bool:
        """A progress save during the run, sent in the background. Returns at once."""
        with self._lock:
            if run.run_id in self._waiting_saves:
                return True
            self._waiting_saves.add(run.run_id)
        try:
            self._saver.submit(self._send_progress, run)
        except RuntimeError:  # shutting down: send it now instead
            self._send_progress(run)
        return True

    def _send_progress(self, run: Any) -> None:
        """A failure is logged, never raised: the next save sends everything."""
        with self._lock:
            self._waiting_saves.discard(run.run_id)
        try:
            self._push(run, full=False)
        except StorageUnavailableError as exc:
            logger.warning("Supabase progress save of run %s failed: %s", run.run_id, exc)
            self._note(exc)
        except Exception:  # noqa: BLE001 - a background save must never kill its thread
            logger.exception("Supabase progress save of run %s failed", run.run_id)
        else:
            self._note(None)

    def publish(self, run: Any) -> bool:
        """
        Save the run with its stages and reviews (after it finishes, is reviewed or is recovered).
        A failure is retried in the background until it lands; meanwhile the run is read from memory.
        """
        try:
            self._push(run, full=True)
        except StorageUnavailableError as exc:
            logger.warning("Supabase save of run %s failed, retrying in %s s: %s", run.run_id, RETRY_LATER_SECONDS, exc)
            self._note(exc)
            with self._lock:
                self._unsaved[run.run_id] = run
                if self._timer is None:
                    self._timer = threading.Timer(RETRY_LATER_SECONDS, self._retry_unsaved)
                    self._timer.daemon = True
                    self._timer.start()
            return False
        self._note(None)
        with self._lock:
            self._unsaved.pop(run.run_id, None)
        return True

    def _retry_unsaved(self) -> None:
        with self._lock:
            runs, self._timer = list(self._unsaved.values()), None
        for run in runs:
            self.publish(run)

    def wait_for_saves(self) -> None:
        """Wait until the progress saves queued so far have been sent (tests and shutdown)."""
        self._saver.submit(lambda: None).result()

    def flush(self) -> None:
        """Send the waiting progress saves, then try once more every run whose final save failed (at shutdown)."""
        self._saver.shutdown(wait=True)
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            runs = list(self._unsaved.values())
            self._unsaved.clear()
        for run in runs:
            try:
                self._push(run, full=True)
            except StorageUnavailableError as exc:
                logger.error("Run %s could not be saved to Supabase before shutdown: %s", run.run_id, exc)

    # ── Reading ──────────────────────────────────────────────────

    def _get(self, table: str, params: dict[str, str]) -> list[dict[str, Any]]:
        response, _ = send(self.client._session, "GET", f"{self.client.url}/rest/v1/{table}",
                           params=params, headers=self.client._headers())
        if response.status_code >= 300:
            raise SupabaseError(f"{table}: HTTP {response.status_code} {response.text[:300]}")
        return response.json()

    def load(self, run_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
        rows = self._get("pipeline_runs", {"select": "record,events", "id": f"eq.{_uuid(run_id)}"})
        if not rows or not rows[0].get("record"):
            return None  # unknown, or a row copied by the old mirror without its record
        return rows[0]["record"], rows[0].get("events") or []

    def recent(self, limit: int) -> list[dict[str, Any]]:
        """History list rows, newest first, from the table columns (no manuscript text is read)."""
        rows = self._get("pipeline_runs", {
            "select": "id,status,created_at,finished_at,documents(file_name,page_count),"
                      "reviews(review_number,decision,reviewer,created_at)",
            "record": "not.is.null",
            "order": "created_at.desc",
            "limit": str(limit),
        })
        summaries = []
        for row in rows:
            document = row.get("documents") or {}
            reviews = sorted(row.get("reviews") or [], key=lambda review: review.get("review_number") or 0)
            latest = reviews[-1] if reviews else None
            summaries.append({
                "run_id": _hex(row["id"]),
                "file_name": document.get("file_name") or "",
                "page_count": document.get("page_count"),
                "status": row.get("status"),
                "created_at": row.get("created_at"),
                "finished_at": row.get("finished_at"),
                "review": {key: latest[key] for key in ("decision", "reviewer", "created_at")} if latest else None,
            })
        return summaries

    def unfinished_ids(self) -> list[str]:
        rows = self._get("pipeline_runs", {"select": "id", "status": f"in.({','.join(UNFINISHED_STATUSES)})",
                                           "record": "not.is.null"})
        return [_hex(row["id"]) for row in rows]

    def reviews_by_run(self) -> dict[str, list[dict[str, Any]]]:
        """Every run's reviews as kept in its record, for scripts/uat_log_report.py."""
        rows = self._get("pipeline_runs", {"select": "id,reviews:record->reviews", "record": "not.is.null"})
        return {_hex(row["id"]): row.get("reviews") or [] for row in rows}

    # ── Status ───────────────────────────────────────────────────

    def status(self) -> dict[str, Any]:
        """For /api/health and the technical view. Never contains the key."""
        with self._lock:
            return {
                "backend": "supabase",
                "role": "main store",
                "enabled": True,
                "bucket": self.storage.bucket if self.storage else bucket_name(),
                "copies_manuscript_text": True,
                "unsaved_runs": len(self._unsaved),
                "last_success": self.last_success,
                "last_error": self.last_error,
                "last_error_at": self.last_error_at,
            }

    def check(self, *, probe: bool = True) -> dict[str, Any]:
        """
        Prove the tables (with the record and events columns) and the bucket are there, and (probe)
        that a file can be written, read and deleted in the bucket.
        """
        counts = self.client.check()
        try:
            self._get("pipeline_runs", {"select": "id,record,events", "limit": "1"})
        except SupabaseError as exc:
            raise SupabaseError(
                "pipeline_runs has no record/events columns yet. Run supabase/schema.sql again. " + str(exc)
            ) from exc
        bucket = self.storage.check() if self.storage else None
        if self.storage and probe:
            self.storage.probe()
        return {"rows": counts, "bucket": bucket}


def build_supabase_store(session: Any = None) -> tuple[SupabaseStorage, SupabaseRunStore]:
    """The bucket storage and the run store, sharing one client. Raises ValueError when not configured."""
    client = SupabaseMirror(session=session or requests.Session())
    if not client.enabled:
        raise ValueError("STORAGE_BACKEND=supabase needs SUPABASE_URL and SUPABASE_SECRET_KEY in .env.")
    # Only the client's connection is used; it never starts the background copy thread's work.
    storage = SupabaseStorage(client)
    return storage, SupabaseRunStore(client, storage)
