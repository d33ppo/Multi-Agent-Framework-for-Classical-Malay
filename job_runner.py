"""
Background job runner for uploaded documents.

One upload is one article. A run takes it through these stages:
  render -> ocr -> romanisation -> agreement_gate -> translation -> summary + knowledge
Render and OCR are handled here. The agent stages reuse
pipeline_runner.iter_agent_pipeline, so the stage order and event shapes are
the same as for the text endpoint. Every stage goes through the Runtime Fault
Handler and its status is recorded on the run.

Runs execute on a small thread pool inside the API process. There is no
external queue. Each run keeps its progress events so a client can replay and
follow them, and the run record is saved after every stage.

Where things are kept: files (the upload, the page copies shown on screen, the
OCR output, reviews) go to a Storage (document_storage), and the run record goes
to a run store: LocalRunStore below (run.json files, with an optional Supabase
copy) or supabase_store.SupabaseRunStore (the pipeline_runs table) when
STORAGE_BACKEND=supabase. The page images that OCR reads are rendered into a
temporary folder for the length of the run and deleted afterwards.
"""

from __future__ import annotations

import copy
import json
import logging
import re
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from document_storage import Storage, StorageUnavailableError
from fault_handler import run_stage
from input_check import check_jawi_text, check_scan_quality, dictionary_coverage, skip_error
from llm_text_runtime import LLMTextRuntime, _get_int_env
from ocr_providers import OCRProvider, PageImage, safe_document_name
from pdf_render import iter_page_pngs, page_preview_jpeg, render_dpi, scan_resolution
from pipeline_runner import iter_agent_pipeline, plan_agents
from supabase_sync import DisabledMirror, SupabaseMirror

logger = logging.getLogger(__name__)

STAGES = ("render", "ocr", "romanisation", "agreement_gate", "translation", "summary", "knowledge")
AGENT_LABELS = {
    "romanisation": "Romanisation Agent",
    "translation": "Translation Agent",
    "summary": "Summary Agent",
    "knowledge": "Knowledge Extraction",
}
TERMINAL_STATUSES = {"completed", "needs_review", "failed"}
GATE_STAGE_STATUS = {"passed": "completed", "flagged": "flagged", "skipped": "skipped"}
DEFAULT_JOB_WORKERS = 1
MAX_RUNS_IN_MEMORY = 50
RUN_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
REVIEW_DECISIONS = ("approved", "corrected", "rejected")
CORRECTABLE_OUTPUTS = ("romanisation", "translation", "summary")


class RunNotFinishedError(Exception):
    """A review or export was asked for while the run is still pending or running."""


class QueueFullError(Exception):
    """An upload arrived while MAX_QUEUED_RUNS runs were already waiting or running."""

    def __init__(self, waiting: int):
        super().__init__(f"The system is busy: {waiting} documents are waiting. Try again in a few minutes.")
        self.waiting = waiting


def job_workers() -> int:
    return _get_int_env("JOB_WORKERS") or DEFAULT_JOB_WORKERS


# Runs waiting or running at once. One run takes 2 to 3 minutes on the laptop GPU and runs go one at
# a time, so the 10th person would wait about half an hour: refusing with a clear message is kinder.
DEFAULT_MAX_QUEUED_RUNS = 10


def max_queued_runs() -> int:
    return _get_int_env("MAX_QUEUED_RUNS") or DEFAULT_MAX_QUEUED_RUNS


# Used for the wait estimate until this process has finished a run of its own. Measured on the
# laptop GPU for the one-page UAT article (about 2 to 3 minutes); RUN_SECONDS_ESTIMATE overrides it.
DEFAULT_RUN_SECONDS_ESTIMATE = 150
RECENT_DURATIONS_KEPT = 10


def run_seconds_estimate() -> int:
    return _get_int_env("RUN_SECONDS_ESTIMATE") or DEFAULT_RUN_SECONDS_ESTIMATE

RESTART_ERROR = "The server restarted before this run finished."


# OCR of one page (YOLO + TrOCR on every line) can take minutes on a CPU-only laptop, longer than
# the fault handler's default stage limit, so a page gets its own limit (OCR_PAGE_TIMEOUT_SECONDS).
DEFAULT_OCR_PAGE_TIMEOUT_SECONDS = 600


def ocr_page_timeout() -> int:
    return _get_int_env("OCR_PAGE_TIMEOUT_SECONDS") or DEFAULT_OCR_PAGE_TIMEOUT_SECONDS


def document_key(document_id: str, file_type: str) -> str:
    return f"documents/{document_id}/original.{file_type}"


def page_image_key(document_id: str, page_number: int) -> str:
    """
    Where runs before 18 Dec 2026 stored the PNG of one rendered page. New runs no longer keep it:
    the PNG is rendered again from the original when asked for (the page route), the same way.
    """
    return f"documents/{document_id}/pages/page_{page_number:04d}.png"


def page_preview_key(document_id: str, page_number: int) -> str:
    """The smaller JPEG copy of a page shown on screen (pdf_render.page_preview_jpeg), saved at render time."""
    return f"documents/{document_id}/preview/page_{page_number:04d}.jpg"


def run_key(run_id: str) -> str:
    return f"runs/{run_id}/run.json"


def review_key(run_id: str, number: int) -> str:
    return f"runs/{run_id}/reviews/review_{number:04d}.json"


def run_summary(record: dict[str, Any]) -> dict[str, Any]:
    """The few fields the history list shows for one run."""
    reviews = record.get("reviews") or []
    latest = reviews[-1] if reviews else None
    return {
        "run_id": record["run_id"],
        "file_name": record.get("file_name") or "",
        "page_count": record.get("page_count"),
        "status": record.get("status"),
        "created_at": record.get("created_at"),
        "finished_at": record.get("finished_at"),
        "review": {key: latest[key] for key in ("decision", "reviewer", "created_at")} if latest else None,
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


class Run:
    """State of one run. Request threads may read it while the job thread updates it."""

    def __init__(self, record: dict[str, Any], events: list[dict[str, Any]] | None = None):
        self._changed = threading.Condition()
        self.record = record
        self.events = events or []

    @property
    def run_id(self) -> str:
        return self.record["run_id"]

    @property
    def finished(self) -> bool:
        return self.record["status"] in TERMINAL_STATUSES

    def to_dict(self) -> dict[str, Any]:
        with self._changed:
            return copy.deepcopy(self.record)

    def state(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Copies of the record and the events, taken together."""
        with self._changed:
            return copy.deepcopy(self.record), copy.deepcopy(self.events)

    def snapshot(self) -> bytes:
        with self._changed:
            return json.dumps({"record": self.record, "events": self.events}, ensure_ascii=False).encode("utf-8")

    def update(self, **fields: Any) -> None:
        with self._changed:
            self.record.update(fields)

    def set_stage(self, name: str, **fields: Any) -> None:
        with self._changed:
            self.record["stages"][name].update(fields)

    def emit(self, event: dict[str, Any]) -> None:
        with self._changed:
            self.events.append(event)
            self._changed.notify_all()

    def finish(self, status: str, final_event: dict[str, Any], **fields: Any) -> None:
        """Set the final status and add the last event in one step, so a reader sees both or neither."""
        with self._changed:
            self.record.update(status=status, finished_at=_now(), **fields)
            self.events.append(final_event)
            self._changed.notify_all()

    def events_since(self, index: int, timeout: float | None = None) -> tuple[list[dict[str, Any]], bool]:
        """Wait for events after `index`. Returns the new events and whether the run has finished."""
        with self._changed:
            self._changed.wait_for(lambda: len(self.events) > index or self.finished, timeout)
            return self.events[index:], self.finished

    def wait_finished(self, timeout: float | None = None) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: self.finished, timeout)


# Page copies shown on screen, kept in memory so switching pages does not wait for Supabase
# (each copy is a few hundred KB; 64 MB holds about 150 pages, the newest first).
DEFAULT_PREVIEW_CACHE_BYTES = 64 * 1024 * 1024


class PreviewCache:
    """A small, thread-safe, size-bounded memory cache of page JPEG copies, oldest dropped first."""

    def __init__(self, max_bytes: int = DEFAULT_PREVIEW_CACHE_BYTES):
        self.max_bytes = max_bytes
        self._items: dict[str, bytes] = {}  # insertion order = use order
        self._size = 0
        self._lock = threading.Lock()

    def get(self, key: str) -> bytes | None:
        with self._lock:
            data = self._items.pop(key, None)
            if data is not None:
                self._items[key] = data  # now the most recently used
            return data

    def put(self, key: str, data: bytes) -> None:
        if len(data) > self.max_bytes:
            return
        with self._lock:
            old = self._items.pop(key, None)
            self._size -= len(old) if old is not None else 0
            self._items[key] = data
            self._size += len(data)
            while self._size > self.max_bytes:
                oldest = next(iter(self._items))
                self._size -= len(self._items.pop(oldest))


def _is_run_record_key(key: str) -> bool:
    parts = key.split("/")
    return len(parts) == 3 and parts[2] == "run.json" and bool(RUN_ID_PATTERN.match(parts[1]))


class LocalRunStore:
    """
    Run records as runs/{run_id}/run.json in a Storage, replaced after every stage, with a copy sent
    to Supabase in the background when a mirror is configured (STORAGE_BACKEND=local).
    """

    name = "local"

    def __init__(self, storage: Storage, mirror: SupabaseMirror | None = None):
        self.storage = storage
        self.mirror = mirror or DisabledMirror()

    def _write(self, run: Run) -> None:
        self.storage.save(run_key(run.run_id), run.snapshot(), overwrite=True)

    def create(self, run: Run) -> None:
        self._write(run)
        # Queued for Supabase before the job can start, so the "pending" copy never lands
        # after the final status (the mirror sends its copies in order).
        self.mirror.submit(run.to_dict())

    def save(self, run: Run) -> bool:
        self._write(run)
        return True

    def publish(self, run: Run) -> bool:
        self._write(run)
        self.mirror.submit(run.to_dict())
        return True

    def flush(self) -> None:
        self.mirror.shutdown()

    def load(self, run_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
        if not self.storage.exists(run_key(run_id)):
            return None
        saved = json.loads(self.storage.load(run_key(run_id)))
        return saved["record"], saved["events"]

    def _records(self) -> list[dict[str, Any]]:
        """Every saved run record. A file that cannot be read is skipped, so one bad file never hides the rest."""
        records = []
        for key in self.storage.list("runs/"):
            if not _is_run_record_key(key):
                continue
            try:
                records.append(json.loads(self.storage.load(key))["record"])
            except (OSError, ValueError, KeyError):
                logger.warning("Skipping unreadable run record %s", key)
        return records

    def recent(self, limit: int) -> list[dict[str, Any]]:
        newest = sorted(self._records(), key=lambda record: record.get("created_at") or "", reverse=True)
        return [run_summary(record) for record in newest[:limit]]

    def unfinished_ids(self) -> list[str]:
        return [record["run_id"] for record in self._records()
                if record.get("status") not in TERMINAL_STATUSES and RUN_ID_PATTERN.match(record.get("run_id", ""))]

    def reviews_by_run(self) -> dict[str, list[dict[str, Any]]]:
        return {record["run_id"]: record.get("reviews") or [] for record in self._records() if "run_id" in record}

    def status(self) -> dict[str, Any]:
        return self.mirror.status()


class JobRunner:
    def __init__(
        self,
        storage: Storage,
        workers: int | None = None,
        mirror: SupabaseMirror | None = None,
        store: Any = None,
    ):
        self.storage = storage
        # Where run records are kept: LocalRunStore (with an optional Supabase copy) unless a
        # store is given (supabase_store.SupabaseRunStore when STORAGE_BACKEND=supabase).
        self.store = store or LocalRunStore(storage, mirror)
        self.mirror = getattr(self.store, "mirror", None) or DisabledMirror()
        self.previews = PreviewCache()
        self.workers = workers or job_workers()
        self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="pipeline-job")
        self._runs: dict[str, Run] = {}  # in submission order, which is also the order runs start in
        self._lock = threading.Lock()
        self._durations: list[float] = []  # seconds taken by the last runs of this process
        self.recover_interrupted_runs()

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)
        self.store.flush()

    def storage_status(self) -> dict[str, Any]:
        """Where runs are kept and the last save result, for /api/health. Never contains a key."""
        return self.store.status()

    # ── Creating and finding runs ─────────────────────────────────

    def submit(
        self,
        *,
        data: bytes,
        file_name: str | None,
        file_type: str,
        page_count: int,
        runtime: LLMTextRuntime,
        provider: OCRProvider,
    ) -> Run:
        """
        Store the upload, create its run, and queue the run. Returns at once.
        Raises QueueFullError, before anything is stored, when MAX_QUEUED_RUNS runs are unfinished,
        and StorageUnavailableError when the upload or its record cannot be saved.
        """
        document_id, run_id = uuid.uuid4().hex, uuid.uuid4().hex
        run = Run({
            "run_id": run_id,
            "document_id": document_id,
            "file_name": file_name or "",
            "file_type": file_type,
            "page_count": page_count,
            "status": "pending",
            "created_at": _now(),
            "started_at": None,
            "finished_at": None,
            "model": runtime.model,
            "mode": runtime.mode,
            "ocr_provider": provider.name,
            "stages": {name: {"status": "pending"} for name in STAGES},
            "incomplete_stages": [],
            "needs_human_review": False,
            "output_checks": {},
            "provenance": {},
            "outputs": {},
            "error": None,
            "reviews": [],
        })
        # The limit is checked before the upload is stored. Storing it can take seconds on Supabase,
        # so it happens outside the lock (queue polls must not wait for it); a second upload that
        # passed the check at the same moment may then take the queue one place over the limit.
        with self._lock:
            waiting = sum(1 for other in self._runs.values() if not other.finished)
            if waiting >= max_queued_runs():
                raise QueueFullError(waiting)
        self.storage.save(document_key(document_id, file_type), data)
        self.store.create(run)
        # One lock around the queue entry and the hand-over to the pool, so runs start in the
        # order they are listed (which is the order queue_status counts in).
        with self._lock:
            self._runs[run_id] = run
            self._drop_old_finished_runs()
            self._pool.submit(self._execute, run, runtime, provider)
        return run

    # ── Human review ──────────────────────────────────────────────

    def add_review(
        self,
        run: Run,
        *,
        decision: str,
        reviewer: str,
        note: str = "",
        corrections: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """
        Record a librarian's decision on a finished run: approved, corrected or rejected.

        The AI outputs and the run status are never changed. A correction is kept beside the
        output it corrects, in the review, so the original AI text stays available. Each review
        is also saved once as its own write-once file, so the history cannot be rewritten.
        Returns the review that was added.
        """
        if decision not in REVIEW_DECISIONS:
            raise ValueError(f"Unknown review decision: {decision}")
        corrections = {key: value for key, value in (corrections or {}).items() if value is not None}
        unknown = set(corrections) - set(CORRECTABLE_OUTPUTS)
        if unknown:
            raise ValueError(f"These outputs cannot be corrected: {', '.join(sorted(unknown))}")
        if decision == "corrected" and not corrections:
            raise ValueError("A correction must change at least one output.")
        if decision != "corrected" and corrections:
            raise ValueError("Only a 'corrected' review can carry corrected text.")

        with run._changed:  # one review at a time per run, so numbers never repeat
            if not run.finished:
                raise RunNotFinishedError("The run has not finished yet.")
            reviews = run.record.setdefault("reviews", [])
            review = {
                "number": len(reviews) + 1,
                "decision": decision,
                "reviewer": reviewer,
                "note": note,
                "corrections": corrections,
                "created_at": _now(),
                "run_status_at_review": run.record["status"],
            }
            self.storage.save(
                review_key(run.run_id, review["number"]),
                json.dumps(review, ensure_ascii=False).encode("utf-8"),
            )
            reviews.append(review)
        self.store.publish(run)
        return copy.deepcopy(review)

    # ── Queue ─────────────────────────────────────────────────────

    def queue_status(self, run: Run) -> dict[str, Any] | None:
        """
        Where a pending run stands: how many unfinished runs were submitted before it, and a rough
        wait in seconds. None once the run has started (or for a run of an earlier server process).
        """
        with self._lock:
            if run.record["status"] != "pending" or self._runs.get(run.run_id) is not run:
                return None
            ahead = 0
            for other in self._runs.values():
                if other is run:
                    break
                if not other.finished:
                    ahead += 1
            durations = list(self._durations)
        per_run = sum(durations) / len(durations) if durations else run_seconds_estimate()
        # The run starts when `ahead - workers + 1` runs ahead of it have ended; runs end in turn.
        rounds = max(0, ahead - self.workers + 1)
        return {
            "position": ahead + 1,
            "ahead": ahead,
            "workers": self.workers,
            "estimated_wait_seconds": int(round(rounds / self.workers * per_run)) if rounds else 0,
        }

    def unfinished_count(self) -> int:
        with self._lock:
            return sum(1 for run in self._runs.values() if not run.finished)

    def recover_interrupted_runs(self) -> list[str]:
        """
        Mark as failed every saved run that was still pending or running when the server stopped,
        so "Dokumen terdahulu" does not show it as "Sedang diproses" forever. Returns their ids.
        """
        recovered = []
        try:
            run_ids = self.store.unfinished_ids()
        except OSError:
            logger.warning("Could not list saved runs to recover interrupted ones.")
            return recovered
        for run_id in run_ids:
            with self._lock:
                if run_id in self._runs:
                    continue
            try:
                run = self._load(run_id)
            except (OSError, ValueError, KeyError):
                logger.warning("Skipping unreadable run record %s", run_id)
                continue
            if run is not None:
                recovered.append(run.run_id)
        if recovered:
            logger.warning("Marked %d run(s) interrupted by a restart as failed.", len(recovered))
        return recovered

    def recent_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """
        The newest runs first, as short summaries for the history list: in-memory runs plus the
        newest saved runs. A saved run that cannot be read is skipped, so one bad record never hides
        the rest. Raises StorageUnavailableError when the store cannot be reached.
        """
        with self._lock:
            summaries = {run_id: run_summary(run.to_dict()) for run_id, run in self._runs.items()}
        for summary in self.store.recent(limit):
            summaries.setdefault(summary["run_id"], summary)
        newest = sorted(summaries.values(), key=lambda summary: summary.get("created_at") or "", reverse=True)
        return newest[:limit]

    def get(self, run_id: str) -> Run | None:
        if not RUN_ID_PATTERN.match(run_id):
            return None
        with self._lock:
            run = self._runs.get(run_id)
        return run or self._load(run_id)

    def _load(self, run_id: str) -> Run | None:
        """Read a run that is no longer in memory from its saved record."""
        saved = self.store.load(run_id)
        if saved is None:
            return None
        run = Run(*saved)
        if not run.finished:
            # Only finished runs are dropped from memory, so the process that owned this one is gone.
            error = RESTART_ERROR
            for name, stage in run.record["stages"].items():
                if stage.get("status") == "running":
                    stage["status"] = "incomplete"
            run.finish("failed", self._done_event(run, "failed", error, None), error=error, needs_human_review=True)
            self.store.publish(run)  # once, so history and later reads agree
        return run

    def _save(self, run: Run) -> None:
        """A progress save. The run state is kept in memory too, so a failed save never stops the run."""
        try:
            self.store.save(run)
        except OSError:
            logger.exception("Progress save of run %s failed; the next save sends it again.", run.run_id)

    def _keep(self, key: str, data: bytes) -> None:
        """A write-once copy of OCR output. Its content is also in the run record, so a failure is only logged."""
        try:
            self.storage.save(key, data)
        except (StorageUnavailableError, FileExistsError):
            logger.exception("Could not keep %s; the run record still has this output.", key)

    def _drop_old_finished_runs(self) -> None:
        finished = [run_id for run_id, run in self._runs.items() if run.finished]
        for run_id in finished[: max(0, len(self._runs) - MAX_RUNS_IN_MEMORY)]:
            del self._runs[run_id]

    # ── Running the stages ────────────────────────────────────────

    def _execute(self, run: Run, runtime: LLMTextRuntime, provider: OCRProvider) -> None:
        started = time.time()
        error = None
        # The page images OCR reads exist only in this folder, which is deleted when the run ends.
        workdir = tempfile.TemporaryDirectory(prefix="qalam-run-")
        try:
            run.update(status="running", started_at=_now())
            self._save(run)
            page_paths = self._render(run, Path(workdir.name))
            ocr_text = self._ocr(run, page_paths, provider)
            self._check_scan(run, provider)
            jawi_check = (
                check_jawi_text(ocr_text, dictionary_coverage, self._judged_confidence(run, provider))
                if ocr_text.strip() else None
            )
            if jawi_check is not None:
                run.set_stage("ocr", jawi_check=jawi_check)
            if jawi_check is not None and jawi_check["passed"]:
                self._agents(run, ocr_text, runtime)
            elif jawi_check is not None:
                # Not Jawi (an English PDF, a photo): no OpenRouter credit is spent on it.
                error = skip_error(jawi_check)
                self._skip_agents(run, error)
            else:
                error = "No OCR text was produced, so the agent stages were skipped."
                self._skip_agents(run, error)
                stages = run.to_dict()["stages"]
                cause = stages["render"].get("error") or stages["ocr"].get("error")
                if cause:
                    error += f" Cause: {cause}"
        except Exception as exc:  # noqa: BLE001 - a run must always reach a final status
            logger.exception("Run %s failed outside the fault handler.", run.run_id)
            error = f"{type(exc).__name__}: {exc}"
        finally:
            workdir.cleanup()
        self._finish(run, error, started)

    @staticmethod
    def _judged_confidence(run: Run, provider: OCRProvider) -> float | None:
        """The OCR mean confidence for the Jawi check, only from a provider it was measured for (TrOCR)."""
        if not getattr(provider, "jawi_confidence_check", False):
            return None
        return run.to_dict()["stages"]["ocr"].get("mean_confidence")

    def _finish(self, run: Run, error: str | None, started: float) -> None:
        record = run.to_dict()
        for name, stage in record["stages"].items():
            if stage["status"] == "running":  # only possible after a crash outside the fault handler
                run.set_stage(name, status="incomplete")

        gate_flagged = record["stages"]["agreement_gate"]["status"] in ("flagged", "skipped")
        checks_flagged = bool((record.get("output_checks") or {}).get("needs_review"))
        # A low-resolution, (nearly) empty or unsurely read page: the text may look fine and still be wrong.
        scan_flagged = (record["stages"]["ocr"].get("scan_check") or {}).get("passed") is False
        if error:
            status = "failed"
        elif record["incomplete_stages"] or gate_flagged or checks_flagged or scan_flagged:
            status = "needs_review"
        else:
            status = "completed"
        duration = round(time.time() - started, 2)
        run.finish(
            status,
            self._done_event(run, status, error, duration),
            error=error,
            needs_human_review=status != "completed",
        )
        if status != "failed":  # a run that fails early says nothing about how long a real one takes
            with self._lock:
                self._durations = (self._durations + [duration])[-RECENT_DURATIONS_KEPT:]
        self.store.publish(run)

    @staticmethod
    def _done_event(run: Run, status: str, error: str | None, total_duration: float | None) -> dict[str, Any]:
        record = run.to_dict()
        return {
            "type": "pipeline_done",
            "run_id": record["run_id"],
            "status": status,
            "total_duration": total_duration,
            "model": record["model"],
            "mode": record["mode"],
            "incomplete_stages": record["incomplete_stages"],
            "output_checks": record.get("output_checks") or {},
            "provenance": record.get("provenance") or {},
            "needs_human_review": status != "completed",
            "error": error,
        }

    def _start_stage(self, run: Run, name: str, label: str) -> None:
        run.set_stage(name, status="running")
        run.emit({"type": "agent_start", "agent": name, "label": label})
        self._save(run)

    def _mark_incomplete(self, run: Run, names: list[str]) -> None:
        run.update(incomplete_stages=run.to_dict()["incomplete_stages"] + names)

    def _render(self, run: Run, workdir: Path) -> list[Path]:
        """Stage 1: turn the upload into one PNG per page in the run's working folder. Returns the paths."""
        record = run.to_dict()
        self._start_stage(run, "render", "Page Rendering")
        dpi = render_dpi(record["ocr_provider"]) if record["file_type"] == "pdf" else None
        resolution: list[dict] = []
        outcome = run_stage(
            "render", self._render_pages, record["document_id"], record["file_type"], dpi, workdir, resolution,
            fallback=[],
        )

        run.set_stage(
            "render",
            status="incomplete" if outcome.incomplete else "completed",
            duration=outcome.duration, error=outcome.error, attempts=outcome.attempts,
            pages=len(outcome.output), dpi=dpi,
            # The detail the upload really has (the render DPI above is only the size it was drawn at).
            scan_resolution=list(resolution),
        )
        if outcome.incomplete:
            self._mark_incomplete(run, ["render"])
        run.emit({
            "type": "agent_done", "agent": "render", "label": "Page Rendering",
            "result": {"pages": len(outcome.output), "dpi": dpi},
            "duration": outcome.duration, "incomplete": outcome.incomplete,
            "error": outcome.error, "attempts": outcome.attempts,
        })
        self._save(run)
        return outcome.output

    def _render_pages(self, document_id: str, file_type: str, dpi: int | None, workdir: Path,
                      resolution: list[dict] | None = None) -> list[Path]:
        data = self.storage.load(document_key(document_id, file_type))
        if resolution is not None:
            try:
                resolution.extend(scan_resolution(data, file_type))
            except Exception:  # noqa: BLE001 - measuring the scan must never stop the rendering
                logger.exception("Could not measure the scan resolution of document %s", document_id)
        paths = []
        for number, png in enumerate(iter_page_pngs(data, file_type, dpi), start=1):
            path = workdir / f"page_{number:04d}.png"
            path.write_bytes(png)
            paths.append(path)
            self._save_preview(document_id, number, png)
        return paths

    def _save_preview(self, document_id: str, number: int, png: bytes) -> None:
        """Keep the JPEG copy shown on screen. If it fails the page route makes it again from the original."""
        try:
            jpeg = page_preview_jpeg(png)
            key = page_preview_key(document_id, number)
            self.previews.put(key, jpeg)  # shown from memory even if the save below fails
            self.storage.save(key, jpeg)
        except FileExistsError:
            pass
        except Exception:  # noqa: BLE001 - the screen copy must never stop OCR
            logger.exception("Could not keep the screen copy of page %s of document %s", number, document_id)

    def _ocr(self, run: Run, page_keys: list[Path], provider: OCRProvider) -> str:
        """
        Stage 2: OCR every page and return the article text (pages joined in order).

        A page that fails is skipped and marks the stage incomplete; the other pages
        still count. The provider output is saved once per page and never changed.
        """
        if not page_keys:
            reason = "No pages were rendered."
            run.set_stage("ocr", status="skipped", reason=reason)
            run.emit({"type": "agent_skipped", "agent": "ocr", "label": "OCR", "reason": reason})
            return ""

        record = run.to_dict()
        self._start_stage(run, "ocr", "OCR")
        started = time.time()
        document_name = safe_document_name(record["file_name"])

        def recognise(number: int, key: str) -> list:
            page = PageImage(document_name, number, len(page_keys), key.read_bytes())
            return provider.recognise_page(page)

        pages, texts = [], []
        for number, key in enumerate(page_keys, start=1):
            outcome = run_stage(
                f"ocr_page_{number}", recognise, number, key, fallback=[], timeout=ocr_page_timeout(),
            )
            lines = [line.to_dict() for line in outcome.output]
            page = {
                "page": number,
                "status": outcome.status,
                "error": outcome.error,
                "duration": outcome.duration,
                "mean_confidence": _mean([line["confidence"] for line in lines if line["confidence"] is not None]),
                "lines": lines,
            }
            self._keep(
                f"runs/{run.run_id}/ocr/page_{number:04d}.json",
                json.dumps({"provider": provider.name, **page}, ensure_ascii=False).encode("utf-8"),
            )
            pages.append(page)
            if lines:
                texts.append("\n".join(line["text"] for line in lines))

        ocr_text = "\n".join(texts)
        self._keep(f"runs/{run.run_id}/ocr/ocr_text.txt", ocr_text.encode("utf-8"))

        failed = [page for page in pages if page["status"] != "completed"]
        error = None
        if failed:
            numbers = ", ".join(str(page["page"]) for page in failed)
            error = f"OCR failed on page(s) {numbers}: {failed[0]['error']}"
            self._mark_incomplete(run, ["ocr"])
        # Which weights produced this text (hashes cached by path, size and mtime); None for fixture/Tesseract.
        model_info = provider.model_info() if hasattr(provider, "model_info") else None
        # "cuda" or "cpu" for TrOCR, so page timings (NFR03) can be read with the hardware; None otherwise.
        device = provider.device_in_use() if hasattr(provider, "device_in_use") else None
        confidences = [line["confidence"] for page in pages for line in page["lines"] if line["confidence"] is not None]
        mean_confidence = _mean(confidences)
        # Recorded for the reviewer only: the threshold is not calibrated yet, so it does not change the run status.
        low_confidence_lines = sum(1 for page in pages for line in page["lines"] if line.get("low_confidence"))
        duration = round(time.time() - started, 3)

        run.set_stage(
            "ocr",
            status="incomplete" if failed else "completed",
            duration=duration, error=error, provider=provider.name,
            pages=len(pages), failed_pages=[page["page"] for page in failed], mean_confidence=mean_confidence,
            low_confidence_lines=low_confidence_lines,
            # The resolution the provider saw; None for an image upload, which keeps its own resolution.
            render_dpi=record["stages"]["render"].get("dpi"),
            model=model_info,
            device=device,
        )
        run.update(outputs={"ocr_text": ocr_text, "ocr_mean_confidence": mean_confidence, "ocr_pages": pages})
        run.emit({
            "type": "agent_done", "agent": "ocr", "label": "OCR",
            "result": ocr_text,
            "duration": duration, "incomplete": bool(failed), "error": error,
            "provider": provider.name, "mean_confidence": mean_confidence, "model": model_info, "device": device,
            "pages": [
                {"page": page["page"], "status": page["status"], "lines": len(page["lines"]),
                 "mean_confidence": page["mean_confidence"]}
                for page in pages
            ],
        })
        self._save(run)
        return ocr_text

    def _check_scan(self, run: Run, provider: OCRProvider) -> None:
        """
        Flag a low-resolution page, a (nearly) empty one, or one the OCR model was unsure of beside
        pages it read well (input_check.check_scan_quality). The flag makes
        the run end "needs_review" instead of "completed"; it never stops the run or changes outputs.
        """
        record = run.to_dict()
        pages = (record.get("outputs") or {}).get("ocr_pages") or []
        resolution = record["stages"]["render"].get("scan_resolution") or []
        if not pages and not resolution:
            return
        try:
            # The fixture provider returns saved text and never looks at the image, so its resolution cannot matter.
            check = check_scan_quality(
                resolution, pages, check_resolution=getattr(provider, "reads_image", True),
                check_confidence=getattr(provider, "jawi_confidence_check", False),
            )
        except Exception:  # noqa: BLE001 - a check must never stop the run
            logger.exception("Scan check of run %s could not run.", run.run_id)
            return
        run.set_stage("ocr", scan_check=check)
        run.emit({"type": "scan_check_done", **check})
        self._save(run)

    def _agents(self, run: Run, ocr_text: str, runtime: LLMTextRuntime) -> None:
        """Stages 3 to 7: the same agent pipeline as the text endpoint, on the whole article text."""
        started = time.time()
        routing = plan_agents(ocr_text)
        run.emit({
            "type": "orchestrator_decision",
            "label": routing["label"],
            "skip_summary": routing["skip_summary"],
            "word_count": routing["word_count"],
            "duration": round(time.time() - started, 3),
        })

        final: dict[str, Any] = {}
        for event in iter_agent_pipeline(ocr_text, runtime, skip_summary=routing["skip_summary"]):
            if event["type"] == "pipeline_result":
                final = event
                continue
            self._record_agent_event(run, event)
            run.emit(event)
            if event["type"] != "agent_start":
                self._save(run)

        stage_status = final["stage_status"]
        run.set_stage(
            "romanisation",
            method_a=stage_status["romanisation_method_a"],
            method_b=stage_status["romanisation_method_b"],
        )
        self._mark_incomplete(run, final["incomplete_stages"])
        ocr_model = run.to_dict()["stages"]["ocr"].get("model")
        run.update(output_checks=final["output_checks"], provenance={**final["provenance"], "ocr_model": ocr_model})
        run.update(outputs={
            **run.to_dict()["outputs"],
            "romanisation": final["romanisation"],
            "translation": final["translation"],
            "summary": final["summary"],
            "knowledge": final["knowledge"],
        })

    @staticmethod
    def _record_agent_event(run: Run, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "agent_start":
            run.set_stage(event["agent"], status="running")
        elif kind == "agent_done":
            run.set_stage(
                event["agent"],
                status="incomplete" if event["incomplete"] else "completed",
                duration=event["duration"], error=event.get("error"), attempts=event.get("attempts"),
            )
        elif kind == "agent_skipped":
            run.set_stage(event["agent"], status="skipped", reason=event["reason"])
        elif kind == "agreement_gate_done":
            details = {key: value for key, value in event.items() if key not in ("type", "status")}
            run.set_stage("agreement_gate", status=GATE_STAGE_STATUS[event["status"]], gate_status=event["status"], **details)

    @staticmethod
    def _skip_agents(run: Run, reason: str) -> None:
        run.set_stage("agreement_gate", status="skipped", reason=reason)
        for agent, label in AGENT_LABELS.items():
            run.set_stage(agent, status="skipped", reason=reason)
            run.emit({"type": "agent_skipped", "agent": agent, "label": label, "reason": reason})
