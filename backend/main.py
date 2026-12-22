"""
FastAPI backend for the Classical Malay Multi-Agent Pipeline.

Run with:
    python run_server.py
or:
    uvicorn backend.main:app --reload --port 8000
"""
from __future__ import annotations

import json
import logging
import sys
import threading
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import Headers

from backend.access_gate import (
    COOKIE_MAX_AGE_SECONDS,
    COOKIE_NAME,
    LOGIN_PAGE,
    LOGIN_ROUTE,
    LOGOUT_ROUTE,
    AccessGate,
    LoginThrottle,
    access_password,
    access_token,
    client_key,
    gate_enabled,
    has_access,
    is_https,
    password_matches,
)
from document_storage import (
    STORAGE_UNAVAILABLE_MESSAGE,
    LocalStorage,
    StorageUnavailableError,
    storage_backend,
)
from job_runner import (
    REVIEW_DECISIONS,
    JobRunner,
    QueueFullError,
    Run,
    RunNotFinishedError,
    document_key,
    max_queued_runs,
    page_image_key,
    page_preview_key,
)
from llm_text_runtime import (
    LLMNotConfiguredError,
    LLMTextRuntime,
    _get_int_env,
    allowed_models,
    default_model,
    demo_mock_enabled,
    env_flag,
    env_value,
)
from ocr_providers import build_ocr_provider
from supabase_sync import SupabaseMirror
from uat_log import PARTICIPANT_COOKIE, UatLog, clean_participant, uat_log_enabled
from pdf_render import UnreadableDocumentError, count_pages, detect_file_type, page_preview_jpeg, render_page_png
from run_export import EXPORT_FORMATS, ExportNotReadyError, build_export, export_filename
from pipeline_runner import iter_agent_pipeline, plan_agents

logger = logging.getLogger(__name__)

DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://localhost:8000"
DEFAULT_MAX_TEXT_CHARS = 50000
DEFAULT_MAX_UPLOAD_MB = 25
# One Majalah Qalam article is 1 to 4 pages; a longer PDF costs OCR time and OpenRouter credit for
# everyone in the queue (lowered from 30 on 18 Dec 2026).
DEFAULT_MAX_UPLOAD_PAGES = 5
UPLOAD_FORM_OVERHEAD_BYTES = 64 * 1024  # multipart boundaries and the other form fields
UPLOAD_ROUTE = "/api/documents"
SSE_KEEPALIVE_SECONDS = 15
MAX_POLL_WAIT_SECONDS = 25  # well under the 100 s a Cloudflare proxy waits for a response
MOCK_MODEL = "mock"


def cors_origins() -> list[str]:
    """Browser origins allowed to call the API, from CORS_ALLOWED_ORIGINS (comma-separated)."""
    raw = env_value("CORS_ALLOWED_ORIGINS", DEFAULT_CORS_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def max_text_chars() -> int:
    return _get_int_env("MAX_TEXT_CHARS") or DEFAULT_MAX_TEXT_CHARS


def max_upload_bytes() -> int:
    return (_get_int_env("MAX_UPLOAD_MB") or DEFAULT_MAX_UPLOAD_MB) * 1024 * 1024


def max_upload_pages() -> int:
    return _get_int_env("MAX_UPLOAD_PAGES") or DEFAULT_MAX_UPLOAD_PAGES


def has_jawi_letters(text: str) -> bool:
    """True when the text has at least one Arabic-script letter (Jawi is written in it).

    Digits, punctuation and Latin letters do not count, so pasted English or Rumi text is refused.
    """
    return any(
        unicodedata.category(ch).startswith("L") and unicodedata.name(ch, "").startswith("ARABIC")
        for ch in text
    )


def live_events_enabled() -> bool:
    """
    False when LIVE_EVENTS=false: the frontend then follows runs with the polling route instead
    of the event stream, and hides the pasted-text mode (which only streams). Cloudflare quick
    tunnels do not carry Server-Sent Events, so `run_server.py --tunnel` sets it to false.
    """
    return env_value("LIVE_EVENTS", "true").lower() not in ("0", "false", "no", "off")


def _file_too_large() -> str:
    return f"File is too large. The limit is {max_upload_bytes() // (1024 * 1024)} MB."


class UploadSizeLimit:
    """Reject an oversized upload from its Content-Length header, before the body is read."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST" and scope["path"] == UPLOAD_ROUTE:
            length = Headers(scope=scope).get("content-length", "")
            if length.isdigit() and int(length) > max_upload_bytes() + UPLOAD_FORM_OVERHEAD_BYTES:
                response = JSONResponse({"detail": _file_too_large()}, status_code=413)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


app = FastAPI(title="Classical Malay Pipeline API", version="0.1.0")


@app.exception_handler(StorageUnavailableError)
async def storage_unavailable(_request: Request, exc: StorageUnavailableError) -> JSONResponse:
    """Supabase (or the storage folder) could not be reached: a clear Malay message, never a raw error."""
    logger.error("Storage unavailable: %s", exc)
    return JSONResponse({"detail": STORAGE_UNAVAILABLE_MESSAGE}, status_code=503, headers={"Retry-After": "60"})

# The last middleware added runs first: CORS, then the access gate (ACCESS_PASSWORD), then the
# upload size check, so CORS headers are also set on a 401 or 413 and nobody can upload without
# the password.
app.add_middleware(UploadSizeLimit)
app.add_middleware(AccessGate)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

_job_runner: JobRunner | None = None
_job_runner_lock = threading.Lock()
_login_throttle = LoginThrottle()


_uat_logs: dict[str, UatLog] = {}


def uat_log() -> UatLog:
    """
    The UAT task log in the job runner's storage folder (records only while UAT_LOG=true). With
    Supabase as the store the log stays in the local STORAGE_DIR: it is a server log, not system data.
    """
    root = str(getattr(get_job_runner().storage, "root", None) or LocalStorage().root)
    with _job_runner_lock:
        return _uat_logs.setdefault(root, UatLog(root))


def participant_of(connection: Request) -> str | None:
    """The participant code typed on the login page, or None."""
    try:
        return clean_participant(connection.cookies.get(PARTICIPANT_COOKIE))
    except ValueError:
        return None


def get_job_runner() -> JobRunner:
    """The one job runner of this process, created on first use."""
    global _job_runner
    with _job_runner_lock:
        if _job_runner is None:
            _job_runner = build_job_runner()
        return _job_runner


def build_job_runner() -> JobRunner:
    """
    STORAGE_BACKEND=supabase: Supabase is the only store (files in its bucket, runs in its tables).
    Otherwise the local folder is the store and runs are copied to Supabase when it is configured.
    """
    if storage_backend() == "supabase":
        from supabase_store import build_supabase_store

        storage, store = build_supabase_store()
        return JobRunner(storage, store=store)
    return JobRunner(LocalStorage(), mirror=SupabaseMirror())


MAX_REVIEW_TEXT_CHARS = 100000


class ReviewCorrections(BaseModel):
    """Corrected text for the outputs a librarian may correct. The Jawi OCR text is never corrected."""
    model_config = ConfigDict(extra="forbid")  # ocr_text or any other field is refused with 422
    romanisation: str | None = Field(None, max_length=MAX_REVIEW_TEXT_CHARS)
    translation: str | None = Field(None, max_length=MAX_REVIEW_TEXT_CHARS)
    summary: str | None = Field(None, max_length=MAX_REVIEW_TEXT_CHARS)


class ClientErrorReport(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    where: str = Field("", max_length=200)


class ReviewRequest(BaseModel):
    decision: Literal[REVIEW_DECISIONS]  # approved | corrected | rejected
    reviewer: str = Field(..., max_length=100)
    note: str = Field("", max_length=2000)
    corrections: ReviewCorrections | None = None


class LoginRequest(BaseModel):
    password: str = Field(..., max_length=200)
    participant: str | None = Field(None, max_length=40)  # UAT participant code, e.g. P3; required while UAT_LOG=true


class PipelineRequest(BaseModel):
    jawi_text: str
    model: str | None = None  # None means the server default


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _server_default_model() -> str:
    """OPENROUTER_MODEL when it is on the allowlist, otherwise the first allowlist entry."""
    allowed = allowed_models()
    configured = default_model()
    return configured if configured in allowed else allowed[0]


def _resolve_model(requested: str | None) -> str:
    """Return the model to run, or raise 400 when the client asks for one that is not allowed."""
    model = (requested or "").strip() or _server_default_model()
    if model == MOCK_MODEL:
        if demo_mock_enabled():
            return model
        raise HTTPException(
            status_code=400,
            detail="Mock mode is only available when the server runs with APP_MODE=demo_mock.",
        )
    allowed = allowed_models()
    if model not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model[:100]}' is not allowed. Allowed models: {', '.join(allowed)}",
        )
    return model


def _build_runtime(model: str) -> LLMTextRuntime:
    """Create the agent runtime, or raise 503 instead of silently serving mock text."""
    if model == MOCK_MODEL:
        return LLMTextRuntime(provider="mock")
    try:
        return LLMTextRuntime(model=model, allow_mock_fallback=demo_mock_enabled())
    except LLMNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=f"LLM provider is not available: {exc}") from exc


def _get_run(run_id: str) -> Run:
    run = get_job_runner().get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run


@app.get("/api/health")
def health() -> dict:
    runner = get_job_runner()
    return {
        "status": "ok",
        "version": "0.1.0",
        "database": runner.storage_status(),
        "queue": {"unfinished": runner.unfinished_count(), "max": max_queued_runs(), "workers": runner.workers},
    }


@app.get("/api/config")
def config() -> dict:
    """Settings the frontend needs to build its model list. Contains no secrets."""
    return {
        "allowed_models": allowed_models(),
        "default_model": _server_default_model(),
        "demo_mock": demo_mock_enabled(),
        "max_text_chars": max_text_chars(),
        "live_events": live_events_enabled(),
        "access_gate": gate_enabled(),
        "uat_log": uat_log_enabled(),
    }


@app.get("/api/session")
def session(connection: Request) -> dict:
    """Who this browser is in a UAT: the participant code given at login (null when none)."""
    return {"participant": participant_of(connection), "uat_log": uat_log_enabled()}


@app.post(LOGIN_ROUTE, status_code=204)
def login(request: LoginRequest, connection: Request) -> Response:
    """Check the shared session password and set the access cookie (only while ACCESS_PASSWORD is set)."""
    if not gate_enabled():
        raise HTTPException(status_code=404, detail="The access gate is off on this server.")
    key = client_key(connection)
    if _login_throttle.blocked(key):
        raise HTTPException(
            status_code=429,
            detail="Terlalu banyak cubaan. Cuba lagi selepas 10 minit. (Too many attempts. Try again in 10 minutes.)",
        )
    if not password_matches(request.password):
        _login_throttle.record_failure(key)
        raise HTTPException(status_code=401, detail="Kata laluan salah. (Wrong password.)")
    try:
        participant = clean_participant(request.participant)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="ID pengguna hanya boleh mengandungi huruf dan nombor, contohnya P3. "
                   "(A user ID has letters and digits only, for example P3.)",
        ) from exc
    if participant is None and uat_log_enabled():
        # Without a code the task log cannot say whose steps these were (QATD, 17 Dec 2026).
        raise HTTPException(
            status_code=400,
            detail="Sila isi ID pengguna anda, contohnya P3. (Please enter your user ID, for example P3.)",
        )
    _login_throttle.clear(key)
    response = Response(status_code=204)
    response.set_cookie(
        COOKIE_NAME, access_token(access_password()), max_age=COOKIE_MAX_AGE_SECONDS,
        httponly=True, samesite="lax", secure=is_https(connection), path="/",
    )
    if participant:
        response.set_cookie(
            PARTICIPANT_COOKIE, participant, max_age=COOKIE_MAX_AGE_SECONDS,
            httponly=True, samesite="lax", secure=is_https(connection), path="/",
        )
    else:
        response.delete_cookie(PARTICIPANT_COOKIE, path="/")
    uat_log().record("login", participant)
    return response


@app.post(LOGOUT_ROUTE, status_code=204)
def logout(connection: Request) -> Response:
    uat_log().record("logout", participant_of(connection))
    response = Response(status_code=204)
    response.delete_cookie(COOKIE_NAME, path="/")
    response.delete_cookie(PARTICIPANT_COOKIE, path="/")
    return response


@app.post("/api/pipeline/run")
def run_pipeline(request: PipelineRequest) -> StreamingResponse:
    limit = max_text_chars()
    if len(request.jawi_text) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"jawi_text is too long ({len(request.jawi_text)} characters). The limit is {limit}.",
        )
    jawi_text = request.jawi_text.strip()
    if not jawi_text:
        raise HTTPException(status_code=400, detail="jawi_text cannot be empty")
    if not has_jawi_letters(jawi_text):
        # English or Rumi text would otherwise go to the romanisers and the LLM as if it were Jawi.
        raise HTTPException(status_code=400, detail="jawi_text has no Jawi letters.")

    # Checked before the stream starts so the client gets a real HTTP error status.
    runtime = _build_runtime(_resolve_model(request.model))

    def generate():
        try:
            started = time.time()

            # ── Orchestrator ──────────────────────────────────────
            routing = plan_agents(jawi_text)
            yield _sse({
                "type":         "orchestrator_decision",
                "label":        routing["label"],
                "skip_summary": routing["skip_summary"],
                "word_count":   routing["word_count"],
                "duration":     round(time.time() - started, 3),
            })

            # ── Agent stages (romanisation A+B → agreement gate → translation → summary ∥ knowledge)
            final: dict = {}
            for event in iter_agent_pipeline(
                jawi_text, runtime, skip_summary=routing["skip_summary"]
            ):
                if event["type"] == "pipeline_result":
                    final = event
                else:
                    yield _sse(event)

            yield _sse({"type": "pipeline_done",
                        "total_duration":     round(time.time() - started, 2),
                        "model":              runtime.model,
                        "mode":               runtime.mode,
                        "incomplete_stages":  final.get("incomplete_stages", []),
                        "output_checks":      final.get("output_checks", {}),
                        "provenance":         final.get("provenance", {}),
                        "needs_human_review": final.get("needs_human_review", True)})

        except Exception as exc:
            yield _sse({"type": "error", "message": str(exc)})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _check_ocr_models(provider) -> None:
    """
    Refuse an upload when the TrOCR provider would run other weights than the evaluated ones
    (ocr_training/evaluated_models.json), unless OCR_ALLOW_UNEVALUATED_MODEL=true. Then the run
    goes ahead and records `evaluated: false`, which the frontend shows as a warning.
    """
    model_info = getattr(provider, "model_info", None)
    if model_info is None:
        return  # fixture and Tesseract providers have no fine-tuned weights
    info = model_info()
    if info["evaluated"] is False and not env_flag("OCR_ALLOW_UNEVALUATED_MODEL"):
        raise HTTPException(
            status_code=503,
            detail="OCR model check failed: " + "; ".join(info["mismatches"]) + ". Fix OCR_MODEL_PATH, "
                   "LINE_DETECTOR_PATH or LINE_DETECTOR_IMGSZ, or set OCR_ALLOW_UNEVALUATED_MODEL=true "
                   "to run an unevaluated model on purpose.",
        )


@app.post(UPLOAD_ROUTE, status_code=202)
def upload_document(connection: Request, file: UploadFile = File(...), model: str | None = Form(None)) -> dict:
    """Store one article (PDF, PNG or JPEG) and start its pipeline run in the background."""
    limit = max_upload_bytes()
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=_file_too_large())

    file_type = detect_file_type(data)  # from the content, not the file name or Content-Type
    if file_type is None:
        raise HTTPException(status_code=400, detail="Unsupported file type. Upload a PDF, PNG or JPEG file.")
    try:
        page_count = count_pages(data, file_type)
    except UnreadableDocumentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    page_limit = max_upload_pages()
    if page_count > page_limit:
        raise HTTPException(
            status_code=413, detail=f"The document has {page_count} pages. The limit is {page_limit}."
        )

    # Same model and key checks as the text endpoint, before anything is stored.
    runtime = _build_runtime(_resolve_model(model))
    try:
        provider = build_ocr_provider()
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=f"OCR is not available: {exc}") from exc
    _check_ocr_models(provider)

    runner = get_job_runner()
    try:
        run = runner.submit(
            data=data, file_name=file.filename, file_type=file_type, page_count=page_count,
            runtime=runtime, provider=provider,
        )
    except QueueFullError as exc:
        raise HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "300"}) from exc
    record = run.to_dict()
    uat_log().record("upload", participant_of(connection), run_id=record["run_id"], file_name=record["file_name"])
    return {
        "document_id": record["document_id"],
        "run_id": record["run_id"],
        "status": record["status"],
        "file_type": file_type,
        "page_count": page_count,
        "status_url": f"/api/runs/{record['run_id']}",
        "events_url": f"/api/runs/{record['run_id']}/events",
        "queue": runner.queue_status(run),
    }


@app.get("/api/runs")
def list_runs(limit: int = 20) -> dict:
    """Recent upload runs, newest first, for the history list (summaries only, no outputs)."""
    if not 1 <= limit <= 100:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 100.")
    return {"runs": get_job_runner().recent_runs(limit)}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str, connection: Request) -> dict:
    """Status, stage statuses and outputs of one run, and its place in the queue while it waits."""
    run = _get_run(run_id)
    uat_log().record("open_run", participant_of(connection), run_id=run_id)
    return {**run.to_dict(), "queue": get_job_runner().queue_status(run)}


@app.get("/api/runs/{run_id}/pages/{page_number}")
def get_run_page(run_id: str, page_number: int, connection: Request, full: bool = False) -> Response:
    """
    One page of the run's upload (numbered from 1), so a reader can compare the text with the
    original scan. By default the smaller JPEG copy kept when the page was rendered, which loads
    quickly through the tunnel; with ?full=true the page image the OCR read, rendered again from
    the stored original at the run's DPI (runs before 18 Dec 2026 kept that PNG; it is used as is).
    """
    record = _get_run(run_id).to_dict()
    render = record.get("stages", {}).get("render", {})
    rendered = render.get("pages") or 0
    document_id = record.get("document_id", "")
    if not 1 <= page_number <= rendered:
        raise HTTPException(status_code=404, detail="Page not found.")
    runner = get_job_runner()
    storage = runner.storage
    uat_log().record("page_image", participant_of(connection), once=True, run_id=run_id, page=page_number,
                     full=full)
    headers = {"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"}
    preview = page_preview_key(document_id, page_number)
    if not full:
        cached = runner.previews.get(preview)  # recent pages are served from memory, not Supabase
        if cached is not None:
            return Response(cached, media_type="image/jpeg", headers=headers)
        try:
            jpeg = storage.load(preview)
            runner.previews.put(preview, jpeg)
            return Response(jpeg, media_type="image/jpeg", headers=headers)
        except FileNotFoundError:
            pass  # not kept (an older run, or the save failed): made below from the page image
    png = _page_png(record, page_number)
    if full:
        return Response(png, media_type="image/png", headers=headers)
    try:
        jpeg = page_preview_jpeg(png)
    except Exception:  # noqa: BLE001 - a failed copy must not hide the page: send the PNG instead
        logger.exception("Page preview failed for run %s page %s; sending the full PNG", run_id, page_number)
        return Response(png, media_type="image/png", headers=headers)
    runner.previews.put(preview, jpeg)
    try:
        storage.save(preview, jpeg)
    except (FileExistsError, StorageUnavailableError):
        pass  # another reader kept it first, or it is kept next time
    return Response(jpeg, media_type="image/jpeg", headers=headers)


def _page_png(record: dict, page_number: int) -> bytes:
    """The page image the OCR read: the PNG an older run kept, or the page rendered again from the original."""
    storage = get_job_runner().storage
    document_id = record.get("document_id", "")
    try:
        return storage.load(page_image_key(document_id, page_number))
    except FileNotFoundError:
        pass
    try:
        original = storage.load(document_key(document_id, record.get("file_type", "")))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Page not found.") from exc
    dpi = (record.get("stages", {}).get("render") or {}).get("dpi")
    try:
        return render_page_png(original, record.get("file_type", ""), page_number, dpi)
    except (UnreadableDocumentError, IndexError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Page not found.") from exc


@app.post("/api/client-errors", status_code=204)
def report_client_error(report: ClientErrorReport, connection: Request) -> Response:
    """
    An error on the reader's device (a script error, or an error message the page showed), so a
    problem during the unsupervised UAT can be traced afterwards. Written to the server console
    and, with UAT_LOG=true, to the task log. Only the error text and where it happened are kept.
    """
    participant = participant_of(connection)
    logger.warning("Browser error (%s) at %s: %s", participant or "-", report.where or "-", report.message)
    uat_log().record("client_error", participant, message=report.message, where=report.where)
    return Response(status_code=204)


@app.post("/api/runs/{run_id}/reviews", status_code=201)
def submit_review(run_id: str, request: ReviewRequest, connection: Request) -> dict:
    """
    A librarian approves, corrects or rejects a finished run. The AI outputs and the run status
    are not changed: the review (with any corrected text) is stored beside them, write-once.
    """
    run = _get_run(run_id)
    reviewer = request.reviewer.strip()
    if not reviewer:
        raise HTTPException(status_code=400, detail="Reviewer name cannot be empty.")
    corrections = request.corrections.model_dump(exclude_none=True) if request.corrections else {}
    # A field left exactly as the AI wrote it is not a correction.
    outputs = run.to_dict().get("outputs") or {}
    corrections = {
        key: value.strip() for key, value in corrections.items()
        if value.strip() and value.strip() != _output_text(outputs, key).strip()
    }
    try:
        review = get_job_runner().add_review(
            run, decision=request.decision, reviewer=reviewer, note=request.note.strip(), corrections=corrections,
        )
    except RunNotFinishedError as exc:
        raise HTTPException(status_code=409, detail="The run has not finished yet, so it cannot be reviewed.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    uat_log().record("review", participant_of(connection), run_id=run_id, decision=review["decision"],
                     number=review["number"], corrected=sorted(review["corrections"]))
    return review


def _output_text(outputs: dict, key: str) -> str:
    value = outputs.get(key) or ""
    if isinstance(value, dict):  # romanisation is stored as its whole result
        value = value.get("text") or ""
    return str(value)


@app.get("/api/runs/{run_id}/export")
def export_run(run_id: str, connection: Request, format: str = "docx") -> Response:
    """
    Download a finished run as a Word (.docx) or plain text (.txt) file: Jawi OCR text, Rumi,
    translation, summary and knowledge, with the run status and the AI-assisted warning.
    Built from the saved record only; nothing is re-run and the record is not changed.
    """
    fmt = format.lower()
    if fmt not in EXPORT_FORMATS:
        raise HTTPException(status_code=400, detail=f"Unsupported export format. Use one of: {', '.join(EXPORT_FORMATS)}.")
    record = _get_run(run_id).to_dict()
    try:
        data = build_export(record, fmt)
    except ExportNotReadyError as exc:
        raise HTTPException(status_code=409, detail="The run has not finished yet, so it cannot be exported.") from exc
    reviews = record.get("reviews") or []
    uat_log().record("export", participant_of(connection), run_id=run_id, format=fmt,
                     review_number=reviews[-1]["number"] if reviews else None)
    return Response(
        data,
        media_type=EXPORT_FORMATS[fmt],
        headers={
            "Content-Disposition": f'attachment; filename="{export_filename(record, fmt)}"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.get("/api/runs/{run_id}/events/poll")
def poll_run_events(connection: Request, run_id: str, after: int = 0, wait: float = 10) -> dict:
    """
    The run's events after the first `after` ones, as plain JSON, for clients that cannot read
    the event stream (a Cloudflare quick tunnel does not carry it). Waits up to `wait` seconds
    for a new event, so a client calls it again at once until `finished` is true.
    """
    if after < 0:
        raise HTTPException(status_code=400, detail="after cannot be negative.")
    wait = min(max(wait, 0.0), MAX_POLL_WAIT_SECONDS)
    run = _get_run(run_id)
    events, finished = run.events_since(after, timeout=wait)
    if finished and events:  # this browser has just received the end of the run
        uat_log().record("run_end_seen", participant_of(connection), once=True, run_id=run_id,
                         status=run.to_dict()["status"])
    return {
        "events": events,
        "next": after + len(events),
        "finished": finished,
        "queue": get_job_runner().queue_status(run),  # null once the run has started
    }


@app.get("/api/runs/{run_id}/events")
def stream_run_events(run_id: str) -> StreamingResponse:
    """
    Replay the run's stage events from the start, then follow it until it finishes. While the run
    waits in the queue, a `queue_status` event (not stored with the run) says where it stands.
    """
    run = _get_run(run_id)
    runner = get_job_runner()

    def generate():
        index = 0
        queue = runner.queue_status(run)
        if queue:
            yield _sse({"type": "queue_status", **queue})
        while True:
            events, finished = run.events_since(index, timeout=SSE_KEEPALIVE_SECONDS)
            for event in events:
                yield _sse(event)
            index += len(events)
            if finished:
                break
            if not events:
                queue = runner.queue_status(run)
                yield _sse({"type": "queue_status", **queue}) if queue else ": keep-alive\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Serve the React/HTML frontend
_frontend = ROOT / "frontend"
if _frontend.exists():
    app.mount("/assets", StaticFiles(directory=str(_frontend)), name="assets")

    @app.get(LOGIN_PAGE, include_in_schema=False)
    def serve_login(connection: Request) -> Response:
        """The session password page; straight to the app when the gate is off or already passed."""
        if not gate_enabled() or has_access(connection):
            return RedirectResponse("/", status_code=303)
        return FileResponse(str(_frontend / "login.html"), headers={"Cache-Control": "no-store"})

    @app.get("/")
    def serve_frontend() -> FileResponse:
        return FileResponse(str(_frontend / "index.html"))
