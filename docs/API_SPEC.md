# API Specification

## Overview

**Project title:** Multi-Agent Framework for Classical Malay Understanding and Knowledge Extraction

The backend API is planned as a Python/FastAPI service. Routes use JSON responses and store persistent data in Supabase.

## Implementation Status

Routes under `/api/` exist in `backend/main.py` today and are marked "implemented prototype" below. The other routes describe the planned Supabase-backed API.

| Implemented route | Covers this part of the planned API |
| --- | --- |
| `GET /api/health` | Health check. Also reports where runs are kept: `{"status": "ok", "version": "0.1.0", "database": {...}, "queue": {"unfinished", "max", "workers"}}`. With `STORAGE_BACKEND=supabase`, `database` is `{"backend": "supabase", "role": "main store", "enabled": true, "bucket", "copies_manuscript_text": true, "unsaved_runs", "last_success", "last_error", "last_error_at"}`, where `unsaved_runs` counts finished runs whose final save is still being retried. With `local` it describes the optional copy: `{"backend": "supabase" or "local_only", "enabled", "copies_manuscript_text", "last_success", "last_error", "last_error_at"}`. `queue.unfinished` counts upload runs waiting or running in this process. Never contains a key. |
| `GET /api/config` | Not in the planned API. |
| `POST /api/pipeline/run` | Agent pipeline on pasted Jawi text. |
| `POST /api/documents` | `POST /documents`, `POST /documents/{document_id}/ocr` and `POST /ocr-results/{ocr_result_id}/pipeline` in one call: upload, OCR and the agent pipeline run as one background job. |
| `GET /api/runs` | Not in the planned API. Recent upload runs, newest first, for the history list. |
| `GET /api/runs/{run_id}` | `GET /pipeline/{pipeline_id}/status` and the result routes (`GET /ocr-results/...`). |
| `GET /api/runs/{run_id}/events` | Not in the planned API. |
| `GET /api/runs/{run_id}/events/poll` | Not in the planned API. The same events as JSON batches, for a Cloudflare quick tunnel, which does not carry Server-Sent Events. |
| `POST /api/login`, `POST /api/logout`, `GET /login` | Not in the planned API. The shared session password for the hands-on UAT (`ACCESS_PASSWORD`); off when it is unset. |
| `GET /api/session` | Not in the planned API. The UAT participant code given at login, for the reviewer name and the UAT task log (`UAT_LOG`). |
| `GET /api/runs/{run_id}/pages/{page_number}` | Not in the planned API. The rendered page image of an upload, so the reader view can show the original scan. |
| `GET /api/runs/{run_id}/export` | Not in the planned API. Download a finished run as Word (.docx) or plain text (.txt). |
| `POST /api/runs/{run_id}/reviews` | `POST /documents/{document_id}/reviews`: a librarian approves, corrects or rejects a finished run. |
| `POST /api/client-errors` | Not in the planned API. The page reports an error on the reader's device to the server log (18 Dec 2026). |

**Session password.** When `ACCESS_PASSWORD` is set, every route except `GET /login`, `POST /api/login` and `POST /api/logout` needs the access cookie that `POST /api/login` sets. Without it, routes under `/api/` answer `401` and every other path (the page, `/assets/...`, `/docs`) redirects to `/login` with `303`. When `ACCESS_PASSWORD` is unset, nothing changes and the login routes answer `404`. Setup for a session: `docs/UAT_TUNNEL.md`.

Where uploads and run records are kept depends on `STORAGE_BACKEND` (`DATABASE_SCHEMA.md`). With `supabase` (the UAT setting since 18 Dec 2026) Supabase is the only store: files are in a private bucket, and the routes read runs, the history list and page images from Supabase. With `local` (default) they are in the `STORAGE_DIR` folder, which the routes read, and each run is copied to the 4 tables in the background when Supabase is configured.

**Storage unavailable.** When Supabase cannot be reached after three attempts (or refuses the request), any route that has to read or write it (upload, `GET /api/runs`, a run that is no longer in memory, page image, review) answers `503` with `Retry-After: 60` and `{"detail": "The online storage cannot be reached right now. Try again in a few minutes."}`, which the page shows in Malay ("Storan dalam talian tidak dapat dihubungi sekarang...", `frontend/error_messages.js`). The cause is written to the server log, never to the response.

## Common Error Response

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "File type is not supported.",
    "details": {}
  }
}
```

The routes implemented today (all under `/api/`) use the FastAPI default error body instead:

```json
{
  "detail": "Model 'openai/gpt-4o' is not allowed. Allowed models: google/gemini-3.8-flash"
}
```

## Status Codes

| Code | Meaning |
| --- | --- |
| 200 | Request completed. |
| 201 | Resource created. |
| 202 | Processing accepted. |
| 400 | Invalid request. |
| 401 | The session password is needed (`ACCESS_PASSWORD` is set and the access cookie is missing or wrong), or `POST /api/login` got the wrong password. |
| 404 | Resource not found. |
| 413 | Request text is longer than the configured limit. |
| 422 | Valid request format but file/content cannot be processed. |
| 429 | Too many wrong passwords on `POST /api/login` (10 in 10 minutes from one visitor). |
| 500 | Internal server error. |
| 503 | External OCR/LLM/API provider unavailable or not configured. |

## Endpoints

### Upload Document

| Item | Detail |
| --- | --- |
| Method | `POST` |
| Route | `/documents` |
| Purpose | Upload scanned Jawi image/PDF and create `manuscript_files` record. |
| Success status | `201 CREATED` |

**Request example**

```http
POST /documents
Content-Type: multipart/form-data

file=qalam_sample.pdf
title=Majalah Qalam sample excerpt
source_collection=Majalah Qalam
year=1955
```

**Response example**

```json
{
  "id": "22222222-2222-2222-2222-222222222222",
  "title": "Majalah Qalam sample excerpt",
  "file_type": "pdf",
  "status": "pending"
}
```

**Validation rules:** File type must be PDF or image. Year should be within project scope where known. File must not exceed configured upload size.

**Errors:** `400`, `422`, `500`.

### Get Uploaded Document

| Item | Detail |
| --- | --- |
| Method | `GET` |
| Route | `/documents/{document_id}` |
| Purpose | Retrieve uploaded document metadata from `manuscript_files`. |
| Success status | `200 OK` |

**Response example**

```json
{
  "id": "22222222-2222-2222-2222-222222222222",
  "title": "Majalah Qalam sample excerpt",
  "source_collection": "Majalah Qalam",
  "year": 1955,
  "status": "pending"
}
```

**Errors:** `404`, `500`.

### Run OCR

| Item | Detail |
| --- | --- |
| Method | `POST` |
| Route | `/documents/{document_id}/ocr` |
| Purpose | Run OCR for an uploaded document and create `ocr_results`. |
| Success status | `202 ACCEPTED` or `200 OK` if completed synchronously. |

**Request example**

```json
{
  "provider": "fine_tuned",
  "benchmark": true
}
```

**Response example**

```json
{
  "ocr_result_id": "33333333-3333-3333-3333-333333333333",
  "provider": "fine_tuned",
  "status": "completed",
  "confidence_score": 0.67,
  "character_accuracy": 0.62,
  "cer": 0.38
}
```

**Validation rules:** Provider must be `fine_tuned`, `tesseract`, or `vlm`. Document must exist and be readable.

**Errors:** `400`, `404`, `422`, `500`, `503`.

### Get OCR Result

| Item | Detail |
| --- | --- |
| Method | `GET` |
| Route | `/ocr-results/{ocr_result_id}` |
| Purpose | Retrieve OCR text and metrics from `ocr_results`. |
| Success status | `200 OK` |

**Response example**

```json
{
  "id": "33333333-3333-3333-3333-333333333333",
  "original_ocr_text": "نمونه جاوي...",
  "confidence_score": 0.67,
  "character_accuracy": 0.62,
  "cer": 0.38,
  "status": "completed"
}
```

**Errors:** `404`, `500`.

### Run Full Agent Pipeline

| Item | Detail |
| --- | --- |
| Method | `POST` |
| Route | `/ocr-results/{ocr_result_id}/pipeline` |
| Purpose | Run romanisation, translation, summarisation, and knowledge extraction. |
| Success status | `202 ACCEPTED` |

**Request example**

```json
{
  "allow_low_confidence": false,
  "llm_provider": "openrouter"
}
```

**Response example**

```json
{
  "pipeline_id": "pipe-001",
  "ocr_result_id": "33333333-3333-3333-3333-333333333333",
  "status": "running",
  "agent_order": [
    "Romanisation Agent (Method A + Method B)",
    "Inter-Method Agreement Gate",
    "Translation Agent",
    "Summarisation Agent + Knowledge Extraction Agent (concurrent)"
  ]
}
```

**Validation rules:** OCR result must exist. Low-confidence OCR requires `allow_low_confidence=true` or human review.

**Errors:** `400`, `404`, `422`, `503`.

### Run Pipeline on Jawi Text (implemented prototype, streaming)

| Item | Detail |
| --- | --- |
| Method | `POST` |
| Route | `/api/pipeline/run` |
| Purpose | Run the agent pipeline on pasted Jawi text and stream progress as Server-Sent Events. |
| Success status | `200 OK` (`text/event-stream`) |

**Request example**

```json
{
  "jawi_text": "ايبو ڤد ماس دهولو",
  "model": "google/gemini-3.8-flash"
}
```

**Validation rules**

- `jawi_text` is required, must not be blank, and may hold at most `MAX_TEXT_CHARS` characters (default 50000).
- `model` is optional. When it is omitted or empty the server uses `OPENROUTER_MODEL` if that model is on the allowlist, otherwise the first allowlist entry.
- `model` must be listed in `OPENROUTER_ALLOWED_MODELS` (default: `google/gemini-3.8-flash` only). The client cannot choose any other model.
- `"model": "mock"` (mock LLM and mock Method A) is accepted only when the server runs with `APP_MODE=demo_mock`.
- A live run needs `OPENROUTER_API_KEY` and `ALLOW_EXTERNAL_MANUSCRIPT_API=true` on the server, because the translation, summary and knowledge agents send manuscript text to OpenRouter.

All of these are checked before the stream starts, so a rejected request gets a normal HTTP error status and never a `200` stream.

**Event stream** (each line is `data: {json}`), in order:

| Event `type` | Key fields |
| --- | --- |
| `orchestrator_decision` | `label`, `skip_summary`, `word_count`, `duration` |
| `agent_start` | `agent` (`romanisation`, `translation`, `summary`, `knowledge`), `label` |
| `agent_done` | `agent`, `result`, `duration`, `incomplete`, `error`; romanisation also has `method_b_text`; translation, summary and knowledge also have `attempts` |
| `agreement_gate_done` | `status` (`passed`, `flagged`, `skipped`), `agreement`, `threshold`, `method_b_coverage`, `reason`, `needs_human_review` |
| `agent_skipped` | `agent`, `reason` (summary skipped for short text) |
| `output_checks_done` | `translation`, `summary`, `grounding` (each `{status, flags, metrics}`), `flag_count`, `needs_review` |
| `scan_check_done` | Upload runs, right after the OCR `agent_done` (since 19 Dec 2026): `passed`, `flags` (each `{code, page, message}` with `dpi`, `long_side_px`, `jawi_letters` or `mean_confidence`), `pages` (the scan resolution per page), `resolution_checked`, `min_scan_dpi`, `min_long_side_px`, `min_jawi_letters_per_page`, `confidence_checked`, `min_page_confidence`. Codes: `low_resolution` (a PDF scan under `MIN_SCAN_DPI`, or an image whose long side is under `min_long_side_px`), `little_text` (a page whose OCR text has fewer than `MIN_JAWI_LETTERS` Jawi letters) and `unsure_page` (since 22 Dec 2026, TrOCR only: a page whose mean confidence is below `MIN_OCR_MEAN_CONFIDENCE` while another page is not). Any flag makes the run end `needs_review`, never `completed`; the run is not stopped. Kept in `stages.ocr.scan_check`; the measured resolution is also in `stages.render.scan_resolution` (`[{page, source, dpi, long_side_px}]`, `dpi` null for a born-digital PDF page or an image). |
| `pipeline_done` | `total_duration`, `model`, `mode`, `incomplete_stages`, `output_checks`, `provenance`, `needs_human_review` |
| `error` | `message` (unexpected failure outside the stage fault handler) |

`summary` and `knowledge` `agent_done` events arrive in completion order because the two stages run concurrently.

`attempts` is the number of times the stage was called. The three LLM stages are retried up to 2 times after an exception or a timeout, so the value is 1 to 3. A stage that still fails has `incomplete: true` and an `error` message. Its `result` is then the fallback: the romanised text for translation, an empty string for summary, and `{}` for knowledge.

`mode` in `pipeline_done` is `live` or `mock`. It is `mock` only when the server runs with `APP_MODE=demo_mock`.

**Output checks.** `output_checks_done` comes after the last `agent_done` and before `pipeline_done`. Each stage has `status` (`passed`, `flagged`, `skipped`), a `flags` list of `{code, message, ...}` and `metrics`. Flag codes: translation `language`, `length_ratio`, `empty`; summary `sentence_count`, `length_ratio`, `empty`; grounding `ungrounded_numbers`, `ungrounded_names` (with the missing values in `items`). The checks never stop the run. Any flag makes `needs_human_review` true. If the checks themselves fail, the object is `{error, flag_count: 1, needs_review: true}`.

```json
{
  "type": "output_checks_done",
  "translation": {"status": "passed", "flags": [], "metrics": {"words": 13, "malay_word_share": 0.54, "english_word_share": 0.0, "arabic_script_share": 0.0, "length_ratio": 1.9, "chars": 84, "source_chars": 44}},
  "summary": {"status": "flagged", "flags": [{"code": "sentence_count", "message": "The summary has 1 sentence(s); 3-5 expected.", "sentences": 1, "allowed": [3, 5]}], "metrics": {"sentences": 1, "length_ratio": 0.18, "chars": 15}},
  "grounding": {"status": "flagged", "flags": [{"code": "ungrounded_names", "message": "Capitalised names in the summary that are not in the translation.", "items": ["Sukarno"]}], "metrics": {"numbers_checked": 0, "names_checked": 1}},
  "flag_count": 2,
  "needs_review": true
}
```

**Provenance.** `provenance` in `pipeline_done` records what produced the run: `{"model", "mode", "temperature": {"translation": 0.0, "summary": 0.0, "knowledge": 0.0, "knowledge_repair": 0.0}, "git_commit", "git_dirty", "prompt_sha256": {"translation", "summary", "knowledge", "knowledge_repair"}}`. `git_commit` and `git_dirty` are `null` when git is not available.

**Knowledge result.** The `result` of the `knowledge` `agent_done` event is validated on the server and always has this shape:

```json
{
  "people": ["Sukarno"],
  "places": ["Kuala Lumpur"],
  "dates": ["1955"],
  "organizations": [],
  "themes": ["lawatan"],
  "key_claims": [],
  "evidence": [
    {"entity": "Sukarno", "quote": "Sukarno melawat Kuala Lumpur"}
  ]
}
```

The six named fields are lists of strings. `evidence` may be empty. Each `quote` is checked on the server and is kept only if it appears word for word in the translation that was given to the agent. If the model output is still invalid after one repair call, the stage is incomplete and `result` is `{}`.

**Errors**

| Status | When |
| --- | --- |
| `400` | `jawi_text` is blank, has no Jawi (Arabic-script) letter (`"jawi_text has no Jawi letters."`; digits, punctuation and Latin text do not count), the model is not on the allowlist, or `"mock"` is requested without `APP_MODE=demo_mock`. |
| `413` | `jawi_text` is longer than `MAX_TEXT_CHARS`. |
| `422` | The body is not valid JSON or `jawi_text` is missing (FastAPI validation). |
| `503` | Live LLM calls are not available: `OPENROUTER_API_KEY` is missing or `ALLOW_EXTERNAL_MANUSCRIPT_API` is not `true`. The server does not answer with mock text in this case. With `APP_MODE=demo_mock` the run proceeds with mock output and `mode: mock` instead. |

A failure inside a stage after the stream has started does not change the HTTP status. It is reported in that stage's `agent_done` event and in `incomplete_stages`.

### Get Frontend Configuration (implemented prototype)

| Item | Detail |
| --- | --- |
| Method | `GET` |
| Route | `/api/config` |
| Purpose | Tell the frontend which models it may offer and how long the input may be. Contains no secrets. |
| Success status | `200 OK` |

**Response example**

```json
{
  "allowed_models": ["google/gemini-3.8-flash"],
  "default_model": "google/gemini-3.8-flash",
  "demo_mock": false,
  "max_text_chars": 50000,
  "live_events": true,
  "access_gate": false,
  "uat_log": false
}
```

`uat_log` is true when `UAT_LOG=true`: the server keeps the UAT task log (below, under Session Password).

The frontend builds its model list from `allowed_models` and adds a mock option only when `demo_mock` is true. When `live_events` is false (`LIVE_EVENTS=false`, set by `run_server.py --tunnel`), it follows upload runs with `GET /api/runs/{run_id}/events/poll` and hides the pasted-text mode, which only streams. When `access_gate` is true it shows a "Log keluar" button.

### Session Password (implemented prototype)

| Item | Detail |
| --- | --- |
| Method | `POST` |
| Route | `/api/login` (and `/api/logout`) |
| Purpose | Check the shared session password and set the access cookie, only while `ACCESS_PASSWORD` is set. `GET /login` serves the password page, or redirects to `/` when the gate is off or already passed. |
| Success status | `204 No Content` with `Set-Cookie: qalam_access=...; HttpOnly; SameSite=Lax; Path=/; Max-Age=43200`, plus `Secure` when the request came over HTTPS (the tunnel sets `X-Forwarded-Proto: https`). |

**Request body**

```json
{ "password": "the session password", "participant": "P3" }
```

`participant` is the UAT participant code (1 to 12 letters, digits, `-` or `_`; stored in upper case). It is required while `UAT_LOG=true` (since 22 Dec 2026) and optional otherwise. When given, a second cookie `qalam_participant` (HttpOnly, SameSite=Lax, same lifetime) keeps it; when not, that cookie is cleared. `GET /api/session` answers `{"participant": "P3" or null, "uat_log": true|false}`, and the page uses the code as the reviewer name.

**UAT task log.** With `UAT_LOG=true`, these routes append one line to `<STORAGE_DIR>/uat_log/events.jsonl` with the time, the participant code (`-` when none) and the event: `login`, `logout`, `upload` (run id, file name), `run_end_seen` (the poll route delivered the end of a run to that browser, once per run), `open_run` (`GET /api/runs/{id}`), `page_image` (once per run, page and `full` flag; page 1 is requested by itself when the run's pages are rendered, so this event alone does not show that the person looked at it), `review` (decision, review number, corrected fields), `export` (format, and the number of the latest review it contains) and `client_error` (the error text and where it happened, from `POST /api/client-errors`). Nothing else about the person is stored: no name, IP address or device. `scripts/uat_log_report.py` turns it into one row of task evidence per participant.

The cookie holds an HMAC-SHA256 of a fixed message keyed with the password, never the password itself. A server restart keeps people signed in; changing `ACCESS_PASSWORD` signs everyone out. `POST /api/logout` clears the cookie and always answers `204`.

**Errors**

| Status | When |
| --- | --- |
| `400` | `participant` is not a code (letters, digits, `-`, `_`, at most 12), or is empty while `UAT_LOG=true`. The password was right but no cookie is set. |
| `401` | Wrong password. |
| `404` | `ACCESS_PASSWORD` is not set, so there is nothing to log in to. |
| `429` | 10 wrong passwords in 10 minutes from one visitor (`CF-Connecting-IP` behind the tunnel, otherwise the client address). Even the right password waits until the window ends. |

### Upload Document and Start Run (implemented prototype)

| Item | Detail |
| --- | --- |
| Method | `POST` |
| Route | `/api/documents` |
| Purpose | Store one article and start its pipeline run in the background. One upload is one article. |
| Success status | `202 ACCEPTED` |

**Request** (`multipart/form-data`)

| Field | Required | Meaning |
| --- | --- | --- |
| `file` | Yes | The article as a PDF, or a single page as PNG or JPEG. |
| `model` | No | Same rules as `model` on `/api/pipeline/run`. |

```http
POST /api/documents
Content-Type: multipart/form-data

file=1950_07_002.pdf
model=google/gemini-3.8-flash
```

**Response example**

```json
{
  "document_id": "893f5cf1d2e84fe2955d3f6d0c57203e",
  "run_id": "3471e7711f8c49ebb333929123c4c061",
  "status": "pending",
  "file_type": "pdf",
  "page_count": 4,
  "status_url": "/api/runs/3471e7711f8c49ebb333929123c4c061",
  "events_url": "/api/runs/3471e7711f8c49ebb333929123c4c061/events",
  "queue": { "position": 3, "ahead": 2, "workers": 1, "estimated_wait_seconds": 300 }
}
```

`status` is `pending` or `running`, depending on whether the job has already started. Runs start in the order they were uploaded, `JOB_WORKERS` at a time. `queue` says where a `pending` run stands: `ahead` is the number of unfinished runs uploaded before it, `position` is `ahead + 1`, and `estimated_wait_seconds` is a rough wait from the average time of the last 10 runs that did not fail (`RUN_SECONDS_ESTIMATE`, default 150, until a run has finished). It is `null` once the run has started.

**Validation rules**

- The file type is decided from the first bytes of the content (PDF, PNG, JPEG). The file name and the `Content-Type` header are ignored.
- The file may be at most `MAX_UPLOAD_MB` megabytes (default 25). A request whose `Content-Length` is clearly over the limit is refused before the body is read.
- The document must open and may have at most `MAX_UPLOAD_PAGES` pages (default 5).
- After OCR, a text that does not look like Jawi (too few Arabic-script letters, mostly Latin letters, a TrOCR reading with mean confidence below `MIN_OCR_MEAN_CONFIDENCE`, or too few words in the Method B dictionary; `input_check.py`) skips every agent stage, so no OpenRouter credit is spent. The run ends `failed` with `error` "The page does not look like Jawi text, so the AI stages were skipped to save cost. Reason: ..." (or, when the TrOCR confidence check stopped it, "The OCR model could not read this page with confidence, so the AI stages were skipped to save cost. Reason: ...", since that also stops real Jawi the model cannot read, such as a low-resolution scan), and `stages.ocr.jawi_check` holds the measured values and limits.
- The model and key checks are the same as for `/api/pipeline/run`, and they run before anything is stored.
- The OCR provider is chosen on the server: `OCR_PROVIDER` when set, otherwise `trocr` when `OCR_MODEL_PATH` is set, otherwise `tesseract`. The client cannot choose it. `ocr_provider` in the run record names the provider used.

**Errors**

| Status | When |
| --- | --- |
| `400` | The content is not a PDF, PNG or JPEG, or the model is not on the allowlist. |
| `413` | The file is larger than `MAX_UPLOAD_MB`, or the document has more than `MAX_UPLOAD_PAGES` pages. |
| `503` busy | `MAX_QUEUED_RUNS` runs (default 10) are already waiting or running: `"The system is busy: N documents are waiting. Try again in a few minutes."`, with `Retry-After: 300`. |
| `422` | The file has an accepted type but cannot be opened (damaged or password-protected PDF, damaged image), or the `file` field is missing. |
| `503` | Live LLM calls are not available (same rule as `/api/pipeline/run`), `OCR_PROVIDER` names an unknown provider, or the `trocr` provider is chosen but its model folder or line detector file is missing, or its weights or detector image size differ from the evaluated models in `ocr_training/evaluated_models.json` (the message names the difference) while `OCR_ALLOW_UNEVALUATED_MODEL` is not `true`. |

Nothing is stored when the request is rejected.

### List Runs (implemented prototype)

| Item | Detail |
| --- | --- |
| Method | `GET` |
| Route | `/api/runs?limit=20` (1 to 100, default 20) |
| Purpose | The newest upload runs first, as short summaries for the "Dokumen terdahulu" list: runs in memory plus every saved `runs/{run_id}/run.json`. A record that cannot be read is skipped and logged. No outputs are returned; open a run with `GET /api/runs/{run_id}` or replay it with its events route. |
| Success status | `200 OK` |

**Response example**

```json
{
  "runs": [
    {
      "run_id": "0f3c...",
      "file_name": "1950_07_005.pdf",
      "page_count": 1,
      "status": "needs_review",
      "created_at": "2026-12-14T04:02:11+00:00",
      "finished_at": "2026-12-14T04:03:40+00:00",
      "review": { "decision": "approved", "reviewer": "Aminah", "created_at": "2026-12-14T04:10:00+00:00" }
    }
  ]
}
```

**Errors:** `400` when `limit` is outside 1 to 100, `422` when it is not a whole number.

### Get Run (implemented prototype)

| Item | Detail |
| --- | --- |
| Method | `GET` |
| Route | `/api/runs/{run_id}` |
| Purpose | Status, stage statuses and outputs of one run. |
| Success status | `200 OK` |

**Response example** (shortened)

```json
{
  "run_id": "3471e7711f8c49ebb333929123c4c061",
  "document_id": "893f5cf1d2e84fe2955d3f6d0c57203e",
  "file_name": "1950_07_002.pdf",
  "file_type": "pdf",
  "page_count": 4,
  "status": "needs_review",
  "created_at": "2026-10-12T03:15:02+00:00",
  "started_at": "2026-10-12T03:15:02+00:00",
  "finished_at": "2026-10-12T03:15:41+00:00",
  "model": "google/gemini-3.8-flash",
  "mode": "live",
  "ocr_provider": "tesseract",
  "stages": {
    "render": {"status": "completed", "duration": 1.9, "error": null, "attempts": 1, "pages": 4, "dpi": 300},
    "ocr": {"status": "completed", "duration": 21.4, "error": null, "provider": "tesseract", "pages": 4, "failed_pages": [], "mean_confidence": 0.61, "low_confidence_lines": 0, "render_dpi": 300, "device": null},
    "romanisation": {"status": "completed", "duration": 2.2, "method_a": {}, "method_b": {}},
    "agreement_gate": {"status": "flagged", "gate_status": "flagged", "agreement": 0.71, "threshold": 0.80, "reason": "..."},
    "translation": {"status": "completed", "duration": 6.3, "error": null, "attempts": 1},
    "summary": {"status": "completed", "duration": 2.8, "error": null, "attempts": 1},
    "knowledge": {"status": "completed", "duration": 3.1, "error": null, "attempts": 1}
  },
  "incomplete_stages": [],
  "needs_human_review": true,
  "output_checks": {"translation": {"status": "passed", "flags": [], "metrics": {}}, "summary": {"status": "passed", "flags": [], "metrics": {}}, "grounding": {"status": "passed", "flags": [], "metrics": {}}, "flag_count": 0, "needs_review": false},
  "provenance": {"model": "google/gemini-3.8-flash", "mode": "live", "temperature": {"translation": 0.0, "summary": 0.0, "knowledge": 0.0, "knowledge_repair": 0.0}, "git_commit": "4667120...", "git_dirty": false, "prompt_sha256": {"translation": "05d2...", "summary": "ca18...", "knowledge": "0127...", "knowledge_repair": "5498..."}},
  "error": null,
  "outputs": {
    "ocr_text": "...",
    "ocr_mean_confidence": 0.61,
    "ocr_pages": [
      {
        "page": 1,
        "status": "completed",
        "error": null,
        "duration": 5.2,
        "mean_confidence": 0.63,
        "lines": [{"text": "...", "box": [112, 80, 1490, 52], "confidence": 0.66, "order": null, "low_confidence": null}]
      }
    ],
    "romanisation": {"text": "...", "method_a": {}, "method_b": {}, "agreement_gate": {}, "needs_human_review": true},
    "translation": "...",
    "summary": "...",
    "knowledge": {"people": [], "places": [], "dates": [], "organizations": [], "themes": [], "key_claims": [], "evidence": []}
  }
}
```

**Run status**

| `status` | Meaning |
| --- | --- |
| `pending` | Stored and waiting for a free worker. |
| `running` | Stages are being processed. |
| `completed` | Every stage completed, the agreement gate passed and no output check fired. |
| `needs_review` | The run finished, but at least one stage was incomplete, the agreement gate did not pass, or an output check flagged the translation or summary. `incomplete_stages` lists the incomplete stages and `output_checks` the flags. |
| `failed` | No OCR text was produced, so the agent stages were skipped. Also used when an unexpected error stopped the run, or the server restarted before the run finished. `error` explains why. |

**Stage status** (`stages.<name>.status`)

| Value | Meaning |
| --- | --- |
| `pending`, `running` | Not started yet, or in progress. |
| `completed` | The stage produced its output. |
| `incomplete` | The stage failed and the Runtime Fault Handler passed the last valid output through. |
| `flagged` | Agreement gate only: methods A and B agree below the threshold. |
| `skipped` | The stage did not run. `reason` says why. |

The stages are always `render`, `ocr`, `romanisation`, `agreement_gate`, `translation`, `summary` and `knowledge`. `incomplete_stages` uses the same names, except that romanisation is reported per method (`romanisation_method_a`, `romanisation_method_b`), as on the text endpoint.

The response also has `queue`, as on the upload response: where a `pending` run stands, `null` once it has started. It is added by the route and is not part of the stored record.

In `ocr_pages`, `box` is `[left, top, width, height]` in pixels of the page image, and `confidence` is between 0 and 1. Both are `null` when the provider cannot supply them (the fixture provider). `order` is the 1-based reading-order position of the line among the detected boxes, and `low_confidence` is true when `confidence` is below `OCR_CONFIDENCE_THRESHOLD`. Only the `trocr` provider fills these two; the others return `null`. The threshold is not calibrated yet, so `low_confidence` does not change the run status. `stages.ocr.low_confidence_lines` counts the flagged lines. `stages.ocr.device` is the device TrOCR ran on (`"cuda"` or `"cpu"`, `null` for other providers), so page timings can be read with the hardware; the OCR `agent_done` event carries it too. Each page has its own time limit, `OCR_PAGE_TIMEOUT_SECONDS` (default 600); a page over it is marked failed and the other pages still count. `stages.ocr.render_dpi` is the DPI the pages were rendered at for OCR (the same as `stages.render.dpi`: 400 for `trocr` and 300 for other providers unless `PDF_RENDER_DPI` is set, `null` for an image upload). `outputs` is filled in as the stages finish, so a running run has only some of its keys.

**Errors:** `404` when the run does not exist.

### Stream Run Events (implemented prototype)

| Item | Detail |
| --- | --- |
| Method | `GET` |
| Route | `/api/runs/{run_id}/events` |
| Purpose | Server-Sent Events for one run. Replays every event from the start, then follows the run until it finishes. |
| Success status | `200 OK` (`text/event-stream`) |

A client may connect at any time, including after the run has finished, and always receives the full sequence. The event shapes are the ones used by `/api/pipeline/run`, with these additions:

| Event `type` | Difference from the text endpoint |
| --- | --- |
| `agent_start`, `agent_done` | `agent` may also be `render` or `ocr`. For `render`, `result` is `{"pages", "dpi"}`. For `ocr`, `result` is the article OCR text, and the event also has `provider`, `mean_confidence` and a `pages` list of `{page, status, lines, mean_confidence}`. |
| `agent_skipped` | Also sent for `ocr` when no page was rendered, and for the four agents when there is no OCR text. |
| `pipeline_done` | Also has `run_id`, `status` (the final run status) and `error`. It is always the last event. `output_checks` and `provenance` are `{}` when the agent stages were skipped. |

Events arrive in stage order: `render`, `ocr`, `orchestrator_decision`, then the agent events as on the text endpoint. A comment line (`: keep-alive`) is sent every 15 seconds while a stage is still working. While the run waits in the queue, a `queue_status` event (`{"type": "queue_status", "position", "ahead", "workers", "estimated_wait_seconds"}`) is sent at once and then every 15 seconds instead of the comment. It is not stored with the run, so a client that falls back to polling must not count it in `after`.

**Errors:** `404` when the run does not exist.

### Poll Run Events (implemented prototype)

| Item | Detail |
| --- | --- |
| Method | `GET` |
| Route | `/api/runs/{run_id}/events/poll?after=0&wait=10` |
| Purpose | The same events as `/api/runs/{run_id}/events`, as plain JSON, for a connection that cannot carry Server-Sent Events (a Cloudflare quick tunnel). |
| Success status | `200 OK` |

`after` is how many events the client already has. The call waits up to `wait` seconds (0 to 25, default 10) for a new event, then answers:

```json
{ "events": [ { "type": "agent_start", "agent": "render" } ], "next": 1, "finished": false, "queue": null }
```

The client calls again with `after` set to `next` until `finished` is true; the last event is then `pipeline_done`. `queue` is the run's place while it is `pending` (as on `GET /api/runs/{run_id}`) and `null` after. The frontend uses this route when `/api/config` says `live_events: false`, and also when the event stream breaks off before `pipeline_done` (it carries on from the events it already has). Its first call uses `wait=0`, so a waiting run shows its place at once. A dropped connection, a `502`, `503` or `504`, a Cloudflare `520` to `530` error page, or an answer that is not JSON is retried for about 3 minutes (2, 4, 6, 8 s, then every 10 s) while the page says it is reconnecting; the run keeps going on the server meanwhile.

**Errors:** `400` when `after` is negative; `404` when the run does not exist.

### Report Client Error (implemented prototype)

| Item | Detail |
| --- | --- |
| Method | `POST` |
| Route | `/api/client-errors` |
| Purpose | The page sends an error that happened on the reader's device: a script error, a failed promise, or an error message the page showed. The server writes it to its console and, with `UAT_LOG=true`, to the task log as `client_error`, so a problem in the unsupervised UAT can be traced. At most 20 reports per page load; no page text, user agent or IP address is kept. Behind the access gate like every other route. |
| Request | `{"message": "...", "where": "shown"}`: `message` 1 to 500 characters, `where` up to 200 (`shown`, `promise` or `file:line`) |
| Success status | `204 No Content` |

**Errors:** `401` without a session when the access gate is on; `422` for an empty or too long message.

### Get Run Page Image (implemented prototype)

| Item | Detail |
| --- | --- |
| Method | `GET` |
| Route | `/api/runs/{run_id}/pages/{page_number}` |
| Purpose | One page of the run's upload, numbered from 1, so the reader view can show the original scan beside the text. By default a smaller JPEG copy (at most 1600 px wide, quality 82), kept as `documents/{document_id}/preview/page_NNNN.jpg` when the page is rendered (or made on the first request if that save failed); a 400 DPI PNG is several megabytes, which loaded slowly through the UAT tunnel (17 Dec 2026). With `?full=true`, the page image the OCR read: since 18 Dec 2026 it is no longer kept, so it is rendered again from the stored original at the run's DPI (`stages.render.dpi`), which gives the same image; runs from before that date still have `documents/{document_id}/pages/page_NNNN.png`, which is sent as it is. The page links to it as "open full size". If the JPEG copy cannot be made, the PNG is sent instead. |
| Query | `full` (optional, default `false`) |
| Success status | `200 OK` (`image/jpeg`, or `image/png` with `full=true`; `Cache-Control: private, max-age=3600`, `X-Content-Type-Options: nosniff`) |

The frontend requests page 1 when the `render` stage's `agent_done` event arrives (its `result.pages` gives the page count) and offers one button per page for longer articles. Once page 1 is shown it fetches the other pages one after another into the browser cache, so a page button shows its page at once, and while a page is still loading the old one is dimmed with "Memuatkan halaman..." (18 Dec 2026). The server keeps recent JPEG copies in memory (`job_runner.PreviewCache`, 64 MB, oldest dropped first), filled when the page is rendered, so with Supabase as the store a page is not downloaded from the bucket again for every reader.

**Errors:** `404` when the run does not exist, when `page_number` is below 1 or above `stages.render.pages` (also when rendering failed), or when the original upload is missing. `422` when `page_number` is not a whole number. `503` when Supabase cannot be reached.

### Submit Run Review (implemented prototype)

| Item | Detail |
| --- | --- |
| Method | `POST` |
| Route | `/api/runs/{run_id}/reviews` |
| Purpose | A librarian records a decision on a finished run after checking it against the page image: `approved`, `corrected` (with corrected Rumi, translation or summary) or `rejected`. The AI outputs, the original OCR text and the run status are never changed. The review is appended to the run's `reviews` list (the last one counts) and saved once as `runs/{run_id}/reviews/review_NNNN.json`, which cannot be overwritten. The export uses the latest correction and names the reviewer. |
| Success status | `201 CREATED` |

**Request example**

```json
{
  "decision": "corrected",
  "reviewer": "Aminah",
  "note": "Nama tempat dibetulkan.",
  "corrections": { "translation": "Terjemahan yang dibetulkan." }
}
```

**Response example**

```json
{
  "number": 1,
  "decision": "corrected",
  "reviewer": "Aminah",
  "note": "Nama tempat dibetulkan.",
  "corrections": { "translation": "Terjemahan yang dibetulkan." },
  "created_at": "2026-12-14T04:10:00+00:00",
  "run_status_at_review": "needs_review"
}
```

**Validation rules:** `decision` is one of `approved`, `corrected`, `rejected`. `reviewer` is 1 to 100 characters after trimming; `note` at most 2000. `corrections` may only hold `romanisation`, `translation` and `summary` (the Jawi OCR text cannot be corrected). A field sent back exactly as the AI wrote it, or blank, is not counted, and a `corrected` review must change at least one output. `approved` and `rejected` carry no corrections.

**Errors:** `400` (blank reviewer, correction that changes nothing, corrections on approve or reject), `404` (unknown run), `409` (run still pending or running), `422` (unknown decision or field, text too long).

### Export Run (implemented prototype)

| Item | Detail |
| --- | --- |
| Method | `GET` |
| Route | `/api/runs/{run_id}/export?format=docx` or `?format=txt` (default `docx`) |
| Purpose | Download a finished upload run as a file a librarian can keep: header (file name, run id, date in Malaysian time, status in Malay, model), the AI-assisted warning, then 1. Jawi OCR text exactly as stored, 2. Rumi (words kept in Jawi between ⟦ ⟧ are highlighted in Word), 3. translation, 4. summary, 5. knowledge. Markdown marks from the LLM become bold and italic in Word and are removed in the text file. Built from the saved run record by `run_export.py`; nothing is re-run and the record is not changed. A stage with no output says "(Tiada hasil untuk peringkat ini.)" instead of being left out. |
| Success status | `200 OK` with `Content-Disposition: attachment; filename="qalam_<file name>_<first 8 characters of run id>.<format>"` |

The reader view's "Simpan hasil" card links to both formats and has a "Cetak / Simpan PDF" button that prints only the results (browser print, which also shapes the Jawi correctly). Pasted-text runs have no run id, so only the print button is offered for them.

**Errors:** `400` for another format, `404` when the run does not exist, `409` while the run is still pending or running. A failed run can be exported, so its partial output is not lost.

### Run Individual Agent

| Item | Detail |
| --- | --- |
| Method | `POST` |
| Route | `/ocr-results/{ocr_result_id}/agents/{agent_name}` |
| Purpose | Run one agent for testing or debugging. |
| Success status | `202 ACCEPTED` or `200 OK` if completed synchronously. |

**Request example**

```json
{
  "input_text": "Source OCR Jawi text...",
  "llm_provider": "openrouter"
}
```

**Response example**

```json
{
  "agent_run_id": "44444444-4444-4444-4444-444444444444",
  "agent_name": "Romanisation Agent",
  "status": "completed",
  "confidence_score": 0.7
}
```

**Validation rules:** Agent name must be one of `romanisation`, `translation`, `summarisation`, `knowledge-extraction`.

**Errors:** `400`, `404`, `422`, `503`.

### Get Romanisation Result

| Item | Detail |
| --- | --- |
| Method | `GET` |
| Route | `/ocr-results/{ocr_result_id}/romanisation` |
| Purpose | Retrieve latest `romanisation_outputs` for an OCR result. |
| Success status | `200 OK` |

**Response example**

```json
{
  "romanised_text": "Ini contoh teks rumi...",
  "uncertain_tokens": ["perkataan?"],
  "notes": "Requires review."
}
```

**Errors:** `404`, `500`.

### Get Translation Result

| Item | Detail |
| --- | --- |
| Method | `GET` |
| Route | `/ocr-results/{ocr_result_id}/translation` |
| Purpose | Retrieve latest `translation_outputs` for an OCR result. |
| Success status | `200 OK` |

**Response example**

```json
{
  "translated_text": "Ini ialah contoh terjemahan moden...",
  "target_language": "Modern Malay",
  "uncertainty_notes": "One phrase is uncertain."
}
```

**Errors:** `404`, `500`.

### Get Summary Result

| Item | Detail |
| --- | --- |
| Method | `GET` |
| Route | `/ocr-results/{ocr_result_id}/summary` |
| Purpose | Retrieve latest `summaries` result. |
| Success status | `200 OK` |

**Response example**

```json
{
  "summary_text": "Petikan ini membincangkan isu masyarakat.",
  "key_points": ["isu masyarakat", "nasihat"]
}
```

**Errors:** `404`, `500`.

### Get Extracted Knowledge

| Item | Detail |
| --- | --- |
| Method | `GET` |
| Route | `/ocr-results/{ocr_result_id}/knowledge` |
| Purpose | Retrieve latest `extracted_knowledge` result. |
| Success status | `200 OK` |

**Response example**

```json
{
  "entities": [{"text": "Majalah Qalam", "type": "publication"}],
  "dates": [{"text": "1955", "normalized": "1955"}],
  "places": [],
  "topics": ["pendidikan", "masyarakat"],
  "relationships": [],
  "confidence_score": 0.65
}
```

**Errors:** `404`, `500`.

### Submit Validation Review

| Item | Detail |
| --- | --- |
| Method | `POST` |
| Route | `/documents/{document_id}/reviews` |
| Purpose | Submit human review into `validation_reviews`. |
| Success status | `201 CREATED` |

**Request example**

```json
{
  "review_target": "translation",
  "rating": 4,
  "correction_text": "Corrected translation text...",
  "comments": "Mostly accurate.",
  "status": "approved"
}
```

**Response example**

```json
{
  "review_id": "99999999-9999-9999-9999-999999999999",
  "status": "approved"
}
```

**Validation rules:** `review_target` must be a known output type. Rating must be 1-5 if provided.

**Errors:** `400`, `404`, `500`.

### Compare With Gold-Standard Reference

| Item | Detail |
| --- | --- |
| Method | `POST` |
| Route | `/documents/{document_id}/compare-gold-standard` |
| Purpose | Compare OCR or agent output with `gold_standard_references`. |
| Success status | `200 OK` |

**Request example**

```json
{
  "reference_type": "ocr",
  "target_id": "33333333-3333-3333-3333-333333333333"
}
```

**Response example**

```json
{
  "reference_type": "ocr",
  "metrics": {
    "character_accuracy": 0.62,
    "cer": 0.38
  },
  "status": "completed"
}
```

**Validation rules:** Gold-standard reference must exist for requested type.

**Errors:** `400`, `404`, `422`, `500`.

### Get Pipeline Status

| Item | Detail |
| --- | --- |
| Method | `GET` |
| Route | `/pipeline/{pipeline_id}/status` |
| Purpose | Get pipeline status using `agent_runs` and output tables. |
| Success status | `200 OK` |

**Response example**

```json
{
  "pipeline_id": "pipe-001",
  "status": "needs_review",
  "steps": [
    {"agent_name": "Romanisation Agent", "status": "completed"},
    {"agent_name": "Translation Agent", "status": "needs_review"},
    {"agent_name": "Summarisation Agent", "status": "pending"},
    {"agent_name": "Knowledge Extraction Agent", "status": "pending"}
  ]
}
```

**Errors:** `404`, `500`.
