# Database Schema

## Overview

**Project title:** Multi-Agent Framework for Classical Malay Understanding and Knowledge Extraction

## Implemented schema (Supabase, 4 tables, chosen 10 Dec 2026)

The developer chose four tables, each used by the running system, and (18 Dec 2026) one private Storage bucket. They are created by `supabase/schema.sql` (paste into the Supabase SQL Editor; running it again is safe and adds what is missing).

**Supabase is the only store (since 18 Dec 2026, `STORAGE_BACKEND=supabase`).** The developer decided that the UAT version keeps nothing on the laptop. `supabase_store.py` writes the tables directly and the API reads runs from them:

- `pipeline_runs.record` holds the whole run record and `pipeline_runs.events` its progress events, which is what `GET /api/runs/{id}` and the event routes serve after a restart. The other columns are filled from the same record, so the table can be queried and reported on. The row is upserted after every stage, the documents, stage and review rows when the run is created, finishes or is reviewed.
- The run record is a row, not a file, because it changes after every stage and the Storage CDN may serve an old copy of a replaced file for a while. Files in the bucket are write-once, so they are never stale.
- The bucket `qalam` (`SUPABASE_BUCKET`) holds the files under the same keys as the local folder: `documents/{id}/original.{pdf,png,jpg}`, `documents/{id}/preview/page_NNNN.jpg` (the page copy shown on screen), `runs/{id}/ocr/page_NNNN.json` and `ocr_text.txt` (the original OCR output, write-once) and `runs/{id}/reviews/review_NNNN.json`. The full page PNG that OCR reads is rendered into a temporary folder on the OCR machine and deleted after the run; `?full=true` renders it again from the original.
- The history list reads `pipeline_runs` with its `documents` and `reviews` (no manuscript text); restart recovery reads the rows still `pending` or `running`.
- Every request has a 5 s connect and 30 s read limit and three attempts (on a timeout, a lost connection, 429 or 5xx). An upload or a read that still fails answers `503` with a Malay message. A progress save that fails does not stop the run; a final save that fails is retried every 30 s and the run is served from memory meanwhile (`GET /api/health` `database.unsaved_runs`).

**Local mode (`STORAGE_BACKEND=local`, the default for tests and the CLI).** The API reads runs from `storage/`, and each run is copied to the tables in a background thread when it is created, when it finishes, and when a librarian reviews it (`supabase_sync.py`). Every copy is an upsert of the run's full state, so a copy missed because of a network error is filled in by the next one. A failed copy is logged and shown in `GET /api/health` (`database.last_error`); it never fails or slows a run. `record` and `events` stay null for these rows, so they are not opened from the history list in Supabase mode. `python scripts/supabase_check.py` proves the connection and table setup (and, in Supabase mode, the columns and a private bucket), and `--backfill` copies every saved local run.

**Security.** The backend uses the project's secret key (`SUPABASE_SECRET_KEY`, never sent to the browser, never committed). Row Level Security is on with no policies, and `anon`/`authenticated` have no grants, so the public key can read or write nothing.

**Manuscript data.** In Supabase mode the scans, the OCR text, the agent outputs and corrected text are all kept in Supabase: setting `STORAGE_BACKEND=supabase` is the explicit configuration for that. The bucket is private and has no policies, so only the backend's secret key can read it. In local mode, statuses, timings and error messages are always copied; OCR text, agent outputs and corrected text only when `ALLOW_EXTERNAL_MANUSCRIPT_API=true`; files are never copied. `documents.storage_key` is the key of the original file (in the bucket, or in the local folder).

```mermaid
erDiagram
    documents ||--o{ pipeline_runs : "is processed by"
    pipeline_runs ||--|{ stage_results : "has one per stage"
    pipeline_runs ||--o{ reviews : "is reviewed in"

    documents {
        uuid id PK
        text file_name
        text file_type "pdf, png, jpeg"
        int page_count
        text storage_key "key of the original file in the bucket"
        timestamptz created_at
    }
    pipeline_runs {
        uuid id PK
        uuid document_id FK
        text status "pending, running, completed, needs_review, failed"
        bool needs_human_review
        text_array incomplete_stages
        text error
        text model
        text mode "live or mock"
        text ocr_provider
        numeric ocr_mean_confidence
        text ocr_text "original OCR output, never changed"
        text romanisation
        text translation
        text summary
        jsonb knowledge
        jsonb output_checks
        jsonb provenance
        timestamptz created_at
        timestamptz started_at
        timestamptz finished_at
        jsonb record "whole run record (Supabase mode)"
        jsonb events "progress events (Supabase mode)"
    }
    stage_results {
        uuid run_id PK,FK
        text stage PK "render, ocr, romanisation, agreement_gate, translation, summary, knowledge"
        int stage_order
        text status "pending, running, completed, incomplete, flagged, skipped"
        numeric duration_seconds
        text error "error message or skip reason"
        int attempts
        jsonb details "e.g. gate agreement and threshold"
    }
    reviews {
        uuid run_id PK,FK
        int review_number PK
        text decision "approved, corrected, rejected"
        text reviewer
        text note
        jsonb corrections "corrected text; AI text in pipeline_runs is kept"
        text_array corrected_outputs
        text run_status_at_review
        timestamptz created_at
    }
```

| Table | One row per | Written when | Key |
| --- | --- | --- | --- |
| `documents` | uploaded file | run created | `id` (the upload's document id) |
| `pipeline_runs` | pipeline run of a document | run created, finished, reviewed | `id` (the run id) |
| `stage_results` | stage of a run (7 per run) | run created and finished | (`run_id`, `stage`) |
| `reviews` | librarian decision | review submitted | (`run_id`, `review_number`) |

Why the run's outputs are columns of `pipeline_runs` and not separate tables: each run has exactly one romanisation, translation, summary and knowledge result, so separate one-to-one tables would only add joins. Why `stage_results` is its own table: it satisfies "store agent run status and error messages for every pipeline run" per stage, and lets the thesis query, for example, how often the agreement gate flagged (`select status, count(*) from stage_results where stage = 'agreement_gate' group by status`).

### Change from the earlier 11-table plan

The plan below (written before implementation) had 11 tables. It is kept for reference and is not built. `manuscript_files` became `documents`; `ocr_results`, `agent_runs` and the four per-output tables became `pipeline_runs` plus `stage_results`; `validation_reviews` became `reviews`. Not built: `users` (no login in the prototype; the reviewer types a name), `gold_standard_references` (gold data stays in the gitignored `data/gold/` files used by the offline evaluation scripts) and `system_logs` (errors are kept per stage in `stage_results.error` and in the Python log).

## Earlier plan (not built)

## Mermaid ERD

```mermaid
erDiagram
    users ||--o{ manuscript_files : uploads
    manuscript_files ||--o{ ocr_results : has
    manuscript_files ||--o{ gold_standard_references : has
    ocr_results ||--o{ agent_runs : starts
    agent_runs ||--o| romanisation_outputs : produces
    agent_runs ||--o| translation_outputs : produces
    agent_runs ||--o| summaries : produces
    agent_runs ||--o| extracted_knowledge : produces
    manuscript_files ||--o{ validation_reviews : reviewed
    users ||--o{ validation_reviews : submits
    manuscript_files ||--o{ system_logs : logs
```

## Common Status Values

| Status | Meaning |
| --- | --- |
| `pending` | Created but not started. |
| `running` | Currently processing. |
| `completed` | Finished successfully. |
| `needs_review` | Output requires human validation. |
| `failed` | Processing failed. |
| `failed_external_api` | External provider unavailable or failed. |

## users

**Purpose:** Stores prototype users such as student, supervisor, or reviewer.

| Field | Type | Key | Constraints |
| --- | --- | --- | --- |
| id | uuid | PK | Default generated UUID. |
| email | text | Unique | Required. |
| full_name | text |  | Required. |
| role | text |  | Values: `student`, `supervisor`, `reviewer`, `admin`. |
| created_at | timestamptz |  | Default now. |

**Sample record**

```json
{
  "id": "11111111-1111-1111-1111-111111111111",
  "email": "reviewer@example.com",
  "full_name": "FYP Reviewer",
  "role": "reviewer",
  "created_at": "2026-05-25T10:00:00Z"
}
```

## manuscript_files

**Purpose:** Stores uploaded manuscript/document metadata.

| Field | Type | Key | Constraints |
| --- | --- | --- | --- |
| id | uuid | PK | Default generated UUID. |
| user_id | uuid | FK | References `users.id`. |
| title | text |  | Required. |
| source_collection | text |  | Example: `Majalah Qalam`. |
| year | integer |  | Nullable, expected 1950-1969 for project scope. |
| file_name | text |  | Required. |
| file_type | text |  | Values: `pdf`, `image`. |
| storage_path | text |  | Required. |
| status | text |  | Common status value. |
| created_at | timestamptz |  | Default now. |

**Sample record**

```json
{
  "id": "22222222-2222-2222-2222-222222222222",
  "user_id": "11111111-1111-1111-1111-111111111111",
  "title": "Majalah Qalam sample excerpt",
  "source_collection": "Majalah Qalam",
  "year": 1955,
  "file_name": "qalam_sample.pdf",
  "file_type": "pdf",
  "storage_path": "manuscripts/qalam_sample.pdf",
  "status": "pending",
  "created_at": "2026-05-25T10:05:00Z"
}
```

## ocr_results

**Purpose:** Stores OCR output, confidence, accuracy, and CER.

| Field | Type | Key | Constraints |
| --- | --- | --- | --- |
| id | uuid | PK | Default generated UUID. |
| manuscript_file_id | uuid | FK | References `manuscript_files.id`. |
| provider | text |  | Example: `fine_tuned`, `tesseract`, `vlm`. |
| original_ocr_text | text |  | Required, never silently overwritten. |
| confidence_score | numeric |  | Nullable, range 0-1 if available. |
| character_accuracy | numeric |  | Nullable, range 0-1. |
| cer | numeric |  | Nullable, range 0-1 or higher for severe errors. |
| status | text |  | Common status value. |
| metadata | jsonb |  | Preprocessing/model information. |
| created_at | timestamptz |  | Default now. |

**Sample record**

```json
{
  "id": "33333333-3333-3333-3333-333333333333",
  "manuscript_file_id": "22222222-2222-2222-2222-222222222222",
  "provider": "fine_tuned",
  "original_ocr_text": "نمونه جاوي...",
  "confidence_score": 0.67,
  "character_accuracy": 0.62,
  "cer": 0.38,
  "status": "completed",
  "metadata": {"model_version": "jawi-ocr-fyp-v1"},
  "created_at": "2026-05-25T10:08:00Z"
}
```

## agent_runs

**Purpose:** Tracks each agent execution.

| Field | Type | Key | Constraints |
| --- | --- | --- | --- |
| id | uuid | PK | Default generated UUID. |
| ocr_result_id | uuid | FK | References `ocr_results.id`. |
| agent_name | text |  | Required. |
| input_text | text |  | Required. |
| output_text | text |  | Nullable for JSON-only output. |
| status | text |  | Common status value. |
| confidence_score | numeric |  | Nullable, range 0-1 if available. |
| error_message | text |  | Nullable. |
| retry_count | integer |  | Default 0. |
| model | text |  | Nullable. OpenRouter model id for LLM stages (`provenance.model`). |
| temperature | numeric |  | Nullable. Sampling temperature of the call (0 for every LLM stage). |
| prompt_sha256 | text |  | Nullable. SHA-256 of the agent's prompt template (`provenance.prompt_sha256`). |
| git_commit | text |  | Nullable. Code version that produced the output (`provenance.git_commit`). |
| output_flags | jsonb |  | Default `[]`. Output-check flags for this stage (`output_checks.<stage>.flags`); any flag sets the status to `needs_review`. |
| created_at | timestamptz |  | Default now. |
| completed_at | timestamptz |  | Nullable. |

**Sample record**

```json
{
  "id": "44444444-4444-4444-4444-444444444444",
  "ocr_result_id": "33333333-3333-3333-3333-333333333333",
  "agent_name": "Romanisation Agent",
  "input_text": "Original OCR Jawi text...",
  "output_text": "Romanised text...",
  "status": "completed",
  "confidence_score": 0.7,
  "error_message": null,
  "retry_count": 0
}
```

## romanisation_outputs

**Purpose:** Stores romanised Malay output.

| Field | Type | Key | Constraints |
| --- | --- | --- | --- |
| id | uuid | PK | Default generated UUID. |
| agent_run_id | uuid | FK | References `agent_runs.id`. |
| romanised_text | text |  | Required. Method A (neural) output, or the fallback passed to Translation. |
| method_b_text | text |  | Nullable. Method B (dictionary) output; unknown words appear as `⟦jawi⟧`. |
| uncertain_tokens | jsonb |  | Nullable list. Method B ambiguous/unknown word log (jawi, status, rule, candidates). |
| agreement_score | numeric |  | Nullable. Inter-Method Agreement Gate score, 0-1. Null when the gate was skipped. |
| agreement_status | text |  | `passed`, `flagged`, or `skipped`. |
| notes | text |  | Nullable. |
| created_at | timestamptz |  | Default now. |

**Sample record**

```json
{
  "id": "55555555-5555-5555-5555-555555555555",
  "agent_run_id": "44444444-4444-4444-4444-444444444444",
  "romanised_text": "Ini contoh teks rumi...",
  "uncertain_tokens": ["perkataan?"],
  "notes": "Some words require review."
}
```

## translation_outputs

**Purpose:** Stores modern Malay translation.

| Field | Type | Key | Constraints |
| --- | --- | --- | --- |
| id | uuid | PK | Default generated UUID. |
| agent_run_id | uuid | FK | References `agent_runs.id`. |
| translated_text | text |  | Required. |
| source_language | text |  | Default `Classical Malay/Jawi`. |
| target_language | text |  | Default `Modern Malay`. |
| uncertainty_notes | text |  | Nullable. |
| created_at | timestamptz |  | Default now. |

**Sample record**

```json
{
  "id": "66666666-6666-6666-6666-666666666666",
  "agent_run_id": "44444444-4444-4444-4444-444444444444",
  "translated_text": "Ini ialah contoh terjemahan moden...",
  "source_language": "Classical Malay/Jawi",
  "target_language": "Modern Malay",
  "uncertainty_notes": "One sentence is uncertain due to OCR noise."
}
```

## summaries

**Purpose:** Stores document summaries.

| Field | Type | Key | Constraints |
| --- | --- | --- | --- |
| id | uuid | PK | Default generated UUID. |
| agent_run_id | uuid | FK | References `agent_runs.id`. |
| summary_text | text |  | Required. |
| key_points | jsonb |  | Nullable list. |
| created_at | timestamptz |  | Default now. |

**Sample record**

```json
{
  "id": "77777777-7777-7777-7777-777777777777",
  "agent_run_id": "44444444-4444-4444-4444-444444444444",
  "summary_text": "Petikan ini membincangkan isu masyarakat.",
  "key_points": ["isu masyarakat", "nasihat", "konteks sejarah"]
}
```

## extracted_knowledge

**Purpose:** Stores structured knowledge extraction output.

| Field | Type | Key | Constraints |
| --- | --- | --- | --- |
| id | uuid | PK | Default generated UUID. |
| agent_run_id | uuid | FK | References `agent_runs.id`. |
| entities | jsonb |  | Default empty list. |
| dates | jsonb |  | Default empty list. |
| places | jsonb |  | Default empty list. |
| topics | jsonb |  | Default empty list. |
| relationships | jsonb |  | Default empty list. |
| confidence_score | numeric |  | Nullable, range 0-1. |
| created_at | timestamptz |  | Default now. |

**Sample record**

```json
{
  "id": "88888888-8888-8888-8888-888888888888",
  "agent_run_id": "44444444-4444-4444-4444-444444444444",
  "entities": [{"text": "Majalah Qalam", "type": "publication"}],
  "dates": [{"text": "1955", "normalized": "1955"}],
  "places": [],
  "topics": ["pendidikan", "masyarakat"],
  "relationships": [],
  "confidence_score": 0.65
}
```

## validation_reviews

**Purpose:** Stores human validation and corrections.

| Field | Type | Key | Constraints |
| --- | --- | --- | --- |
| id | uuid | PK | Default generated UUID. |
| manuscript_file_id | uuid | FK | References `manuscript_files.id`. |
| reviewer_id | uuid | FK | References `users.id`. |
| review_target | text |  | Example: `ocr`, `romanisation`, `translation`, `summary`, `knowledge`. |
| rating | integer |  | Nullable, suggested 1-5. |
| correction_text | text |  | Nullable. |
| comments | text |  | Nullable. |
| status | text |  | Values: `approved`, `needs_revision`, `rejected`. |
| created_at | timestamptz |  | Default now. |

**Sample record**

```json
{
  "id": "99999999-9999-9999-9999-999999999999",
  "manuscript_file_id": "22222222-2222-2222-2222-222222222222",
  "reviewer_id": "11111111-1111-1111-1111-111111111111",
  "review_target": "translation",
  "rating": 4,
  "correction_text": "Corrected translation text...",
  "comments": "Mostly accurate, one phrase corrected.",
  "status": "approved"
}
```

## gold_standard_references

**Purpose:** Stores manually verified references used for evaluation.

| Field | Type | Key | Constraints |
| --- | --- | --- | --- |
| id | uuid | PK | Default generated UUID. |
| manuscript_file_id | uuid | FK | References `manuscript_files.id`. |
| reference_type | text |  | `ocr`, `romanisation`, `translation`, `summary`, `knowledge`. |
| reference_text | text |  | Nullable for JSON-only references. |
| reference_json | jsonb |  | Nullable. |
| prepared_by | text |  | Nullable. |
| approved_by | text |  | Nullable. |
| created_at | timestamptz |  | Default now. |

**Sample record**

```json
{
  "id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
  "manuscript_file_id": "22222222-2222-2222-2222-222222222222",
  "reference_type": "ocr",
  "reference_text": "Manual Jawi transcription...",
  "reference_json": null,
  "prepared_by": "Student",
  "approved_by": "Supervisor"
}
```

## system_logs

**Purpose:** Stores audit and debugging logs.

| Field | Type | Key | Constraints |
| --- | --- | --- | --- |
| id | uuid | PK | Default generated UUID. |
| manuscript_file_id | uuid | FK | Nullable, references `manuscript_files.id`. |
| event_type | text |  | Required. |
| message | text |  | Required. |
| details | jsonb |  | Nullable. |
| severity | text |  | Values: `info`, `warning`, `error`. |
| created_at | timestamptz |  | Default now. |

**Sample record**

```json
{
  "id": "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
  "manuscript_file_id": "22222222-2222-2222-2222-222222222222",
  "event_type": "agent_retry",
  "message": "Knowledge Extraction Agent returned invalid JSON; retry started.",
  "details": {"agent_name": "Knowledge Extraction Agent", "retry_count": 1},
  "severity": "warning"
}
```
