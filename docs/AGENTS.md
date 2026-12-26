# AI Coding Agent Instructions

## Project Summary

**Project title:** Multi-Agent Framework for Classical Malay Understanding and Knowledge Extraction

This project is a Final Year Project prototype for selected Majalah Qalam Classical Malay Jawi documents. The system improves OCR using manually prepared ground-truth data, benchmarks OCR quality, and runs a multi-agent pipeline for romanisation, modern Malay translation, summarisation, and structured knowledge extraction.

## Required Reading Order Before Coding

1. `docs/README.md`
2. `docs/PRD.md`
3. `docs/SAD.md`
4. `docs/API_SPEC.md`
5. `docs/DATABASE_SCHEMA.md`
6. `docs/QATD.md`

## Coding Standards

- Keep code simple and suitable for FYP demonstration.
- Prefer readable Python and TypeScript/JavaScript over complex abstractions.
- Use clear function names and small modules.
- Validate external inputs at API boundaries.
- Store structured outputs as JSON where appropriate.
- Add concise comments only when the logic is not obvious.
- Preserve existing user data and do not silently overwrite outputs.

## Folder Structure

```text
backend/       # FastAPI services, OCR pipeline, agent orchestration
frontend/      # React user interface
notebooks/     # OCR training and experiments
data/          # Local development samples and generated outputs
tests/         # Unit and integration tests
docs/          # Documentation
```

## Allowed Tech Stack

- Frontend: React.
- Backend: Python and FastAPI.
- OCR training and experiments: Python, Google Colab, PyTorch, OpenCV, PyMuPDF.
- Agent framework: LangChain.
- LLM access: OpenRouter or explicitly configured LLM APIs.
- Romanisation Method A: HuggingFace `transformers` running `mesolitica/jawi-nanot5-small-malaysian-cased` locally.
- Offline evaluation metrics: `sacrebleu` (BLEU/chrF), `rouge-score` (ROUGE).
- Database and storage: Supabase.
- Deployment: local prototype first, optional Docker later.

## Current Implementation Status

The stack above is the target. This is what exists in the repo today. Keep this section consistent with "Current Progress" and "Dataset" in `CLAUDE.md`.

- Dataset: issues 1950_11, 1950_12 and 1951_01 have human-corrected ground truth. Issues 1950_07, 1950_09 and 1950_10 are uncorrected and are excluded unless corrected text arrives.
- Dataset split: by article into train, validation and test, not by issue. Dataset v1.0 has 4,180 lines from 77 pages (3,173 train, 366 validation, 641 test); dataset v2 has 6,259 lines from 112 pages (5,054 train, 564 validation, 641 test); locked test articles are in `ocr_training/splits/test_articles.json`.
- TrOCR: training code is in `ocr_training/` (Colab notebooks and local training scripts; weights stay local under `models/` and on Drive). On the 641 held-out test lines (13 pages): Tesseract 64.3% CER on hand-cut lines, the Jawi-OCR-Qwen-v2 VLM 6.92% on the same crops (11.07% before its modern Jawi code points are mapped to the label convention, `ocr_training/notebooks/vlm_baseline_colab.ipynb`), TrOCR v2 3.08% on hand-drawn boxes, and the full system (TrOCR v2 + YOLO v2 200 epochs, imgsz 1280) 8.68% matched-line CER, within the RO2 target of 10%. Results table in `ocr_training/README.md`; `models/trocr_v2` and `models/yolo/qalam_lines_v2_e200.pt` are the configured models. Local CUDA training scripts are `ocr_training/train_yolo.py` and `train_trocr.py`. Inference is wired as the `trocr` provider (`ocr_trocr.py`), the default once `OCR_MODEL_PATH` is set. It reuses the training preprocessing (YOLO boxes, XY-cut reading order, eval crop) and models stay local under `models/`. Tesseract and fixture providers remain for the baseline and tests. Page-level evaluation on the locked test articles is `scripts/eval_page_cer.py`. The low-confidence threshold is uncalibrated until task 3.6.
- Downstream evaluation: design pre-registered on 5 Dec 2026. `scripts/eval_downstream.py` generates outputs once per split (C1 gold Rumi, C2 Method B of gold Jawi, C3 deployed pipeline on saved OCR), makes blind rating sheets, merges ratings and writes the report. The locked test run was generated once on 12 Dec 2026 (commit def9ab6); the translation ratings were merged once on 19 Dec 2026 (two Za'ba library raters; Dr Hasnoor did not return his sheet, so the pre-registered backup took his place, `docs/QATD.md` record of 19 Dec). Summary and entity references: 8 locked (6 test, 2 train; the planned 14 train references were cut to 2 on 19 Dec 2026, QATD amendment), and the results rest on the 6 test articles. The report was run on 26 Dec 2026: entity F1 0.615 (target 0.70) and summaries not above lead-3, both targets missed, final (`docs/QATD.md` record of 26 Dec). A live `generate` run must use the pinned `DEFAULT_MODEL`, checks with one tiny request that OpenRouter answers with exactly that model id, and stops without saving anything when any stage does not complete: an evaluation run never saves a Runtime Fault Handler fallback (7 Dec 2026).
- Agent pipeline: implemented in `pipeline_runner.py` with Method A/B romanisation, agreement gate, fault handler, concurrent summarisation and knowledge extraction, and output checks (FR06, FR07, grounding) that flag runs for review. Temperature 0 for every LLM call and per-run provenance (`llm_config.py`). Since 18 Dec 2026 an upload whose OCR text does not look like Jawi skips every agent stage and fails, so it spends no OpenRouter credit (`input_check.py`); uploads are limited to 5 pages by default.
- LangChain: used for the three LLM stages. `llm_text_runtime.py` calls OpenRouter through `langchain-openai` `ChatOpenAI`, and `pipeline_runner.build_llm_chain` expresses Translation, then Summarisation and Knowledge Extraction, as one runnable chain with `RunnableParallel`. Romanisation and the agreement gate are plain Python. LangGraph is not used.
- Frontend: a single static `frontend/index.html`, not a React app yet. It has two input modes: upload a scan (PDF, PNG or JPEG) through `POST /api/documents` and follow the run on `/api/runs/{run_id}/events`, showing rendering, OCR text and confidence, the agents and the run status; or paste Jawi text into `POST /api/pipeline/run`. It opens in a reader view for librarians (plain Malay labels, a "Status semakan" card that turns gate and output-check flags into Malay sentences, names to verify, unknown Romanisation words highlighted, AI-assisted labels on translation and summary, the original page scan from `GET /api/runs/{run_id}/pages/{n}` (a small JPEG copy, the full PNG with `?full=true`) beside the outputs, which sit in tabs (since 17 Dec 2026, so the page stays short; print shows them all), and the LLM's Markdown shown as bold and italic by `frontend/safe_markdown.js` without parsing model text as HTML, and a "Simpan hasil" card to download the run as Word or text from `GET /api/runs/{run_id}/export` or print it as PDF, and a librarian review in "Status semakan" (approve, correct or reject, `POST /api/runs/{run_id}/reviews`; the AI text is kept, and since 17 Dec 2026 a corrected tab is marked "diperbetulkan" with the changed words highlighted against the AI text by `frontend/text_diff.js`; "Ubah keputusan" adds a later review, starting from the latest corrected text), and a "Dokumen terdahulu" list of earlier uploads from `GET /api/runs` that reopens a saved run); since 24 Dec 2026, after the first UAT round, the page says for each status whether the result can be quoted, explains the marked Rumi words and asks for a review decision before saving; a "Butiran teknikal" toggle shows the technical details (model, OCR confidence, agreement and coverage, FR06/FR07 checks, timings, provenance).
- Backend: FastAPI app in `backend/main.py` with a health route, a config route, the streaming pipeline route, a document upload route, and run status, event and page image routes. Uploads are processed by a background job runner (`job_runner.py`). For the hands-on UAT, `python run_server.py --tunnel` runs it behind a Cloudflare quick tunnel with a shared session password (`ACCESS_PASSWORD`, `backend/access_gate.py`, off when unset), no reload, and polling (`GET /api/runs/{run_id}/events/poll`) instead of the event stream, which quick tunnels do not carry (`docs/UAT_TUNNEL.md`).
- Supabase: 4 tables (`documents`, `pipeline_runs`, `stage_results`, `reviews`) and a private Storage bucket `qalam` (`supabase/schema.sql`, `docs/DATABASE_SCHEMA.md`). With `STORAGE_BACKEND=supabase` (the UAT setting since 18 Dec 2026, so the final version keeps no data on the laptop) Supabase is the only store: `supabase_store.py` keeps the files (original, page JPEG copies, OCR output, reviews; write-once) in the bucket and each run record in its `pipeline_runs` row (`record`, `events` columns), and the API reads runs, history and recovery from there. OCR still runs on the laptop GPU and renders pages into a temporary folder deleted after the run; `?full=true` re-renders a page from the original. Requests have time limits and 3 attempts; failures answer 503 with a Malay message. With `STORAGE_BACKEND=local` (default, tests and CLI) uploads and run records stay under `storage/` behind the `Storage` interface (`document_storage.py`), and `supabase_sync.py` copies each run to the tables in the background (manuscript text only with `ALLOW_EXTERNAL_MANUSCRIPT_API=true`; files stay local). `scripts/supabase_check.py` checks the connection, columns and bucket, and backfills. The CLI runner writes results to local files under `output/`

## Forbidden Changes

- Do not change architecture without updating `docs/SAD.md`.
- Do not change database structure without updating `docs/DATABASE_SCHEMA.md`.
- Do not change API routes without updating `docs/API_SPEC.md`.
- Do not hardcode API keys.
- Do not upload manuscript data to external services unless explicitly configured.
- Do not silently overwrite original OCR text.
- Do not add production-scale archive features outside FYP scope unless requested.
- Do not replace simple prototype code with unnecessary framework complexity.

## Testing Rules

- Add tests for OCR output, agent output, API endpoints, and failure cases.
- Test invalid file upload, unreadable image, low OCR confidence, failed OCR extraction, invalid JSON, and failed LLM/API call.
- Mock external LLM/API calls in automated tests unless live testing is explicitly required.
- Run relevant tests before finishing a change.

## Security Rules

- Store API keys in `.env` or secret manager only.
- Never commit `.env` or secret values.
- Validate upload file type and size.
- Do not send manuscript data to external LLM/VLM services unless the configuration explicitly enables it.
- Log errors without exposing API keys or private manuscript content unnecessarily.

## Documentation Update Rules

- If architecture changes, update `docs/SAD.md`.
- If database tables, fields, or constraints change, update `docs/DATABASE_SCHEMA.md`.
- If API routes, request bodies, or response bodies change, update `docs/API_SPEC.md`.
- If test coverage or acceptance criteria change, update `docs/QATD.md`.
- If setup or deployment commands change, update `docs/DEPLOYMENT.md` and `docs/README.md`.

## Agent Workflow

```text
OCR text
  -> Jawi check (uploads only, input_check.py): too few Jawi letters, mostly Latin letters, an unsure TrOCR reading (mean confidence < 0.85) or too few dictionary words -> skip every stage below, run fails, no OpenRouter credit spent
  -> SubAgent 1 Romanisation: Method A (jawi-nanot5-small, neural) || Method B (reverse-lookup dictionary); Method B is the primary output
  -> Inter-Method Agreement Gate (>=80% character agreement, calibrated on Za'ba train + validation rows, else flag for human review)
  -> SubAgent 2 Translation (OpenRouter LLM through LangChain ChatOpenAI, default google/gemini-3.8-flash)
  -> SubAgent 3 Summarisation || SubAgent 4 Knowledge Extraction (concurrent in a RunnableParallel, both consume the translation)
  -> Output checks (flags only): FR06 translation, FR07 summary, grounding of summary numbers and names
Runtime Fault Handler wraps every stage.
```

- Model id and temperatures live in `llm_config.py` only. Every LLM call uses temperature 0. Every run result records `provenance` (model, temperatures, git commit, SHA-256 of each prompt template); keep prompts in the agents' `*_PROMPT_TEMPLATE` constants so the hashes cover them.
- The output checks (`output_checks.py`) never stop the pipeline or change an output. Any flag sets `needs_review`.

- SubAgents 2 to 4 are one LangChain runnable chain (`pipeline_runner.build_llm_chain`). Each chain step calls the Runtime Fault Handler, so retries and fallbacks are unchanged by LangChain.
- Keep `max_retries=0` on `ChatOpenAI`. The Runtime Fault Handler is the only place where an LLM call is retried.
- Do not enable LangSmith tracing (`LANGSMITH_TRACING`, `LANGCHAIN_TRACING_V2`). It would upload manuscript text outside the `ALLOW_EXTERNAL_MANUSCRIPT_API` check.

- Keep the three validation mechanisms separate and named: Inter-Method Agreement Gate (runtime), Stage Evaluation Metrics (offline), Runtime Fault Handler (runtime fault tolerance).
- Do not use LLM-as-a-judge for scoring or evaluation.
- Do not fine-tune a romanisation model; Method A is a pretrained model used as-is (only decoding settings and the ف to ڤ input rewrite are ours).
- Method B is the primary romanisation output; on the Za'ba gold set it had CER 11.6% against 25.4% for Method A on 1,301 train + validation rows (11.8% before the 7 Dec 2026 English-word filter) and was better in 41 of 43 articles (A won only the two smallest). The locked test result (4 Dec 2026, lookup before the filter) is 15.1% against 32.7% and is not rerun. The filtered Method B is measured on test once, inside the downstream test run (QATD amendment of 10 Dec 2026), and reported next to 15.1%.
- Deviations from the Academic Project 1 report are listed in `docs/DEVIATIONS.md`; add a row there when the design changes again.
- Method B never takes its Malay vocabulary from validation or test Rumi; only `data/gold/romanisation/train.jsonl` is accepted.
- Changing this workflow requires updating `docs/SAD.md` and this file.

## Strict Project Rules

- Preserve original OCR text and never overwrite it silently.
- AI outputs must include confidence/uncertainty when possible.
- Store agent run status and error messages.
- Keep the project aligned with selected Majalah Qalam samples and FYP prototype scope.
