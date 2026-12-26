# Claude Code Instructions

## Project Summary

**Project title:** Multi-Agent Framework for Classical Malay Understanding and Knowledge Extraction

Final year project building a multi-agent pipeline to process Classical Malay documents from Majalah Qalam (1950–1969) written in Jawi script. Improves OCR through manually prepared ground-truth data and TrOCR fine-tuning, then passes extracted Jawi text through specialised LLM agents for romanisation, modern Malay translation, summarisation, and structured knowledge extraction.

Keep this file consistent with `docs/AGENTS.md`.

---

## Quick Technical Reference

### Stack

- **Frontend:** React
- **Backend:** Python / FastAPI
- **OCR Model:** TrOCR (fine-tuned on Jawi ground-truth data, PyTorch / Google Colab)
- **Agent Framework:** LangChain
- **LLM for agents:** OpenRouter (configurable model, default: Gemini 3.8 Flash, `google/gemini-3.8-flash`, pinned in `llm_config.py`; Gemini 2.5 Flash was retired on 16 Oct 2026)
- **Storage:** Supabase
- **Image processing:** OpenCV, PyMuPDF

### Pipeline

1. Scanned Jawi PDF or image input
2. Pre-processing — OpenCV, PyMuPDF
3. Fine-tuned TrOCR — extracts Jawi Unicode text
4. Romanisation agent — Method A (neural, jawi-nanot5-small) and Method B (reverse-lookup dictionary) run in parallel; Method B is the primary output passed to Translation (CER 11.6% vs 25.4% for Method A on 1,301 Za'ba train + validation rows with the 7 Dec 2026 English-word filter, 11.8% before it; locked test result 15.1% vs 32.7%, from the lookup before the filter)
5. Inter-Method Agreement Gate — ≥80% character agreement to pass (calibrated on 1,301 Za'ba train + validation rows by `scripts/eval_romanisation.py`); below that, flag for human review
6. Translation agent — Classical Malay to Modern Malay (OpenRouter LLM)
7. Summarisation agent and Knowledge extraction agent — run concurrently on the translation
8. Supabase storage
9. React frontend display

Runtime Fault Handler wraps every stage: on exception/timeout/empty output it logs, passes through the last valid output, and flags the stage incomplete.

### Dataset

- **Source:** Majalah Qalam scanned PDFs and existing romanised PDFs
- **Ground truth columns:** `file_name`, `rumi_sentence`, `jawi_autotransliterated`, `jawi_corrected`
- **Human-corrected ground truth:** issues 1950_11 and 1950_12 only. Issues 1950_07, 1950_09 and 1950_10 are uncorrected and are excluded unless corrected text arrives
- **Split:** by article into train, validation and test (not by issue)
- **Line count (dataset v1.0):** 4,180 lines from 77 annotated pages: 3,173 train, 366 validation, 641 test. Locked test articles are in `ocr_training/splits/test_articles.json`
- **Gold standard for romanisation evaluation:** the Za'ba Rumi transcription sheets (one sheet per article, pairing the Rumi edition's text with corrected Jawi), built into `data/gold/romanisation/` by `scripts/build_romanisation_gold.py`

### Evaluation Plan

| Stage | Gold Standard | Metric |
|---|---|---|
| OCR | `jawi_corrected` annotations | CER ≤10%, character accuracy ≥90% (RO2 target) |
| Romanisation | Za'ba Rumi transcription sheets (article CSVs) | CER, BLEU / chrF |
| Translation | Blind human rubric by two raters who are not the developer (planned: Dr Hasnoor, suggested by the supervisor on 27 Nov 2026, and one staff member of the UM Za'ba library, the collaborator; Dr Hasnoor did not return his sheet by 18 Dec 2026, so under the pre-registered backup rule the pair is the two Za'ba library staff members, `zaba` and `zaba2`, merged once on 19 Dec 2026; the developer does not rate, to avoid self-rating bias); 4 test passages x C1, C2 = 8 items in one sheet, about 10 minutes per rater (supervisor's limits, QATD amendments of 10 and 12 Dec 2026); a second Za'ba staff member is the backup expert, peers are reported apart | Adequacy 1–5 and a NAME tick (fluency no longer rated, 12 Dec 2026), quadratic kappa (indicative on 8 items) with exact and within-1 agreement |
| Summarisation | 8 human-written reference summaries, locked by SHA-256: 6 test articles + 2 train articles (14 train articles drawn with seed 42 were planned, cut to 2 on 19 Dec 2026, QATD amendment; results rest on the 6 test articles) | ROUGE, chrF, lead-3 baseline |
| Knowledge extraction | Manually tagged gold entities | F1 |

Do not use LLM-as-a-judge anywhere in evaluation (rejected by panel and supervisor). Offline metrics live in `stage_metrics.py`.

### Three distinct validation mechanisms (never call these "the Validation Agent")

1. **Inter-Method Agreement Gate** — runtime, after romanisation (`agreement_gate.py`)
2. **Stage Evaluation Metrics** — offline, thesis reporting only (`stage_metrics.py`)
3. **Runtime Fault Handler** — runtime fault tolerance around every stage (`fault_handler.py`)

Total corpus line count is TBD — compute from annotation data (average lines/page × ~7,980 pages). Do not use the 240k/270k placeholders.

### Key Jawi Constraints

- Classical Malay Jawi has unique glyphs absent from standard Arabic: ca ﭺ, ga ڬ, nga ڠ, pa ڤ, va ۏ, nya ڽ
- Tesseract fails on these glyphs — hence the custom TrOCR fine-tuning approach
- Romanisation uses Method A (pretrained `mesolitica/jawi-nanot5-small-malaysian-cased`, used as-is, text-to-text; decoding is capped at about twice the input length and ف is rewritten to ڤ before it, `JAWI_NEURAL_FA_TO_PA=0` turns that off) and Method B (reverse-lookup dictionary in `jawi_dictionary.py`, built with `python jawi_dictionary.py build`). No LLM romanisation and no fine-tuning of a romanisation model
- Majalah Qalam uses pre-1986 Jawi spelling (ف for p, ة for final t, omitted vowel letters); the dictionary data is modern Jawi, so Method B retries old-spelling variants and flags low-confidence matches as ambiguous. The Wikipedia source also maps some Qalam spellings to English words (سوات suit for suatu), so since 7 Dec 2026 the build stores Malay and English word classes (Za'ba train-split Rumi vocabulary + `wordfreq`) and a non-Malay guess gives way to a Malay word one Jawi letter away (`malay_rescue`); never build the vocabulary from validation or test Rumi
- Never overwrite original OCR output

---

## Current Progress

The Stack list above is the target stack. This section states what exists in the repo today.

- **Dataset preparation:** 3 issues (1950_11, 1950_12, 1951_01) have human-corrected ground truth. 1950_07, 1950_09 and 1950_10 are uncorrected and excluded. Dataset v2 (export of 15 Nov 2026): 6,259 lines from 112 pages, 5,054 train / 564 validation / 641 test, same locked test articles
- **TrOCR:** training code is in `ocr_training/` (dataset builder, YOLO line detector, Colab notebooks, local training scripts; weights stay local under `models/` and on Drive). On the 641 held-out test lines (13 pages): Tesseract 64.3% CER on hand-cut lines, the Jawi-OCR-Qwen-v2 VLM 6.92% on the same crops (11.07% before its modern Jawi code points are mapped to the label convention, `ocr_training/notebooks/vlm_baseline_colab.ipynb`), TrOCR v2 3.08% on hand-drawn boxes, and the full system (TrOCR v2 + YOLO v2 200 epochs, imgsz 1280) 8.68% matched-line CER, within the RO2 target of 10%. Results table in `ocr_training/README.md`; `models/trocr_v2` and `models/yolo/qalam_lines_v2_e200.pt` are the configured models. Local CUDA training scripts are `ocr_training/train_yolo.py` and `train_trocr.py`. Inference is wired as the `trocr` provider (`ocr_trocr.py`), the default once `OCR_MODEL_PATH` is set. It reuses the training preprocessing (YOLO boxes, XY-cut reading order, eval crop) and models stay local under `models/`. Tesseract and fixture providers remain for the baseline and tests. Page-level evaluation on the locked test articles is `scripts/eval_page_cer.py`. The low-confidence threshold is uncalibrated until task 3.6
- **Romanisation evaluation:** `scripts/build_romanisation_gold.py` builds the Za'ba gold set from the article sheet CSVs (gitignored, under `data/gold/`) and drops the Rumi edition's decorative separator rows (Jawi with no letters and a dash run), which are not in the scans and `scripts/eval_romanisation.py` reports CER, BLEU and chrF per method and calibrates the gate on train + validation; the locked test articles are scored once with the calibrated threshold (done 4 Dec 2026, `v2/test_metrics.json`, never rerun). Calibration v4 (7 Dec 2026, after the English-word filter): Method B 11.6%, Method A 25.4%, threshold 0.80 unchanged, Youden J 0.32; `scripts/compare_method_b_english.py` gives the before/after on train + validation. The filtered Method B is measured on test once, inside the downstream test run (`romanisation_method_b.json`, QATD amendment of 10 Dec 2026); 15.1% stays the official locked result
- **Deviations from the AP1 report:** `docs/DEVIATIONS.md` (gate 85% to 80%, no retry with a hint, Method B source and role, FR06 to FR08, NFR03, model, no LLM-as-a-judge; since 12 Dec also the revised AP1 paper: dataset and split, segmentation, greedy decoding, entity fields, flag scheme, and the evaluation plan: OCR baselines and H1, H2, H3, rubric, summary and entity references). Cells marked DRAFT reason await the developer
- **Downstream evaluation:** design pre-registered on 5 Dec 2026 (Claude Doc). `scripts/eval_downstream.py` generates outputs once per split (C1 gold Rumi, C2 Method B of gold Jawi, C3 deployed pipeline on saved OCR), makes blind rating sheets, merges ratings and writes the report (rubric with error tags, ROUGE and chrF against lead-3, strict and normalised entity F1, bootstrap intervals, pre-registered targets). The locked test run was generated once on 12 Dec 2026 (commit def9ab6) and the translation ratings were merged once on 19 Dec 2026 (two Za'ba library raters, `docs/QATD.md` record of 19 Dec); the full `report` was run on 26 Dec 2026 (`docs/QATD.md` record of 26 Dec: entity F1 0.615 against a target of 0.70 and summaries not above lead-3, so both targets missed; final, never regenerate the test outputs or tune on these articles). The extra train summary and entity references were cut from 14 to 2 on 19 Dec 2026 (`1950_11_002`, `1950_11_004`, locked; QATD amendment of 19 Dec), so 8 references are locked and the summary and entity results rest on the 6 test articles
- **Agent pipeline:** implemented with Method A/B romanisation, agreement gate, fault handler, concurrent summary + KE, and output checks (FR06, FR07, grounding) that flag runs for review (`pipeline_runner.py`, `output_checks.py`). Temperature 0 for every LLM call and per-run provenance (`llm_config.py`). Since 18 Dec 2026 an upload whose OCR text does not look like Jawi (too few Jawi letters, mostly Latin, a TrOCR reading with mean confidence below 0.85 (since 21 Dec 2026: TrOCR writes real-looking Qalam words for an English page, but unsure), or too few Method B dictionary words) skips every agent stage and fails, so it spends no OpenRouter credit (`input_check.py`); uploads are limited to 5 pages by default
- **LangChain:** used for the three LLM stages. `llm_text_runtime.py` calls OpenRouter through `langchain-openai` `ChatOpenAI`, and `pipeline_runner.build_llm_chain` expresses Translation, then Summarisation and Knowledge Extraction, as one runnable chain with `RunnableParallel`. Romanisation and the agreement gate are plain Python. LangGraph is not used
- **Frontend:** a single static `frontend/index.html`, not a React app yet. It has two input modes: upload a scan (PDF, PNG or JPEG) through `POST /api/documents` and follow the run on `/api/runs/{run_id}/events`, showing rendering, OCR text and confidence, the agents and the run status; or paste Jawi text into `POST /api/pipeline/run`. It opens in a reader view for librarians (plain Malay labels, a "Status semakan" card that turns gate and output-check flags into Malay sentences, names to verify, unknown Romanisation words highlighted, AI-assisted labels on translation and summary, the original page scan from `GET /api/runs/{run_id}/pages/{n}` (a small JPEG copy, the full PNG with `?full=true`) beside the outputs, which sit in tabs (since 17 Dec 2026, so the page stays short; print shows them all), and the LLM's Markdown shown as bold and italic by `frontend/safe_markdown.js` without parsing model text as HTML, and a "Simpan hasil" card to download the run as Word or text from `GET /api/runs/{run_id}/export` or print it as PDF, and a librarian review in "Status semakan" (approve, correct or reject, `POST /api/runs/{run_id}/reviews`; the AI text is kept, and since 17 Dec 2026 a corrected tab is marked "diperbetulkan" with the changed words highlighted against the AI text by `frontend/text_diff.js`; "Ubah keputusan" adds a later review, starting from the latest corrected text), and a "Dokumen terdahulu" list of earlier uploads from `GET /api/runs` that reopens a saved run); since 24 Dec 2026, after the first UAT round, the page says for each status whether the result can be quoted, explains the marked Rumi words and asks for a review decision before saving; a "Butiran teknikal" toggle shows the technical details (model, OCR confidence, agreement and coverage, FR06/FR07 checks, timings, provenance)
- **Backend:** FastAPI app in `backend/main.py` with a health route, a config route, the streaming pipeline route, a document upload route, and run status, event and page image routes. Uploads are processed by a background job runner (`job_runner.py`). For the hands-on UAT, `python run_server.py --tunnel` runs it behind a Cloudflare quick tunnel with a shared session password (`ACCESS_PASSWORD`, `backend/access_gate.py`, off when unset), no reload, and polling (`GET /api/runs/{run_id}/events/poll`) instead of the event stream, which quick tunnels do not carry (`docs/UAT_TUNNEL.md`)
- **Supabase:** 4 tables (`documents`, `pipeline_runs`, `stage_results`, `reviews`) and a private Storage bucket `qalam` (`supabase/schema.sql`, `docs/DATABASE_SCHEMA.md`). With `STORAGE_BACKEND=supabase` (the UAT setting since 18 Dec 2026, so the final version keeps no data on the laptop) Supabase is the only store: `supabase_store.py` keeps the files (original, page JPEG copies, OCR output, reviews; write-once) in the bucket and each run record in its `pipeline_runs` row (`record`, `events` columns), and the API reads runs, history and recovery from there. OCR still runs on the laptop GPU and renders pages into a temporary folder deleted after the run; `?full=true` re-renders a page from the original. Requests have time limits and 3 attempts; failures answer 503 with a Malay message. With `STORAGE_BACKEND=local` (default, tests and CLI) uploads and run records stay under `storage/` behind the `Storage` interface (`document_storage.py`), and `supabase_sync.py` copies each run to the tables in the background (manuscript text only with `ALLOW_EXTERNAL_MANUSCRIPT_API=true`; files stay local). `scripts/supabase_check.py` checks the connection, columns and bucket, and backfills. The CLI runner writes results to local files under `output/`

---

## Required Reading Order Before Coding

1. `docs/README.md`
2. `docs/PRD.md`
3. `docs/SAD.md`
4. `docs/API_SPEC.md`
5. `docs/DATABASE_SCHEMA.md`
6. `docs/QATD.md`

---

## Development Workflow

1. Read the required documents.
2. Inspect the affected code before editing.
3. Prepare a short implementation plan.
4. Make the smallest practical change.
5. Run relevant tests.
6. Summarise affected files and verification result.

---

## Planning-Before-Coding Rule

Before coding, identify:

- The feature or bug being changed
- Files likely to be affected
- API, database, and documentation impact
- Tests that should be added or updated

---

## Affected-Files Summary Rule

At the end of every change, provide a short summary listing:

- Files changed
- Main behaviour changed
- Tests run
- Any documentation updated

---

## Testing-Before-Finish Rule

- Run relevant unit or integration tests before finishing
- Mock external LLM and API calls unless live testing is explicitly required
- Include tests for OCR output, agent output, API endpoints, and failure cases
- If tests cannot be run, state why and what should be run later

---

## Documentation Update Rule

- Do not change architecture without updating `docs/SAD.md`
- Do not change database structure without updating `docs/DATABASE_SCHEMA.md`
- Do not change API routes without updating `docs/API_SPEC.md`
- Update `docs/QATD.md` when test approach or acceptance criteria changes
- Update `docs/DEPLOYMENT.md` and `docs/README.md` when setup commands change

---

## Architecture, Security, and Testing Constraints

- Keep code simple and suitable for FYP demonstration
- Use the documented stack only — do not introduce new infrastructure
- Do not hardcode API keys
- Do not commit `.env` files or secret values
- Do not upload manuscript data to external services unless explicitly configured
- Preserve original OCR text and never overwrite it silently
- AI outputs must include confidence or uncertainty indicators where possible
- Store agent run status and error messages in Supabase for every pipeline run
- Add tests for OCR output, agent output, API endpoints, and failure cases

---

## Forbidden Changes

- Do not add large production archive features unless explicitly requested
- Do not replace the FYP prototype with unnecessary complex infrastructure
- Do not change the agent workflow without updating `docs/AGENTS.md` and `docs/SAD.md`
- Do not remove human review from low-confidence or contradictory outputs
- Do not fine-tune a separate romanisation model — use the pretrained Method A model as-is plus the Method B dictionary