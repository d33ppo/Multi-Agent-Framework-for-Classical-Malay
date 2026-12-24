# System Architecture Document

## System Overview

**Project title:** Multi-Agent Framework for Classical Malay Understanding and Knowledge Extraction

The system is a local FYP prototype that accepts selected scanned Majalah Qalam Jawi image/PDF documents, preprocesses them, runs fine-tuned OCR, evaluates OCR quality, and then coordinates specialised agents for romanisation, modern Malay translation, summarisation, and structured knowledge extraction. Outputs and review records are stored in Supabase.

## System Architecture

```mermaid
flowchart TB
    U[User / Reviewer] --> FE[React Frontend]
    FE --> API[FastAPI Backend]
    API --> PRE[Preprocessing Service]
    API --> OCR[Fine-tuned OCR Service]
    API --> BENCH[OCR Benchmark Service]
    API --> ORCH[LangChain Agent Orchestrator]
    ORCH --> A1[Romanisation Agent: Method A neural + Method B dictionary]
    A1 --> GATE[Inter-Method Agreement Gate]
    ORCH --> A2[Translation Agent]
    ORCH --> A3[Summarisation Agent]
    ORCH --> A4[Knowledge Extraction Agent]
    ORCH --> LLM[OpenRouter / Configured LLM APIs]
    API --> DB[(Supabase Database)]
    API --> ST[(Supabase Storage)]
    API --> LOG[System Logs]
    DB --> FE
```

## Module Breakdown

| Module | Responsibility |
| --- | --- |
| Document Upload Module | Accept scanned image/PDF, validate type and size, store uploaded file metadata. |
| Preprocessing Module | Convert PDF pages to images, clean image where appropriate, detect unreadable input. |
| OCR Module | Run fine-tuned Jawi OCR and store original OCR text, confidence, accuracy, and CER. |
| OCR Benchmarking Module | Compare fine-tuned OCR with Tesseract and VLM-based OCR on gold-standard samples. |
| Multi-Agent Processing Module | Coordinate romanisation, translation, summarisation, and extraction. |
| Output Module | Display structured output and preserve every stage result. |
| Review Module | Store human validation, corrections, and review status. |
| Storage Module | Store uploaded documents, outputs, references, reviews, and logs in Supabase. |

## Multi-Agent Pipeline

```mermaid
flowchart LR
    A[OCR Jawi Text + Metadata] --> B{OCR Confidence OK?}
    B -- No --> C[Flag for Human Review]
    B -- Yes --> RA
    C --> RA
    subgraph S1[SubAgent 1: Romanisation]
        RA[Method A: jawi-nanot5-small neural]
        RB[Method B: reverse-lookup dictionary]
    end
    A --> RB
    RA --> GATE{Inter-Method Agreement Gate: at least 80%}
    RB --> GATE
    GATE -- Below 80% --> R[Flag for Human Review]
    GATE --> F[SubAgent 2: Translation]
    R --> F
    F --> G[SubAgent 3: Summarisation]
    F --> H[SubAgent 4: Knowledge Extraction]
    G --> I[Structured Result]
    H --> I
    I --> J[Human Validation Review]
```

Method A and Method B run in parallel on the same OCR text. Translation must finish before Summarisation and Knowledge Extraction start, because both consume the modern Malay translation. Summarisation and Knowledge Extraction do not depend on each other and run concurrently. Every stage is wrapped by the Runtime Fault Handler.

## Agent Roles

| Agent | Role |
| --- | --- |
| Romanisation Agent (SubAgent 1) | Convert OCR Jawi text into romanised Classical Malay (Rumi) using two independent methods (A: neural, B: dictionary) and check their agreement. |
| Translation Agent | Translate Classical Malay/romanised text into modern Malay. |
| Summarisation Agent | Summarise the modern Malay translation. |
| Knowledge Extraction Agent | Extract structured entities, dates, places, topics, and relationships. |

## Agent Input/Output Table

| Agent | Input | Output | Stored In |
| --- | --- | --- | --- |
| Romanisation Agent | Original OCR Jawi text | Method B text (primary), Method A text, ambiguous/unknown word log, agreement score | `romanisation_outputs` |
| Translation Agent | Romanised text | Modern Malay translation, notes, confidence/uncertainty | `translation_outputs` |
| Summarisation Agent | Modern Malay translation | Summary, key points, confidence/uncertainty | `summaries` |
| Knowledge Extraction Agent | Translation, summary, optional source text | JSON with entities, dates, places, topics, relationships, confidence | `extracted_knowledge` |

## Model/Tool Used By Each Agent

| Component | Model/Tool | Notes |
| --- | --- | --- |
| OCR preprocessing | OpenCV, PyMuPDF | PDF/image handling and page preprocessing. |
| Fine-tuned OCR | YOLO line detector (`ultralytics`) and fine-tuned TrOCR (`transformers`), run locally. The configured pair is `models/trocr_v2` with `models/yolo/qalam_lines_v2_e200.pt` at `LINE_DETECTOR_IMGSZ=1280` | Target CER at most 10% and character accuracy at least 90%. On the locked test articles: 8.68% matched-line CER end to end on the 13 test pages (TrOCR v2 + YOLO v2 200 epochs at imgsz 1280; 3.08% on hand-drawn boxes); Tesseract 64.3% on hand-cut lines. |
| Romanisation Method A | `mesolitica/jawi-nanot5-small-malaysian-cased` via `transformers`, run locally | Pretrained model used as-is (no fine-tuning). Reported chrF2++ 98.01 Jawi to Rumi on modern Jawi. Output is capped at about twice the input tokens (it looped to 256 tokens on some Qalam lines), and ف is rewritten to ڤ before the model because Qalam and the OCR labels write p as fa (`JAWI_NEURAL_FA_TO_PA=0` turns this off). |
| Romanisation Method B | Reverse-lookup dictionary built from `mesolitica/jawi-ms-en` (`wikipedia-1word.json` + `rumi-set.json`/`jawi-set.json` train split), with Malay and English word classes from the Za'ba train-split Rumi vocabulary and `wordfreq` 3.1.1 (build time only) | Rule-based. Retries pre-1986 spelling variants, splits joined prefixes, and flags ambiguous/unknown words. Since 7 Dec 2026 a guess that is not a Malay word (an English word, or a word reached only through an old-spelling rewrite or the consonant skeleton) gives way to a Malay word whose Jawi spelling is one letter away (`malay_rescue`, flagged ambiguous); an English guess with no such alternative that was reached only through a rewrite or the skeleton becomes unknown. Exact matches that are not English, such as most proper nouns, are kept. |
| OCR baseline | Tesseract | Used as benchmark baseline. |
| VLM OCR baseline | Configured VLM/API | Used where sample privacy and API settings permit. |
| Agent orchestration | LangChain (`langchain-core` runnables) | Translation, Summarisation and Knowledge Extraction are one runnable chain, with `RunnableParallel` for the concurrent pair. Retries stay in the Runtime Fault Handler. Validation and output parsing stay in the agents. |
| Agent LLM | OpenRouter, called through LangChain `ChatOpenAI` (`langchain-openai`) | `ChatOpenAI` is pointed at the OpenRouter base URL. Key and model are configured via environment variables. |
| Storage | Supabase | Database and file storage. |

| Agent | Model/Tool | Output Control |
| --- | --- | --- |
| Romanisation Agent | Method A neural model + Method B dictionary (no LLM) | Must return both readings, the agreement score, and the ambiguous/unknown word log. |
| Translation Agent | LangChain `ChatOpenAI` call to the configured OpenRouter model | Must translate into modern Malay and avoid unsupported additions. |
| Summarisation Agent | LangChain `ChatOpenAI` call to the configured OpenRouter model | Must summarise from the translation, not invent new facts. |
| Knowledge Extraction Agent | LangChain `ChatOpenAI` call to the configured OpenRouter model. The JSON is validated by the agent itself, with one repair call. | Must return JSON with entities, dates, places, topics, relationships, and confidence. |

## Coordination Logic

1. Backend receives uploaded document and creates a `manuscript_files` record.
2. Preprocessing prepares the document for OCR.
3. OCR module generates original OCR text and stores it in `ocr_results`.
4. If a gold-standard reference exists, benchmark metrics are calculated.
5. Agent orchestrator creates one `agent_runs` record per agent stage.
6. Agents run in this order:
   - Romanisation Agent: Method A and Method B in parallel.
   - Inter-Method Agreement Gate: compares A and B; below 80% flags the item for human review.
   - Translation Agent: consumes Method B output (or the fallback, see below). Method B is primary because it had CER 11.6% against 25.4% for Method A on 1,301 Za'ba train + validation rows (`ocr_training/results/romanisation_eval/v4/`, 7 Dec 2026, with the English-word filter; 11.8% in v3 of 5 Dec 2026 without it; the first run on 1,303 rows gave 12.1% against 25.5%; the threshold was 0.80 every time). The locked test result, 15.1% against 32.7% (4 Dec 2026), used the lookup before the filter and is not rerun (QATD, amendment of 7 Dec 2026).
   - Summarisation Agent and Knowledge Extraction Agent concurrently, both on the translation.
7. The Runtime Fault Handler wraps every stage: on exception, timeout, or empty output it logs the incident, passes the last valid output through, and marks the stage incomplete. The three LLM stages (Translation, Summarisation, Knowledge Extraction) are retried up to 2 times before that happens. See "Runtime Fault Handler Behaviour" below.
8. The output checks (`output_checks.py`) then flag the translation and summary: FR06 (the translation reads as Malay and its length is 0.5 to 2.0 times the romanised source), FR07 (the summary has 3 to 5 sentences and is at most 40% of the translation's length), and grounding (every number and capitalised name in the summary appears in the translation; the missing ones are listed). They only add flags: they never stop the run or change an output. Any flag sets `needs_review`. A crash inside the checks becomes a review flag. See "Output Checks" below.
9. Flagged or incomplete items are shown to the user and require human review before being used as final evidence.

The same stage order is implemented once in `pipeline_runner.iter_agent_pipeline` and reused by the CLI runner, the FastAPI streaming endpoint, and the upload job runner.

## LangChain Orchestration

Implemented in `pipeline_runner.build_llm_chain` and `llm_text_runtime.LLMTextRuntime`.

**What uses LangChain.** The three LLM stages. Romanisation (Method A and Method B) and the Inter-Method Agreement Gate are plain Python and run before the chain, because they make no LLM call.

**The chain.** Translation, then Summarisation and Knowledge Extraction concurrently, is one LangChain runnable:

```python
RunnablePassthrough.assign(translation=RunnableLambda(translate))
    | RunnableAssign(RunnableParallel(knowledge=..., summary=...))
```

```mermaid
flowchart LR
    IN[Input: romanised text] --> T[translate]
    T --> P{RunnableParallel}
    P --> K[extract_knowledge]
    P --> S[summarise]
    K --> OUT[Output: translation, knowledge, summary]
    S --> OUT
```

- The input is `{"romanised": text}`. Each step adds one key that holds the `StageOutcome` of its stage.
- Each step is a `RunnableLambda` that calls `fault_handler.run_stage` with the stage function, its fallback and its retry settings. A step therefore never raises. A failed stage passes its fallback down the chain and is marked incomplete.
- When the orchestrator skips the summary for a short text, the `RunnableParallel` holds only the knowledge step.
- `iter_agent_pipeline` consumes the chain with `chain.stream()`. The translation result arrives as soon as it is ready, and the two concurrent results arrive in the order they finish. Each one becomes an `agent_done` event, so the event stream is the same as before LangChain was introduced.

**The LLM call.** `LLMTextRuntime.generate_text` sends a system message and a user message through `ChatOpenAI`, configured with the OpenRouter base URL (`https://openrouter.ai/api/v1`), the model chosen for the run (from the server-side allowlist for API requests), a 120 second timeout, and `max_retries=0`. The agents keep their own prompts and token limit. Mock mode returns before any `ChatOpenAI` object is created.

**Reproducibility.** `llm_config.py` is the one place for the default model id (`DEFAULT_MODEL`, overridden by `OPENROUTER_MODEL`) and the temperature of every LLM call (`AGENT_TEMPERATURES`: translation, summary, knowledge and the knowledge repair call, all `0`). Each agent keeps its prompt as a template (`SYSTEM_PROMPT` plus `USER_PROMPT_TEMPLATE`, and `REPAIR_PROMPT_TEMPLATE` for the repair call). Every run result carries `provenance`: the model id, the mode, the temperatures, the git commit (and whether tracked files differ from it), and the SHA-256 of each prompt template. A provider may still vary slightly at temperature 0, so the provenance records what was asked, not a guarantee of identical text.

**Evaluation runs fail loud.** The Runtime Fault Handler's pass-through keeps the demo pipeline going, but an evaluation output built on a fallback would be scored as if the agent had produced it. So `scripts/eval_downstream.py generate` (since 7 Dec 2026) treats every incomplete stage as fatal: Method A, Method B, Translation, Summarisation or Knowledge Extraction ending in an exception, a timeout, empty output or a fallback stops the run at once, deletes the partial run folder, logs the stop without any text in `data/downstream_eval/aborted_runs.jsonl`, and exits with an error naming the stage and the passage or article. Before anything is generated, a live run must use `DEFAULT_MODEL` and one tiny request without manuscript text (`LLMTextRuntime.check_model`) must come back from exactly that model id; the id is printed and stored in `provenance.json` as `preflight_response_model`, and a generation call answered by any other id also stops the run. The fault handler itself is unchanged.

**What LangChain does not do here.** It does not retry, validate or parse. Retries belong to the Runtime Fault Handler, JSON validation and the repair call belong to the Knowledge Extraction agent, and the 80% check belongs to the Inter-Method Agreement Gate. LangGraph is not used: the chain has no cycles, and the retry loop lives inside each step.

**Notes.**

- The first live LLM call in a process loads `langchain-openai`, which also loads `transformers` and `torch`. This happens once per process. On the development laptop it added about 8 seconds to the first Translation stage when Method A had already loaded `transformers` and `torch`, and about 30 seconds when it had not.
- If a client disconnects after the translation result, the two concurrent stages may already have started and will finish in the background.

Steps 1 to 5 describe the planned Supabase-backed flow. What is implemented today for uploads is described in "Upload and Run Pipeline" below.

## Upload and Run Pipeline

Implemented in `backend/main.py`, `job_runner.py`, `pdf_render.py`, `ocr_providers.py`, `ocr_trocr.py` and `document_storage.py`.

**Unit of work.** One upload is one article: a PDF with one or more pages, or a single page as PNG or JPEG. OCR runs page by page. The page texts are then joined in page order, and the agent stages run once on the whole article text.

```mermaid
flowchart LR
    U[POST /api/documents] --> V{Type, size, pages, model, key}
    V -- rejected --> E[400 / 413 / 422 / 503, nothing stored]
    V -- accepted --> S[(Storage)]
    S --> Q[Job runner thread pool]
    Q --> R[render: PyMuPDF to page PNGs]
    R --> O[ocr: OCRProvider per page]
    O --> A[iter_agent_pipeline: romanisation, gate, translation, summary + knowledge]
    A --> F[Run record: status, stages, outputs]
    Q -. events .-> SSE[GET /api/runs/id/events]
    F --> G[GET /api/runs/id]
```

**Stages.** A run always has seven stages: `render`, `ocr`, `romanisation`, `agreement_gate`, `translation`, `summary`, `knowledge`. Each one goes through the Runtime Fault Handler and its status, duration, error and attempts are recorded on the run.

| Stage | What it does | If it fails |
| --- | --- | --- |
| `render` | PyMuPDF renders each PDF page to a PNG at `PDF_RENDER_DPI`. When it is unset the DPI follows the OCR provider: 400 for `trocr` (the DPI its models were trained on), 300 otherwise. An image upload becomes one page at its own resolution. | No pages exist, so OCR is skipped and the run ends as `failed`. |
| `ocr` | The OCR provider reads each page and returns lines of `{text, box, confidence, order, low_confidence}`. The stage records how many lines were flagged low confidence. | A failed page is left out and the stage is marked incomplete; the other pages still count. If no page gives any text, the agent stages are skipped and the run ends as `failed`. |
| `romanisation` to `knowledge` | Unchanged agent pipeline, see "Coordination Logic". | As described under "Failure Handling". The run continues and ends as `needs_review`. |

**Run status.** `pending`, `running`, then one of: `completed` (every stage completed, the gate passed and no output check fired), `needs_review` (finished, but a stage was incomplete, the gate did not pass, or an output check flagged the translation or summary), or `failed` (no OCR text, an unexpected error, or a server restart). These are the common status values of `DATABASE_SCHEMA.md`. A failing stage never stops a run that still has text to work on.

**OCR provider interface.** `OCRProvider.recognise_page(page)` returns the text lines of one rendered page. The provider is chosen on the server. `OCR_PROVIDER` wins when it is set. Otherwise the provider is `trocr` when `OCR_MODEL_PATH` is set, and `tesseract` when it is not.

| Provider | Use | Notes |
| --- | --- | --- |
| `trocr` (default when `OCR_MODEL_PATH` is set) | Fine-tuned OCR, runs locally. | `ocr_trocr.py`. YOLO line detection, reading order, then TrOCR per line. See "TrOCR OCR Stage" below. |
| `tesseract` (default otherwise) | Baseline OCR, runs locally. | Wraps `ocr_jawi.py`. Words are grouped into lines with a box and a mean confidence. |
| `fixture` | Tests and demos. | Reads saved text from `OCR_FIXTURE_DIR` instead of running a model. Box and confidence are empty. |

Only `trocr` fills `order` and `low_confidence`; the other providers leave them `null`.

### TrOCR OCR Stage

The product must see a page the same way the model saw it in training and evaluation, so `ocr_trocr.py` imports the training helpers from `ocr_training/` instead of reimplementing them.

**Model check (since 8 Dec 2026).** `ocr_training/evaluated_models.json` holds the SHA-256 of the evaluated weights (`models/trocr_v2/model.safetensors`, `models/yolo/qalam_lines_v2_e200.pt`) and the detector image size (1280). `TrOCROCRProvider.model_info()` hashes the configured files (cached by path, size and modification time) and compares. The upload route refuses with `503` when they differ, unless `OCR_ALLOW_UNEVALUATED_MODEL=true`; every upload run stores the result as `stages.ocr.model` and `provenance.ocr_model`, and the frontend warns when `evaluated` is false. The laptop `.env` had pointed at `models/trocr_v1` (same file size as v2) until the demo check of 8 Dec 2026, and nothing recorded it.

```mermaid
flowchart LR
    P[Page PNG, BGR] --> D[yolo_prefill.predict_boxes: conf 0.35, imgsz LINE_DETECTOR_IMGSZ, contained-box suppression]
    D --> O[yolo_prefill.reading_order: XY-cut, columns right to left]
    O --> C[trocr_dataset.crop_for train=False: margin 0.12 x box height, full-resolution page, RGB]
    C --> T[TrOCR in batches of OCR_BATCH_SIZE, max_length 128]
    T --> N[NFC + whitespace collapse]
    N --> L[Lines: order, box, text, confidence, low_confidence]
```

| Step | Detail |
| --- | --- |
| Models | `OCR_MODEL_PATH=models/trocr_v2`, `LINE_DETECTOR_PATH=models/yolo/qalam_lines_v2_e200.pt`, `LINE_DETECTOR_IMGSZ=1280` (as in `.env.example`). When the detector variables are unset the code falls back to the v1 detector at 960. |
| Loading | Both models load once, on the first page, behind a lock. Pages are processed one at a time, which keeps memory bounded. The device is `OCR_DEVICE` (`auto` uses CUDA when available, otherwise CPU) and `OCR_TORCH_THREADS` sets the CPU threads. `use_cache` is switched on for decoding; without it CPU decoding is very slow. |
| Colour order | The detector gets the page as BGR (as `cv2.imread` gave it in training). The recogniser gets RGB crops (as PIL gave them in training). |
| Box padding | `OCR_BOX_PAD_X` and `OCR_BOX_PAD_Y` (default 0, off) widen each detected box by that fraction of its height, left/right and top/bottom, clipped to the page, before the training crop margin is added. Only the crop changes: each line still reports the detected box. |
| Decoding | `OCR_NUM_BEAMS`, default 1 (greedy). Greedy is the decoding behind every reported CER. |
| Confidence | exp(mean token log-prob) per line: from `compute_transition_scores` up to the first end token for greedy, from `sequences_scores` for beam search. Generation scores are dropped after each batch. |
| Low confidence | `low_confidence` is true when the confidence is below `OCR_CONFIDENCE_THRESHOLD` (default 0.60). The threshold is not calibrated yet (task 3.6), so the flag is recorded for the reviewer and does not change the run status. |
| Normalisation | Model output gets NFC and collapsed whitespace only. `LABEL_MAP` is a ground-truth fix and is not applied to model output. |
| Empty lines | A detected line that decodes to empty text is left out of the page. The evaluation script still sees it. |
| Resolution | PDF pages are rendered at 400 DPI for `trocr` unless `PDF_RENDER_DPI` is set, matching the training pages. The OCR stage records the DPI it saw in `render_dpi`. |
| Page text | The lines of a page joined with newlines, and pages joined in page order, as for every provider. The text is stored write-once before any agent runs. |

**Reading order.** `yolo_prefill.reading_order` is a recursive XY-cut. Where a region has a column gutter, it is cut into horizontal bands only at a gap that has a box spanning the gutter directly above or below it (a full-width title or heading). Any other empty band crossing the region, such as a photo in one column opposite a section break in the other, is ignored and the columns are read whole, right to left. A region without a gutter is cut at its widest horizontal gap as before. Two page-level rules wrap the XY-cut: a page number (the lowest box, at most 2 median line heights wide, below every other box) is always read last, and headlines (a box that starts in the top third of the text area, is at least 1.8 median line heights tall or spans the column gutter, and has no ordinary text above it that overlaps it horizontally) are read first, top to bottom. The thresholds were fixed before looking at the test pages.

**Evaluation.** `scripts/eval_page_cer.py` runs this provider on the full-resolution pages of the locked test articles and reports matched-line CER (primary: lines matched to ground truth at IoU 0.5, missed and extra lines counted as full edits), page CER in reading order (secondary), the Kendall tau between the predicted and the gold order of the matched lines, detector precision and recall, seconds per page on CPU, and an error breakdown (recognition CER on matched lines, length mismatches, repeated-character runs, extra and missed lines by kind). With `--gold-boxes` it recognises the hand-drawn boxes instead of detected ones, through `TrOCROCRProvider.read_boxes`, to separate recognition error from detection error. The gold reading order is the Label Studio region order unless `ocr_training/splits/test_reading_order.json` gives a reviewed order for the page (boxes added late during annotation sit at the end of the export); `scripts/make_order_sheets.py` renders the numbered pages used to write that file. The functions are in `stage_metrics.py`. This is offline reporting only, not a runtime gate.

**Original OCR output.** The provider output is saved per page, and the joined article text is saved once, before any agent runs. Storage saves are write-once, so later stages cannot overwrite them. Agents receive the text as input, and their outputs go into the run record.

**Storage interface.** All files go through `Storage` (`save`, `load`, `exists`, `list`), and run records through a run store (`create`, `save`, `publish`, `load`, `recent`, `unfinished_ids`). `STORAGE_BACKEND` picks the pair:

- `supabase` (the deployed setting since 18 Dec 2026, so the UAT version keeps no data on the laptop): `SupabaseStorage` keeps the files in a private Supabase Storage bucket and `SupabaseRunStore` keeps each run record in its `pipeline_runs` row (`record` and `events` columns), next to the `documents`, `stage_results` and `reviews` rows (`supabase_store.py`, `DATABASE_SCHEMA.md`). The API reads runs, history and restart recovery from Supabase. The record is a row rather than a file because it changes after every stage and the Storage CDN can serve a replaced file stale; bucket files are write-once. Requests have time limits and three attempts; an upload or read that still fails answers `503` with a Malay message, a failed progress save never stops a run, and a failed final save is retried every 30 s while the run is served from memory.
- `local` (default; tests and CLI): `LocalStorage` keeps files under `STORAGE_DIR` (default `storage/`, not committed) and `LocalRunStore` writes `runs/{id}/run.json`. When `SUPABASE_URL` and `SUPABASE_SECRET_KEY` are set, `SupabaseMirror` (`supabase_sync.py`) upserts a copy of each run into the four tables in a background thread when it is created, finishes and is reviewed; manuscript text only with `ALLOW_EXTERNAL_MANUSCRIPT_API=true`, files never.

The page images OCR reads are rendered into a temporary folder for each run (the OCR models run on the machine with the GPU) and deleted when the run ends. Only a smaller JPEG copy of each page is kept for the screen; the full page is rendered again from the original when asked for.

```text
bucket "qalam" (or storage/ in local mode)
  documents/{document_id}/original.pdf      the upload, unchanged
  documents/{document_id}/preview/page_0001.jpg   page copy shown on screen, saved at render time
  runs/{run_id}/ocr/page_0001.json          provider output for one page, write-once
  runs/{run_id}/ocr/ocr_text.txt            article OCR text, write-once
  runs/{run_id}/reviews/review_0001.json    one librarian decision, write-once
  runs/{run_id}/run.json                    local mode only: run record and events (Supabase mode: pipeline_runs row)
```

**Job runner.** Runs execute on a thread pool inside the API process (`JOB_WORKERS`, default 1). There is no external queue. Extra uploads wait as `pending`, in upload order; the run status, the poll route and the event stream tell a waiting client its place and a rough wait, and an upload is refused with `503` once `MAX_QUEUED_RUNS` runs are unfinished. When the process starts, saved runs left `pending` or `running` by a stopped process are marked `failed`. Each run keeps its list of events, so `GET /api/runs/{id}/events` can replay them from the start and then follow the run live.

**Limits of this design.**

- The backend must run as a single process. Runs live in the memory of the process that started them.
- A run that is in progress when the server stops is lost. Its saved record is reported as `failed` with a message. Finished runs are read back from storage.
- Only the 50 most recent finished runs are kept in memory; older ones are served from storage.
- A timed-out stage cannot be cancelled (see "Runtime Fault Handler Behaviour").

**Upload checks.** Before anything is stored: the file type is read from the first bytes of the content (PDF, PNG, JPEG), the size is limited by `MAX_UPLOAD_MB`, the document must open and have at most `MAX_UPLOAD_PAGES` pages (default 5), and the same model and key checks as the text endpoint apply. The upload file name is never used as a storage path.

**Scan check (19 Dec 2026).** A low-resolution scan could end `completed` ("Selesai") when its few misread words still looked like Jawi and the two romanisers agreed. After OCR, `input_check.check_scan_quality` flags a page scanned below `MIN_SCAN_DPI` (200, half the 400 DPI the models were trained on; for a PDF the DPI of the scanned image on the page, measured by `pdf_render.scan_resolution`, because rendering at 400 DPI adds no detail; for a PNG or JPEG a long side under 1654 px, 200 DPI on an A5 page) and a page whose OCR text has fewer than `MIN_JAWI_LETTERS` Jawi letters. Since 22 Dec 2026 it also flags a page TrOCR was unsure of (mean confidence below `MIN_OCR_MEAN_CONFIDENCE`) beside pages it read well: the Jawi check below uses the mean over the whole upload, so an English page behind Qalam pages passed it, and its invented words reached the translation unseen. A flag makes the run end `needs_review` with a Malay reason in "Status semakan", like the agreement gate: it never stops the run or changes an output. The fixture provider, which never reads the image, is not judged on resolution.

**Jawi check before the paid stages (18 Dec 2026).** After OCR, which runs locally, `input_check.check_jawi_text` checks that the text is Jawi at all: enough Arabic-script letters (`MIN_JAWI_LETTERS`, 10), mostly Arabic script (`MIN_JAWI_LETTER_SHARE`, 0.5) a confident TrOCR reading (`MIN_OCR_MEAN_CONFIDENCE`, 0.85, TrOCR only; added 21 Dec 2026) and enough words found by the Method B dictionary (`MIN_DICTIONARY_COVERAGE`, 0.3). The confidence check was added after an English poster passed the other three: TrOCR, trained only on Jawi, wrote real-looking Qalam words for it (99.8% Arabic-script letters, 85% dictionary coverage) but with mean confidence 0.63, against 0.994 on real Qalam pages. A check on the image before OCR (script detection) was considered and not added: it needs another OCR engine on the server and could not be tested against real Qalam scans before the UAT, while OCR itself runs locally at no cost. If any fails, romanisation, the gate and the three LLM stages are skipped, so an English PDF, a photo or a blank page spends no OpenRouter credit, and the run ends `failed` with "The page does not look like Jawi text..." (shown in Malay). The measured values are kept in `stages.ocr.jawi_check`. The limits are cautious so that a real Qalam page is never stopped; the agent workflow itself is unchanged. With the session password, `MAX_UPLOAD_MB`, `MAX_UPLOAD_PAGES`, `MAX_QUEUED_RUNS` and one job at a time, this bounds what one misused session can cost; the hard limit is the OpenRouter key's own credit limit.

## Validation Mechanisms

The project uses three separate mechanisms. They must not be conflated or described as a single "Validation Agent".

| Mechanism | When | Purpose | Implementation |
| --- | --- | --- | --- |
| Inter-Method Agreement Gate | Runtime, after SubAgent 1 | Character-level agreement between Method A and Method B, computed as 1 - edit distance / longer length after lowercasing and removing punctuation. At least 80% passes; lower flags the item for human review. Translation still runs so the reviewer sees full output. The threshold was chosen by `scripts/eval_romanisation.py` as the highest Youden J for flagging rows where Method B (the primary output) has CER above 10%, on 1,301 Za'ba train + validation rows (rechecked on 7 Dec 2026 after the Method B English-word filter: still 0.80). It flags about 65% of rows and J is only 0.32, so it is review triage, not a quality guarantee. | `agreement_gate.py` |
| Stage Evaluation Metrics | Offline, for thesis reporting only | Romanisation: CER, BLEU and chrF against the Za'ba Rumi transcription sheets. Translation: blind human rubric by raters who are not the developer (adequacy 1-5 and a NAME tick since the QATD amendment of 12 Dec 2026; earlier designs also rated fluency and four more tags), with mean, stdev and quadratic weighted Cohen's kappa between them. Summarisation: ROUGE against human reference summaries. Knowledge extraction: F1 against manually tagged gold entities ("\|" variants, one-to-one matching, "n/a" for empty gold fields, per-article, micro and macro). Summary and knowledge scoring first verify the locked references in `data/gold/references/` against `ocr_training/results/references_sha256.txt` and refuse to score on any mismatch. The pre-registered downstream evaluation (`scripts/eval_downstream.py`) generates outputs once per split under three input conditions (C1 gold Rumi, C2 Method B of gold Jawi, C3 the deployed pipeline on saved OCR), makes blind rating sheets, and reports the rubric with error tags, ROUGE and chrF against a lead-3 baseline, strict and normalised entity F1, bootstrap intervals and the pre-registered targets. No LLM-as-a-judge. | `stage_metrics.py`, `scripts/eval_downstream.py` |
| Runtime Fault Handler | Runtime, around every stage | Catches exceptions, timeouts, and empty output; retries LLM stages on exception or timeout; logs; passes through the last valid output; marks the stage incomplete. Not a quality score. | `fault_handler.py` |

The output checks (`output_checks.py`, see "Output Checks") are runtime review flags on the translation and summary. They are not a fourth validation mechanism and not a quality score: they only route an output to human review.

Interpretation limit: Method A and Method B are both derived from the same modern Jawi data, so agreement measures consistency between the two readings, not correctness against the manuscript. Majalah Qalam uses pre-1986 spelling (for example fa for p, and omitted vowel letters), which lowers both dictionary coverage and agreement.
9. Final output is displayed in the frontend and stored in Supabase.

## OCR Error Propagation Explanation

OCR errors are the main upstream risk. A wrong Jawi character can change the romanised word. A wrong romanised word can change the translation. A wrong translation can create an inaccurate summary. A wrong summary or translation can cause false extracted entities, topics, dates, or relationships.

For this reason, the system:

- Stores original OCR text separately.
- Tracks confidence and CER.
- Marks low-confidence output for review.
- Allows human validation before using results as final evidence.

## Failure Handling

| Failure Case | System Response |
| --- | --- |
| OCR confidence is low | Store OCR output, mark status as `needs_review`, continue only if user allows, and show warning in frontend. |
| Manuscript image is unreadable | Stop OCR run, store failure in `system_logs`, return `422 UNPROCESSABLE_ENTITY`, and request clearer sample or manual transcription. Implemented for uploads: a file that cannot be opened is rejected with `422` and is not stored. |
| Upload has the wrong type, is too large, or has too many pages | Rejected with `400` or `413` before anything is stored. |
| OCR fails on a page | That page is left out, the OCR stage is marked incomplete, and the run continues on the other pages and ends as `needs_review`. |
| No OCR text at all | The agent stages are skipped and the run ends as `failed` with the cause. No LLM call is made. |
| Any stage raises, times out, or returns empty output | Runtime Fault Handler logs the incident, passes the last valid output through (Method B fails: Method A text; both fail: original OCR text; Translation fails: romanised text), and marks the stage incomplete. LLM stages are retried first when the failure is an exception or a timeout. |
| Methods A and B disagree (below 80%) | Inter-Method Agreement Gate flags the item for human review; the pipeline continues. |
| LLM/API response is incomplete | The call raises an error. The Runtime Fault Handler retries it up to 2 times with the same prompt, then passes the last valid output through and marks the stage incomplete. |
| Agent output contradicts previous agent output | Run consistency check, flag contradiction, store both outputs, and require human review before final approval. |
| JSON output is invalid | Knowledge Extraction validates its JSON against the schema. Invalid output gets one repair call. If it is still invalid, the stage is marked incomplete and its result is empty. Storing the raw invalid output is planned with Supabase. |
| External API is unavailable or not configured | Before a run: the API returns `503` when the key is missing or external calls are not allowed. It does not answer with mock text. During a run: the failed call is retried up to 2 times with backoff (not for 401, 402 or 403, which no retry fixes), then the stage is marked incomplete. A second provider and the `failed_external_api` status are planned, not implemented. |

## Runtime Fault Handler Behaviour

Implemented in `fault_handler.run_stage`. Every stage goes through it.

1. The stage function is called under a per-attempt timeout (180 seconds by default). For the LLM stages the handler is called from inside the LangChain chain step, see "LangChain Orchestration".
2. The result is classified as `completed`, `failed_exception`, `failed_timeout`, or `failed_empty_output`.
3. If the stage has retries (`max_retries`) and the failure is an exception or a timeout, the handler waits and calls the stage again. Empty output is never retried, because the stage ran and had nothing to return.
4. The wait uses exponential backoff with jitter: a random value between half and the full ceiling, where the ceiling is 1 second for the first retry and doubles each time, capped at 10 seconds.
5. Some errors are never retried because another attempt cannot fix them: a missing LLM configuration, and knowledge output that is still invalid after its repair call.
6. If the stage still fails, the last valid output is passed through, the stage is marked incomplete, and the error is recorded.

Every outcome records `attempts`, the number of times the stage function was called. It appears in `stage_status`, in the CLI result files, and in the `agent_done` events of the LLM stages.

| Stage | `max_retries` | Reason |
| --- | --- | --- |
| Romanisation Method A, Method B | 0 | They run locally. A failure such as a missing model or lookup file is not transient. |
| Translation, Summarisation, Knowledge Extraction | 2 | They call an external API, where rate limits and short outages are common. |

The handler is the only place where an LLM call is retried. `ChatOpenAI` is created with `max_retries=0`, because its default of 2 retries inside the client would multiply the attempts (up to 9 calls for one stage) and hide them from `attempts`.

A timed-out call cannot be cancelled, so a retry after a timeout can overlap with the abandoned call. Retries are written to the Python log today. They will also be stored in `system_logs` and counted in `agent_runs.retry_count` once Supabase is connected.

## Output Checks

`output_checks.run_output_checks` runs once per run, after the LLM chain, inside `iter_agent_pipeline`, so the CLI runner, the streaming route and upload runs get the same result. Lengths are characters after collapsing whitespace.

| Stage | Check | Flag |
| --- | --- | --- |
| `translation` (FR06) | Language: at least 10% of the words are common Malay function words, more Malay than English function words, and at most 20% of the letters still in Arabic script. | `language` (or `empty`) |
| `translation` (FR06) | Translation length / romanised source length between 0.5 and 2.0 (inclusive). | `length_ratio` |
| `summary` (FR07) | 3 to 5 sentences (abbreviations such as "Dr." and initials do not end a sentence). | `sentence_count` (or `empty`) |
| `summary` (FR07) | Summary length at most 40% of the translation. | `length_ratio` |
| `grounding` | Every number and capitalised name in the summary appears in the translation (whole word, case-insensitive). | `ungrounded_numbers`, `ungrounded_names`, each with `items` |
| `entity_sources` (advisory) | Every person, place and organisation name in the knowledge output is close to a word of the romanised source (Method B or Method A). | `unverified_entities` with `items`, under `advisories`; never counted |

A name is a run of capitalised words, joined by `bin`, `binti` and similar connectors and split by punctuation. Titles and initials ("Dr.", "A.") are left out. A capitalised first word of a sentence is ignored when it is a listed starter ("Artikel", "Menurut") or, since 8 Dec 2026, a common Malay word (`wordfreq` Zipf at least 4.0 for Malay, such as "Walaupun") that the summary never capitalises in the middle of a sentence. Limitations: an uncommon first word that is not a name and not in the translation is still flagged; a common word used as a name ("Selangor") and found only at the start of a sentence is not checked.

**Entity sources (advisory, since 8 Dec 2026).** When the knowledge output is available, `entity_sources` lists the people, places and organisations whose name words (common Malay words skipped) have no word with `difflib` similarity of at least 0.70 in the romanised source, Method B and Method A together. It exists because the translation and knowledge agents can fill in a name the OCR garbled (the demo page of 8 Dec 2026 gave "Fatmah" in one run and "Fatmawati" in another from the same Jawi), which the summary grounding check cannot see. It is shown to the reviewer as `advisories` and is never counted: on the 5 validation articles it listed 4 of 95 entities, all correct foreign names that neither romanisation renders, so as a flag it would mark most runs for review without finding errors.

The result is stored per stage as `{status, flags, metrics}` (`status` is `passed`, `flagged` or `skipped`, and `advisory` for `entity_sources`; the summary checks are skipped when the orchestrator skips the summary), with `flag_count` and `needs_review`, which count `translation`, `summary` and `grounding` only. It is sent as an `output_checks_done` event, stored as `output_checks` on the run result, and shown in the frontend result view. `needs_review` makes `needs_human_review` true and, for upload runs, the run status `needs_review`.

**How the frontend shows the checks (since 9 Dec 2026).** `frontend/index.html` has two views. The reader view, the default, is for librarians and other non-technical users: Malay labels, a "Status semakan" card that turns each gate result, incomplete stage and output-check flag into one plain Malay sentence, the `entity_sources` advisories as "Nama untuk disemak dengan imej asal", unknown Method B words (`⟦…⟧`) highlighted in the Romanisation text, and an "AI-assisted, check before quoting" note on the translation and summary. It shows no flag codes, ratios, thresholds or confidence values. The "Butiran teknikal" toggle (remembered in `localStorage`) adds them back: model choice, OCR confidence, agreement and coverage, the output-check card, per-stage timings and provenance. Both views read the same events; nothing is computed differently. Since 10 Dec 2026 an upload run also shows an "Imej halaman asal" card with the rendered page the OCR read (`GET /api/runs/{run_id}/pages/{n}`), so the reader can do the comparison the review messages ask for, and the translation, summary and knowledge chips pass through `frontend/safe_markdown.js`, which shows the model's `**bold**` and `*italic*` as formatting by building text nodes and `<strong>`/`<em>` elements, never by parsing model text as HTML. The stored outputs and the LLM prompts are unchanged. The reader view does not hide that a run needs review: the badge and reasons come from the same gate, check and run-status values. The page loads no CDN: its Tailwind CSS is prebuilt into `frontend/vendor/tailwind.css` and its two fonts are served from `frontend/vendor/fonts/` (since 12 Dec 2026), so the interface keeps its layout when the room has no internet. Since 12 Dec 2026 every error the page shows goes through `frontend/error_messages.js`, which turns the API's English `detail` (kept unchanged for scripts and tests) into one Malay sentence with what to do next; the original wording stays visible in "Butiran teknikal". The same change raised secondary text to WCAG 2.2 AA contrast (`text-slate-500`, 4.76:1, instead of `text-slate-400`, 2.56:1), darkened the white-digit step badges to the 700 shades, and set the romanisation, translation and summary text to 16 px. Since 17 Dec 2026 the outputs sit in tabs (Teks Jawi, Teks Rumi, Terjemahan, Ringkasan, Maklumat penting; the translation opens first) with the page scan beside them on a wide screen and above them on a phone, so the page no longer stacks every text; print shows every output, a title block and the scan as an appendix. The page image is a smaller JPEG copy, the full PNG one click away. The Word export uses the same plain look: Arial, black headings, thin grey tables, A4 with page numbers. A librarian's correction is shown against the AI text in its tab: `frontend/text_diff.js` compares the two word by word (in the browser; nothing new is stored), added or changed words are underlined in green, removed AI words are struck through in red, the tab is labelled "diperbetulkan" and a note names the reviewer and time. The review record and the AI outputs are unchanged. A saved decision can be changed with "Ubah keputusan": the page offers the review buttons again, a new correction starts from the latest corrected text, and each save is a new write-once review (the latest counts; earlier reviews stay). After a correction the page offers only another correction or a rejection, since approving would show the AI text again. Since 18 Dec 2026 errors on the reader's device are reported to the server (`POST /api/client-errors`: script errors, failed promises and every error message the page shows, at most 20 per page), so the unsupervised UAT leaves a trace of what went wrong where nobody watched, and the Word and text downloads go through `fetch`, so a refusal is a Malay sentence under the buttons, not a page of raw JSON. Since 24 Dec 2026, after the first UAT round, the status card says for each status whether the result can be quoted and why (`STATUS_MEANINGS`, one table for the card and the "Maksud setiap status" list), a note above the Rumi text explains the marked words (a tap on one opens its meaning, since a tablet shows no hover text), and saving before a review decision is recorded asks first; the reader may still save without one. These are page texts only: no status, check, API route or stored record changed.

## Knowledge Extraction Output Validation

Implemented in `knowledge_agent.py`. The model output is not trusted as is.

- The result must be a JSON object with exactly these keys: `people`, `places`, `dates`, `organizations`, `themes`, `key_claims`. Each must be a list of strings.
- Unknown keys are dropped. A single string is accepted as a one-item list. Blank items are removed.
- A missing key, or a value that is not a list of strings, makes the output invalid.
- Invalid output gets one repair call that sends the bad output and the problem back to the model and asks for valid JSON only. If the repaired output is also invalid, the agent raises an error and the Runtime Fault Handler marks the stage incomplete. This error is not retried, so the stage makes at most two LLM calls for one validation failure.
- The model may add an `evidence` list of `{entity, quote}` items. A quote is kept only if it appears word for word in the translation given to the agent (runs of whitespace are treated as one space, case must match). Other evidence items are dropped. This gives the reviewer a checkable source for an entity, and it is not a quality score.

The planned `extracted_knowledge` table uses different field names (`entities`, `topics`, `relationships`). The mapping will be decided when Supabase is connected.

## External Service Boundary

- Manuscript data leaves the machine only when `ALLOW_EXTERNAL_MANUSCRIPT_API=true`. The flag covers the three LLM agents (manuscript text to OpenRouter) and the VLM OCR baseline in `ocr_llm.py` (page images to OpenRouter). It is checked when the runtime is created and again before each call.
- The three LLM agents reach OpenRouter through LangChain `ChatOpenAI`. No other LangChain component makes a network call.
- LangSmith tracing must stay off. If `LANGSMITH_TRACING` or `LANGCHAIN_TRACING_V2` is set to `true` together with a LangSmith key, LangChain uploads chain inputs and outputs, which are manuscript text, to LangSmith. This is outside the `ALLOW_EXTERNAL_MANUSCRIPT_API` check. Neither variable is set by this project, and the tests clear both.
- Romanisation runs locally and sends nothing out. Method A downloads its model weights from HuggingFace on first use.
- With `STORAGE_BACKEND=supabase` (the UAT setting), uploaded documents, the page copies, OCR output, run records and reviews are kept in the Supabase project (private bucket, Row Level Security on, secret key on the backend only); setting it is the explicit configuration for sending manuscript data there. With `local` they stay on the machine under `STORAGE_DIR`. In both modes the full page images exist only in a temporary folder during OCR. All three OCR providers used by the upload pipeline (`trocr`, `tesseract`, `fixture`) run locally. The `trocr` provider loads its models from local files only (`local_files_only` for `transformers`), and Ultralytics runs in offline mode with settings sync off, so it makes no network call.
- The API never substitutes mock text for a live result. Without a key, or without the flag, `POST /api/pipeline/run` returns `503`. Mock output is served only when `APP_MODE=demo_mock` is set, and such runs report `mode: mock`.
- The client cannot choose an arbitrary model. `OPENROUTER_ALLOWED_MODELS` is the server-side allowlist, and `GET /api/config` exposes it so the frontend offers only those models.
- CORS origins come from `CORS_ALLOWED_ORIGINS`, and `jawi_text` is limited by `MAX_TEXT_CHARS`.

## Remote Access for the Hands-on UAT

The prototype is not deployed. For the hands-on UAT, participants reach the server on the developer's laptop through a Cloudflare quick tunnel (`cloudflared tunnel --url http://127.0.0.1:8000`), which gives a random public `https://...trycloudflare.com` address for as long as the tunnel runs. Setup steps: `docs/UAT_TUNNEL.md`.

- **UAT task log.** With `UAT_LOG=true` (`uat_log.py`), the API routes append one line per task step to `<STORAGE_DIR>/uat_log/events.jsonl`, keyed by the participant code typed at login (required while the log is on; a cookie; no name or IP address). It is the server-side evidence for the unsupervised UAT; `scripts/uat_log_report.py` summarises it per participant. Off by default, so normal use logs nothing.
- **Session password.** `ACCESS_PASSWORD` turns on an ASGI middleware (`backend/access_gate.py`) that runs before the upload size check and every route. Without the access cookie, `/api/...` answers `401` and pages redirect to `/login`. `POST /api/login` compares the password in constant time, allows 10 wrong attempts per visitor per 10 minutes, and sets an HttpOnly, SameSite=Lax cookie (Secure over HTTPS) that holds an HMAC of the password, never the password. Unset, the gate is off and nothing changes. Before login only `/login`, `/api/login`, `/api/logout`, `/assets/i18n.js` and `/assets/vendor/brand/logo.png` are served (`OPEN_ASSETS`), so the login page can show the logo and the language switch.
- **Bahasa Melayu / English.** `frontend/i18n.js` switches the page and the login page between Malay (default) and English and keeps the choice in `localStorage`. Static text carries its English in `data-en` attributes; text the script writes uses `I18n.L(malay, english)`; `frontend/error_messages.js` has both languages for every error rule and stage cause. The AI outputs and the downloaded Word and text files stay as generated (Malay); the technical view stays in English.
- **No live event stream.** Quick tunnels do not carry Server-Sent Events. `run_server.py --tunnel` sets `LIVE_EVENTS=false`, and the page follows each run with `GET /api/runs/{run_id}/events/poll`, a long poll of at most 25 seconds that returns the same events. The page also falls back to polling when a stream breaks off before `pipeline_done`, and retries a dropped connection up to 5 times. The pasted-text mode streams only, so it is hidden in this mode.
- **No reload, local address only.** `--tunnel` turns off uvicorn's reload (an edited file would otherwise restart the server and fail the running job) and listens on `127.0.0.1`, so the tunnel is the only way in from outside. It refuses to start without a password of at least 8 characters.
- **Boundary.** Page images and outputs travel to participants through Cloudflare over HTTPS. OCR and the OpenRouter setting are unchanged. With `STORAGE_BACKEND=supabase` the laptop keeps no uploads or runs (only the UAT task log and each run's temporary page folder); the server, OCR and the tunnel still run on it. A quick tunnel has no uptime guarantee and at most 200 requests in flight, which a session of about 6 participants stays well under.

## Retry Strategy

| Step | Retry Rule |
| --- | --- |
| OCR preprocessing | Retry once with safer preprocessing settings. (Planned.) |
| OCR model inference | Retry once if runtime fails, not if input is unreadable. (Planned.) |
| LLM agent call | Implemented in the Runtime Fault Handler. Retry up to 2 times on an exception or a timeout, with exponential backoff and jitter. Same prompt each time. Not retried on empty output, nor when OpenRouter refuses the key or the account (401, 402 no credit, 403: `LLMAccountError`, since 12 Dec 2026), because a retry fails the same way. The LangChain client itself does not retry. |
| JSON parsing (Knowledge Extraction) | Implemented. One repair call that sends the invalid output back and asks for valid JSON only. No further retry. |
| Romanisation Method A and Method B | No retry. Both run locally. |
| Supabase request | Implemented 18 Dec 2026 (`supabase_sync.send`). 5 s connect and 30 s read limit, three attempts with 1 s and 3 s waits, on a timeout, a lost connection, HTTP 429 or 5xx. Not retried on other 4xx (a setup error). A write-once upload that answers "already exists" after a lost answer counts as saved. In Supabase mode a final run save that still fails is retried every 30 s until it lands. |

Retries are written to the Python log; `GET /api/health` shows the last Supabase error and the runs not yet saved.

## Fallback Strategy

| Failure | Fallback |
| --- | --- |
| Fine-tuned OCR unavailable | When the model or detector file is missing, uploads are refused with `503`. To run the baseline, set `OCR_PROVIDER=tesseract`; the run record names the provider in `ocr_provider`. There is no silent switch to the baseline. If TrOCR fails on a page at runtime, that page is left out and the run ends as `needs_review`. |
| Low OCR confidence | Send result to human review before trusting downstream output. |
| LLM provider unavailable | The stage is retried, then its last valid output is passed through and the stage is marked incomplete. A second provider is not implemented. |
| Knowledge extraction JSON invalid | One repair call, then an empty result with the stage marked incomplete so a reviewer can correct it. |
| Gold-standard reference missing | Run pipeline but mark evaluation metrics as unavailable. |

## Human Review Workflow

1. Reviewer opens a processed document.
2. Reviewer compares original scan, OCR text, romanisation, translation, summary, and extracted knowledge.
3. Reviewer submits corrections or approval.
4. Review is stored in `validation_reviews`.
5. If approved, output can be used for final prototype evaluation.

## Frontend/Backend/Database Interaction

```mermaid
sequenceDiagram
    participant User
    participant FE as React Frontend
    participant API as FastAPI Backend
    participant OCR as OCR Service
    participant Agent as LangChain Orchestrator
    participant DB as Supabase

    User->>FE: Upload Jawi image/PDF
    FE->>API: POST /documents
    API->>DB: Store file metadata
    API->>OCR: Preprocess and run OCR
    OCR-->>API: OCR text + confidence
    API->>DB: Store ocr_results
    FE->>API: POST /pipeline/run
    API->>Agent: Run agents in order
    Agent-->>API: Structured outputs
    API->>DB: Store agent outputs
    FE->>API: GET /pipeline/{id}/status
    API-->>FE: Status + output links
    User->>FE: Submit review
    FE->>API: POST /reviews
    API->>DB: Store validation review
```

## Panel Monitoring Coverage

This SAD directly addresses the requested clearer agent details:

- Agent roles and input/output are defined.
- Model/tool choices are stated.
- Coordination logic is described.
- OCR error propagation is explained.
- Failure handling, retry, fallback, and human review workflows are included.
- Agent failure cases such as invalid JSON, contradiction, and API outage are explicitly handled.
