# Deployment Guide

## Overview

**Project title:** Multi-Agent Framework for Classical Malay Understanding and Knowledge Extraction

The prototype is intended to run locally first. Docker can be added later if needed for a cleaner demo setup.

## Local Deployment

### Prerequisites

- Python 3.10 or later.
- Node.js LTS.
- Supabase project.
- OCR dependencies for local preprocessing.
- Google Colab for heavier OCR training or GPU-based experiments.

## Environment Variables

Create a local `.env` file for development. Do not commit real secret values.

```bash
SUPABASE_URL=
SUPABASE_SECRET_KEY=
SUPABASE_DISABLED=

OPENROUTER_API_KEY=
OPENROUTER_MODEL=
OPENROUTER_ALLOWED_MODELS=google/gemini-3.8-flash
OPENROUTER_VISION_MODEL=
LLM_PROVIDER=openrouter
ALLOW_EXTERNAL_MANUSCRIPT_API=false
APP_MODE=

CORS_ALLOWED_ORIGINS=http://localhost:5173,http://localhost:8000
MAX_TEXT_CHARS=50000
TESSERACT_CMD=

JAWI_NEURAL_MODEL=mesolitica/jawi-nanot5-small-malaysian-cased

OCR_MODEL_PATH=models/trocr_v2
LINE_DETECTOR_PATH=models/yolo/qalam_lines_v2_e200.pt
LINE_DETECTOR_IMGSZ=1280
OCR_NUM_BEAMS=1
OCR_CONFIDENCE_THRESHOLD=0.60
MAX_UPLOAD_MB=25
MAX_UPLOAD_PAGES=5
PDF_RENDER_DPI=
OCR_PROVIDER=
OCR_FIXTURE_DIR=data/ocr_fixtures
STORAGE_DIR=storage
JOB_WORKERS=1
```

The list above includes variables planned for Supabase. The variables the code reads today are listed in `.env.example` at the repository root; copy it to `.env` to start.

### Backend Safety Settings

These variables are read by the code today. A variable that is set but empty counts as unset.

| Variable | Default | Effect |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | empty | Required for live LLM calls. Without it the API returns `503`. It never returns mock text in its place. |
| `ALLOW_EXTERNAL_MANUSCRIPT_API` | `false` | Must be `true` before any manuscript data is sent to OpenRouter. This covers the translation, summary and knowledge agents (manuscript text) and `ocr_llm.py` (page images). With `false`, the API returns `503` and `ocr_llm.py` refuses to run, even when the key is set. |
| `APP_MODE` | empty | Set to `demo_mock` to let the API serve mock output when live calls are not available, and to accept `"model": "mock"`. Mock runs report `mode: mock`. |
| `OPENROUTER_ALLOWED_MODELS` | `google/gemini-3.8-flash` | Comma-separated model IDs an API client may request. Any other model is rejected with `400`. The frontend model list is built from this value. |
| `OPENROUTER_MODEL` | `google/gemini-3.8-flash` | Model used by the CLI, and by the API when the request names no model. For the API it must also be on the allowlist. |
| `OPENROUTER_VISION_MODEL` | `google/gemini-3.8-flash` | Vision model used only by the `ocr_llm.py` OCR baseline. |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:5173,http://localhost:8000` | Comma-separated browser origins allowed to call the API. |
| `MAX_TEXT_CHARS` | `50000` | Longest `jawi_text` accepted by `POST /api/pipeline/run`. Longer text is rejected with `413`. |
| `TESSERACT_CMD` | empty | Full path to the Tesseract executable. When empty, `tesseract` is looked up on PATH. |
| `UAT_LOG` | `false` | `true` for the unsupervised hands-on UAT: the login page's participant code and each task step (upload, run end seen, page image, review, Word export) are logged to `<STORAGE_DIR>/uat_log/events.jsonl`; `python scripts/uat_log_report.py --out data\uat_evidence.csv` gives one row per participant. While it is on, login needs a participant code (since 22 Dec 2026). No name or IP address is stored. |
| `ACCESS_PASSWORD` | empty | Shared session password for the hands-on UAT. When set, every page and API route needs it (login at `/login`); when empty, the app is open as before. Use at least 8 characters and change it after the session. |
| `LIVE_EVENTS` | `true` | `false` makes the page follow upload runs by polling instead of the event stream, and hides the pasted-text mode. `python run_server.py --tunnel` sets it, because Cloudflare quick tunnels do not carry Server-Sent Events. |

To run the live pipeline, set both `OPENROUTER_API_KEY` and `ALLOW_EXTERNAL_MANUSCRIPT_API=true`. Set the flag to `true` only if manuscript data is allowed to leave the machine.

The command-line runner (`pipeline_runner.py`) is a development tool. When live calls are not available it prints a notice and runs the agents in mock mode. The API does not do this unless `APP_MODE=demo_mock` is set.

### Upload and Run Settings

These variables are read by the document upload route and the background job runner.

| Variable | Default | Effect |
| --- | --- | --- |
| `MAX_UPLOAD_MB` | `25` | Largest file accepted by `POST /api/documents`. Larger files are rejected with `413`. |
| `MAX_UPLOAD_PAGES` | `5` | Most pages one uploaded document may have (one article; lowered from 30 on 18 Dec 2026). More pages are rejected with `413` before anything is stored. Set it to `3` for a hands-on UAT with a one-page article, so one long PDF cannot hold the queue for everyone. |
| `PDF_RENDER_DPI` | `400` for `trocr`, `300` otherwise | Resolution used to render PDF pages to PNG images for OCR. When unset it follows the OCR provider: the TrOCR model and the YOLO line detector were trained on 400 DPI pages, so `trocr` gets 400. Setting it overrides this for every provider. The DPI is recorded in `stages.render.dpi` and `stages.ocr.render_dpi`. Image uploads keep their own resolution and record `null`. |
| `OCR_PROVIDER` | see note | `trocr` runs the fine-tuned TrOCR model, `tesseract` runs the local Tesseract baseline, `fixture` reads saved text instead of running a model. When unset: `trocr` if `OCR_MODEL_PATH` is set, otherwise `tesseract`. |
| `OCR_FIXTURE_DIR` | `data/ocr_fixtures` | Folder read by the fixture provider. |
| `OCR_ALLOW_UNEVALUATED_MODEL` | `false` | Uploads are refused with `503` when the TrOCR weights, the line detector or `LINE_DETECTOR_IMGSZ` differ from the evaluated models (SHA-256 in `ocr_training/evaluated_models.json`). `true` runs another model on purpose; the run records `evaluated: false` and the page shows a warning. The first upload after a start hashes the 1.5 GB TrOCR weights (a few seconds). |
| `OCR_MODEL_PATH` | empty | Folder with the fine-tuned TrOCR model and processor. Use `models/trocr_v2`, the evaluated model. Setting it makes `trocr` the default provider. |
| `LINE_DETECTOR_PATH` | `models/yolo/qalam_lines_cpu25.pt` | YOLO line detector weights used by `trocr`. Set it to `models/yolo/qalam_lines_v2_e200.pt`, the evaluated detector (as in `.env.example`). The unset default is the v1 CPU prototype. |
| `LINE_DETECTOR_IMGSZ` | `960` | Image size passed to the detector. Keep it at the size the detector was trained at: `1280` for the v2 detectors (as in `.env.example`), `960` for the v1 prototype. |
| `OCR_NUM_BEAMS` | `1` | TrOCR decoding. `1` is greedy, the decoding behind the reported test CER. |
| `OCR_BATCH_SIZE` | `4` | Line crops decoded together. Lower it if the machine runs out of memory. |
| `OCR_TORCH_THREADS` | torch default | CPU threads used by torch for TrOCR. |
| `OCR_DEVICE` | `auto` | `auto` (CUDA when available, otherwise CPU), `cpu` or `cuda`. The device used is saved in each run (`stages.ocr.device`). |
| `OCR_PAGE_TIMEOUT_SECONDS` | `600` | Time limit for the OCR of one page. A page over it is marked failed and the other pages still count. The fault handler's 180 s default is too short for a dense page on a CPU. |
| `OCR_CONFIDENCE_THRESHOLD` | `0.60` | Lines with a TrOCR confidence below this are flagged `low_confidence`. Not calibrated yet (task 3.6): the flag is a hint for the reviewer and does not change the run status. |
| `OCR_BOX_PAD_X` | `0` | Padding added to the left and right of each detected line box before cropping, as a fraction of the box height. The usual 0.12 x height crop margin is added after it. Given boxes (`--gold-boxes`) are not padded. |
| `OCR_BOX_PAD_Y` | `0` | The same, at the top and bottom of the box. |
| `MIN_JAWI_LETTERS` | `10` | The OCR text must have at least this many Arabic-script letters, or the AI stages are skipped and the run fails with "does not look like Jawi text" (no OpenRouter credit spent). `0` turns the check off. |
| `MIN_JAWI_LETTER_SHARE` | `0.5` | At least this share of the letters OCR read must be Arabic script (an English page read by a Latin OCR fails). `0` turns it off. |
| `MIN_OCR_MEAN_CONFIDENCE` | `0.85` | Since 21 Dec 2026. The TrOCR model's mean line confidence over the upload must be at least this, or the AI stages are skipped and the run fails with "could not read this page with confidence" (in Malay: "Sistem tidak dapat membaca tulisan pada halaman ini dengan yakin"). TrOCR only knows Jawi: on an English page it writes Jawi words it learned from Qalam, which pass the letter and dictionary checks, but it is unsure (an English poster: 0.63; the Qalam pages 1950_07_003 and 1950_07_004: 0.994). Only judged for the `trocr` provider. Each run keeps the value in `stages.ocr.jawi_check.ocr_mean_confidence`; if a readable Qalam page is ever stopped, read that value and lower the limit (1950_07_001, a 150 DPI scan with only 23 letters read, stopped at 0.72, is unreadable rather than a reason to lower it). Since 22 Dec 2026 the same limit is also applied to each page: a page below it beside pages above it is named in "Status semakan" and the run ends `needs_review` (`stages.ocr.scan_check`), because the mean over the whole upload hides it. `0` turns both off. |
| `MIN_SCAN_DPI` | `200` | Since 19 Dec 2026. A scan below this resolution makes the run end `needs_review` ("Perlu disemak", with a Malay reason), never `completed`; the run and its outputs go ahead. 200 is half the 400 DPI the TrOCR model and line detector were trained on. For a PDF the DPI is that of the scanned image on the page, not the 400 DPI it is rendered at; a PNG or JPEG must be at least `MIN_SCAN_DPI` x 8.27 in (A5) on its long side, 1654 px at the default. Values are kept in `stages.render.scan_resolution` and `stages.ocr.scan_check`. Not applied to the `fixture` provider. A page with fewer than `MIN_JAWI_LETTERS` Jawi letters is flagged the same way. `0` turns the resolution check off. |
| `MIN_DICTIONARY_COVERAGE` | `0.3` | At least this share of the words must be found by the Method B dictionary (catches Jawi letters that form no words; it does not catch the real-looking Qalam words TrOCR writes for an English page, which `MIN_OCR_MEAN_CONFIDENCE` catches: the English poster of 21 Dec 2026 had 85% coverage). Cautious and not yet calibrated: each run keeps the measured values in `stages.ocr.jawi_check`, so read them from a real Qalam page and a non-Qalam page in the rehearsal before changing it. `0` turns it off. |
| `STORAGE_BACKEND` | `local` | `supabase`: Supabase is the only store (files in its private bucket, run records in its tables; the UAT setting since 18 Dec 2026). This sends the scans and the manuscript text to Supabase, and setting it is the explicit permission for that. Needs `SUPABASE_URL`, `SUPABASE_SECRET_KEY` and `supabase/schema.sql` run once more (it adds the `record` and `events` columns and the bucket). `local`: the `STORAGE_DIR` folder is the store. Any other value stops the server at the first request. |
| `SUPABASE_BUCKET` | `qalam` | The private Storage bucket used with `STORAGE_BACKEND=supabase`. `supabase/schema.sql` creates `qalam`. |
| `STORAGE_DIR` | `storage` | With `STORAGE_BACKEND=local`, the folder for uploads, page copies, OCR output and run records. With `supabase`, only the UAT task log (`uat_log/`) is written here. It is listed in `.gitignore`. The full page images OCR reads are rendered into a temporary folder per run and deleted when the run ends, in both modes. |
| `JOB_WORKERS` | `1` | Number of uploaded documents processed at the same time. Extra uploads wait, and the page shows each waiting user their place and an estimated wait. |
| `MAX_QUEUED_RUNS` | `10` | Uploads waiting or running at once. One more is refused with `503` and a Malay "Sistem sedang sibuk" message, and nothing is stored. |
| `RUN_SECONDS_ESTIMATE` | `150` | Seconds one run is assumed to take for the wait estimate, until this server has finished a run of its own; then the average of the last 10 runs is used. |

`python run_server.py` reloads when a file changes, which fails a running job. Use `python run_server.py --no-reload` for a live session, and `python run_server.py --tunnel` for the hands-on UAT through a Cloudflare quick tunnel (no reload, `127.0.0.1` only, `LIVE_EVENTS=false`, refuses to start without `ACCESS_PASSWORD`). `--port` and `--host` change the address. Step-by-step guide for Windows: [UAT_TUNNEL.md](UAT_TUNNEL.md).

Run the backend as a single process (the default for `python run_server.py` and plain `uvicorn`). Runs are kept in the memory of the process that started them, so several worker processes would not see each other's runs. A run that is in progress when the server stops or reloads is reported as `failed`: when the server starts again it marks every saved run that was still `pending` or `running` as `failed` ("The server restarted before this run finished."), so "Dokumen terdahulu" does not show it as in progress forever, and copies the final status to Supabase when that is on. With `--tunnel` (or `--keep-awake`), Windows is asked not to sleep while the server runs; closing the lid can still put the laptop to sleep unless the power settings say "Do nothing" on lid close.

**Fixture provider file names.** For an upload named `1950_07_002.pdf`, page 1 is read from `1950_07_002_1.txt` (or `1950_07_002_p1.txt`), page 2 from `1950_07_002_2.txt`, and so on. A one-page upload such as `1950_07_002_1.png` may also use `1950_07_002_1.txt`. Each non-empty line of the file becomes one OCR line.

**Trying an upload from the browser.** Start the backend, open http://localhost:8000, keep the "Upload scan (PDF / image)" tab, choose or drop a file and press Run Pipeline. The page follows the run's event stream and shows page rendering, the OCR text with its mean confidence, the agents, the output checks and the run status (`completed`, `needs_review` or `failed`) with the run ID. A one-page article takes about 2 to 3 minutes on the laptop GPU. The "Paste Jawi text" tab runs only the agents on pasted text.

**Trying an upload from the command line.**

```bash
curl -F "file=@data/input/jawi_image_data/1950_07_002_1.png" http://localhost:8000/api/documents
curl http://localhost:8000/api/runs/<run_id>
curl -N http://localhost:8000/api/runs/<run_id>/events
```

## Romanisation Method B Dictionary

Method B needs a Jawi to Rumi lookup table built from `mesolitica/jawi-ms-en` (HuggingFace). No license is declared on that dataset card; the gathering repository (`malaysia-ai/malaysian-dataset`) is Apache-2.0 and the text is derived from Wikipedia. The files are stored under `data/`, which is gitignored.

```bash
mkdir -p data/method_b
curl -L -o data/method_b/wikipedia-1word.json https://huggingface.co/datasets/mesolitica/jawi-ms-en/resolve/main/wikipedia-1word.json
curl -L -o data/method_b/rumi-set.json https://huggingface.co/datasets/mesolitica/jawi-ms-en/resolve/main/rumi-set.json
curl -L -o data/method_b/jawi-set.json https://huggingface.co/datasets/mesolitica/jawi-ms-en/resolve/main/jawi-set.json
pip install wordfreq==3.1.1   # in requirements.txt; build time only
python scripts/build_romanisation_gold.py   # first, if data/gold/romanisation/train.jsonl is missing
python jawi_dictionary.py build
```

Use `python jawi_dictionary.py build --words-only` to skip the ~59MB phrase files.

Since 7 Dec 2026 the build also stores Malay and English word classes for the Rumi candidates, so Method B stops answering common Malay Jawi with English words (سوات suit for suatu). The Malay class is the Za'ba gold train-split Rumi vocabulary (`data/gold/romanisation/train.jsonl`, `--malay-vocab`; validation and test files are refused) plus words that `wordfreq` 3.1.1 (frozen 2021 data, works offline) finds more often in Malay than in English. The English class is words with Zipf frequency at least 3.0 in English and at least 0.5 higher than in Malay, outside the train vocabulary. Without `train.jsonl` the build warns and uses `wordfreq` only. `--no-word-classes` reproduces the earlier lookup. A lookup file without word classes still loads, with a warning, and behaves as before. The build report (`meta.word_classes`) records the class sizes, the train file's SHA-256 and the `wordfreq` version.

## Romanisation Method A Model

Method A runs `mesolitica/jawi-nanot5-small-malaysian-cased` (~358MB) locally with `transformers`. The weights download from HuggingFace on first use and are cached. Manuscript text is not sent to an external service for this step.

## Frontend Setup

The frontend is a static page (`frontend/index.html`) served by the FastAPI backend, so there is no separate frontend server and no install step. Start the backend and open:

```text
http://localhost:8000
```

Since 12 Dec 2026 the page needs no internet for its own look: the Tailwind CSS it uses is built into `frontend/vendor/tailwind.css` and the Scheherazade New font for Jawi is in `frontend/vendor/fonts/` (SIL Open Font License, licence files beside them). Since 17 Dec 2026 Latin text uses the device's own Arial or Helvetica (plain institutional look: white page, navy bar, square bordered boxes); the Inter files stay in that folder but the page no longer asks for them. To show the university logo in the banner, save the official file as `frontend/vendor/brand/logo.png` (about 160 px tall works); the folder is gitignored, so the logo is not published with the code, and without the file the banner shows the Jawi word Qalam instead. The login page shows it too: the access gate serves this one file, and `/assets/i18n.js`, before login. Only the LLM stages (OpenRouter) and the optional Supabase copy go online.

After adding or changing a class name in `index.html`, `login.html` or the frontend scripts, rebuild the CSS (needs Node.js, for this step only) and commit the result:

```bash
npx tailwindcss@3.4.19 -c frontend/tailwind.config.js -i frontend/tailwind.input.css -o frontend/vendor/tailwind.css --minify
```

`tests/test_frontend_assets.py` fails if the page uses a class that is not in the built file.

## Backend Setup

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Expected local URL:

```text
http://localhost:8000
```

## Supabase Setup

Required for the UAT, where Supabase is the only store (`STORAGE_BACKEND=supabase`). Without it the system runs on local storage only. See [DATABASE_SCHEMA.md](DATABASE_SCHEMA.md) for the four tables and the bucket.

1. Create a Supabase project in an organization where you are Owner or Admin (otherwise the API keys are hidden). Region: Southeast Asia (Singapore).
2. In the project, open SQL Editor > New query, paste the whole of `supabase/schema.sql`, and click Run. A project set up before 18 Dec 2026 must run it once more: it adds the `record` and `events` columns of `pipeline_runs` and the private bucket `qalam`, and changes nothing else.
3. Copy the Project URL (Connect dialog) and a secret key (Project Settings > API Keys, starts with `sb_secret_`) into `.env` as `SUPABASE_URL` and `SUPABASE_SECRET_KEY`. Never commit them and never put the secret key in frontend code.
4. Add `STORAGE_BACKEND=supabase` to `.env` to make Supabase the only store.
5. Run `python scripts/supabase_check.py`. It prints "Connection OK", the row count of each table and, with `STORAGE_BACKEND=supabase`, "Main store OK" with the private bucket.
6. Optional, local mode only: `python scripts/supabase_check.py --backfill` copies the runs already saved under `storage/` to the tables (rows only; they are not opened from the history list in Supabase mode).

Keep rehearsal runs out of the UAT history: the history list shows every run in the project. Either use a second free Supabase project for rehearsals (swap `SUPABASE_URL` and `SUPABASE_SECRET_KEY` in `.env`), or empty the tables (`truncate public.documents cascade;` in the SQL Editor) and the `qalam` bucket (Storage) after the last rehearsal. Both delete nothing else, but the second cannot be undone.

A free Supabase project is paused after a week without use. Open the dashboard the day before a session; a paused project makes every upload answer `503` "Storan dalam talian tidak dapat dihubungi", and preflight reports it as `FAIL`. The free plan stores 1 GB of files: an upload keeps its original (at most `MAX_UPLOAD_MB`) and one JPEG of a few hundred KB per page, so a UAT session uses far less.

### Morning check before a session

`python scripts/preflight.py` (with the server already running) checks everything a participant depends on and prints `PASS`, `WARN` or `FAIL` per item: session password, storage folder and free disk, page and queue limits, the evaluated OCR weights and the GPU, Method A and Method B on one Jawi word, the OpenRouter key (`GET /api/v1/key`) and one tiny live request through the configured model (`402` means no credit), Supabase (with `STORAGE_BACKEND=supabase`: the tables, the new columns and a private bucket, `FAIL` when any is missing or the project is paused; with `local`: the optional copy, as a `WARN` that the UAT should use Supabase), and the running server (password gate on, polling mode, queue). `--public-url https://<words>.trycloudflare.com` also checks the tunnel from outside. `--offline` skips OpenRouter and `--quick` skips loading the models. It exits with 1 when anything fails, and never prints a key or sends manuscript text.
7. Start the server, upload a page, and check Table Editor in Supabase: one new row in `documents` and `pipeline_runs` (with `record` filled), seven in `stage_results`, and in Storage > `qalam` the original and one JPEG per page.

In local mode, to stop copying without removing the key, set `SUPABASE_DISABLED=true` (with `STORAGE_BACKEND=supabase` it stops the server from starting instead).

## OCR Dependency Setup

Install the required OCR/preprocessing dependencies in the backend environment:

```bash
pip install torch opencv-python pymupdf pillow
```

For Tesseract baseline testing:

1. Install Tesseract on the machine.
2. Install Malay/Jawi-related trained data where available.
3. If `tesseract` is not on PATH, set `TESSERACT_CMD` in `.env` to the full path of the executable, for example `C:\Program Files\Tesseract-OCR\tesseract.exe`.

The VLM OCR baseline (`ocr_llm.py`) uploads the page image to OpenRouter. It is off by default and runs only when `ALLOW_EXTERNAL_MANUSCRIPT_API=true`.

For fine-tuning OCR:

1. Use Google Colab when GPU is needed.
2. Keep model checkpoints versioned separately from raw manuscript files.
3. Export the selected model checkpoint path into `OCR_MODEL_PATH`.

### Fine-tuned OCR Models

The fine-tuned TrOCR model and the YOLO line detector stay on Google Drive and are not committed (`models/` and `*.pt` are in `.gitignore`). Copy them into the repository like this:

```text
models/
  trocr_v2/                  the TrOCR v2 model folder (the evaluated recogniser)
    config.json
    generation_config.json
    model.safetensors
    preprocessor_config.json and the tokenizer files written by processor.save_pretrained
  yolo/
    qalam_lines_v2_e200.pt   the line detector, YOLOv8s trained 200 epochs at imgsz 1280 (the evaluated detector)
```

Then set `OCR_MODEL_PATH=models/trocr_v2`, `LINE_DETECTOR_PATH=models/yolo/qalam_lines_v2_e200.pt` and `LINE_DETECTOR_IMGSZ=1280` in `.env` (`.env.example` already has the two detector lines). This pair gives 8.68% matched-line CER on the locked test pages; see `ocr_training/README.md` for the other setups. The v1 models (`models/trocr_v1`, `models/yolo/qalam_lines_cpu25.pt` at imgsz 960) still work and remain the code defaults when the variables are unset. Uploads now use the `trocr` provider, and PDF pages are rendered at 400 DPI, the resolution both models were trained on (leave `PDF_RENDER_DPI` unset). A PNG or JPEG upload is not rescaled, so it should be a scan at about 400 DPI; at a much lower resolution the line boxes and crops differ from what the models saw in training. When unset, `LINE_DETECTOR_PATH` falls back to the v1 detector and `LINE_DETECTOR_IMGSZ` to 960, so set both. Install `ultralytics` and `transformers` from `requirements.txt`. Both models load from local files only and are loaded once, on the first uploaded page, so the first page takes longer.

If a model file is missing, uploads return `503` with the missing path. Set `OCR_PROVIDER=tesseract` to run the baseline instead.

**Licence of the line detector library.** `ultralytics` (used to load and run the YOLO line detector) is licensed under AGPL-3.0. Running it locally for this FYP prototype and its evaluation is fine. If the application were distributed, or offered to other people as a network service, AGPL-3.0 would require making the complete source of the application available under the same licence, unless an Ultralytics Enterprise licence is obtained. Check this with the supervisor before any deployment beyond the local demo. The other OCR dependencies (`transformers`, `torch`, OpenCV, PyMuPDF) are not affected by this note; PyMuPDF has its own AGPL-3.0 or commercial licence terms.

### Page-level OCR Evaluation

`scripts/eval_page_cer.py` runs the full TrOCR provider (detector, reading order, crops, recogniser) on the full-resolution page PNGs of the locked test articles and compares the result with the Label Studio export:

```bash
python scripts/eval_page_cer.py --export exports/<label_studio_export>.json --pages-base <dataset folder with <article>/pages/page_NN.png>
```

The page PNGs should be the 400 DPI renders used for training, which is also the DPI an upload is rendered at for `trocr`. `--page-dpi` (default 400) is recorded in the JSON together with the DPI stored in the PNG files, and the script warns when they differ. It runs on CPU by default so the seconds per page are comparable. `--limit 2` evaluates two pages for a quick check. Results go to `ocr_training/results/page_eval_v1/`: `page_eval_greedy.json` (metrics only, can be committed), `page_eval_greedy.csv` and `predictions_greedy.jsonl` (texts, ignored by git).

`--split val` evaluates the validation articles instead (chosen by the training rule, `trocr_dataset.split_articles`, from the same export), so settings can be tuned without looking at the test set; its files get a `_val` suffix. `--pad-x` and `--pad-y` override `OCR_BOX_PAD_X` and `OCR_BOX_PAD_Y` for the run and are recorded in the JSON. The file names do not include the padding, so give each setting its own `--out-dir`.

`--gold-boxes` skips the detector and sends the hand-drawn Label Studio boxes, in gold reading order (the reviewed order when there is one, otherwise annotation order), through the same crop and TrOCR path. It loads only TrOCR. Comparing it with the default run separates recognition error from detection and reading-order error. The JSON then has `"boxes": "gold"` (the default run has `"boxes": "detected"`) and the files are named `page_eval_greedy_gold_boxes.*`, so the detector run is not overwritten.

**Gold reading order.** Page CER and the reading-order metric (`order.kendall_tau` per page, `order_kendall_tau` overall: Kendall tau between the predicted and the gold order of the matched lines) compare against the gold reading order. By default that is the region order of the Label Studio export, which is wrong on some pages because boxes added late are appended at the end. To correct it:

```bash
python scripts/make_order_sheets.py --export exports/<label_studio_export>.json --pages-base <dataset folder>
```

This writes one downscaled page per test page to `ocr_training/review/` (ignored by git) with the gold boxes numbered from 0 in their current order, and `test_reading_order.template.json`. Copy the template to `ocr_training/splits/test_reading_order.json`, reorder the indices of the pages that are wrong and delete the pages that are already right. The evaluation picks the file up automatically (`--reading-order` to point elsewhere), records `"gold_order": "reviewed"` or `"export"` per page, and refuses an order that does not list every gold line once. Re-running `make_order_sheets.py` then also draws the reviewed order as a path through the boxes. The indices depend on the export, so redo the file if the test pages are re-annotated.

Each page and the overall summary have an `errors` breakdown. The categories can overlap, so they are not meant to add up:

| Key | Meaning |
| --- | --- |
| `recognition` | Matched lines only: edits, gold characters and CER. This is the recognition error on the lines the detector found. |
| `length_mismatch.longer`, `.shorter` | Matched lines whose prediction is more than 15% longer or shorter than the gold line: line count and their edits. |
| `repeated_run` | Predicted lines with a run of 5 or more identical characters that their gold line does not contain (a typical decoding loop). An extra line is compared with empty gold. |
| `extra.overlaps_gold`, `.no_gold_overlap` | Predicted lines with no IoU 0.5 match: those that touch a gold box (usually a split or badly placed line) and those that touch none (usually noise, rules or images). `edits` is their character count. |
| `missed.partly_covered`, `.not_detected` | Gold lines with no IoU 0.5 match: those that some prediction touches and those that no prediction touches. `edits` is their character count. |

`recognition.edits` plus all `extra` and `missed` edits equals the matched-line CER edits.

## Run Commands

```bash
# Start backend
cd backend
uvicorn main:app --reload

# Start frontend
cd frontend
npm run dev

# Run the tests (from the repository root)
pytest
python scripts/test_summary.py --out docs/test_results.md   # results per level (unit, integration, system)
```

## Optional Docker Deployment

Docker is optional for this FYP prototype. Add it only after the local version works.

Suggested services:

- `backend`: FastAPI app.
- `frontend`: React app.
- Supabase remains hosted through Supabase.

Example future command:

```bash
docker compose up --build
```

## Demo Checklist

Before the demo:

- `.env` exists locally and contains required keys.
- Supabase tables exist.
- Supabase storage bucket exists.
- Backend starts successfully.
- Frontend starts successfully.
- OCR model path is configured or baseline mode is clearly labelled.
- 1-3 clear demo samples are prepared.
- Gold-standard references exist for demo samples where metrics will be shown.
- External LLM/VLM use is enabled only if allowed (`ALLOW_EXTERNAL_MANUSCRIPT_API=true`). For an offline demo, set `APP_MODE=demo_mock`.
- Low-confidence and failure examples are prepared if showing error handling.

Demo flow:

1. Upload selected Jawi image/PDF.
2. Run OCR.
3. Show OCR confidence, accuracy, and CER.
4. Run full agent pipeline.
5. Show romanisation, translation, summary, and extracted knowledge.
6. Submit validation review.
7. Show stored result or status in Supabase-backed UI.

## Rollback Plan

| Problem | Rollback |
| --- | --- |
| New OCR model performs worse | Use previous checkpoint and label result clearly. |
| LLM provider fails | Failed calls are retried automatically. If the provider stays down, set `APP_MODE=demo_mock` to demonstrate the flow with mock output. |
| Supabase schema change breaks API | Revert schema migration and align `DATABASE_SCHEMA.md`. |
| Frontend demo breaks | Use backend API responses or prepared screenshots only as last resort. |
| External API privacy concern | Disable external manuscript API by setting `ALLOW_EXTERNAL_MANUSCRIPT_API=false`. |

## Troubleshooting

| Issue | Possible Cause | Fix |
| --- | --- | --- |
| Upload fails with `400` | The content is not a PDF, PNG or JPEG. The type is read from the file content, not its name. | Upload a real PDF, PNG or JPEG. |
| Upload fails with `413` | File larger than `MAX_UPLOAD_MB`, or more pages than `MAX_UPLOAD_PAGES`. | Upload one article at a time, or raise the limit. |
| Upload fails with `422` | The PDF or image is damaged or password protected. | Export the file again. |
| Run ends as `failed` with "No OCR text was produced" | The OCR provider returned nothing: Tesseract was not found, or no fixture file matches the upload name. | Read the `error` field of the run. Set `TESSERACT_CMD`, or check `OCR_FIXTURE_DIR` and the fixture file names. |
| Run is `failed` with "The server restarted" | The backend stopped or reloaded while the run was in progress. | Upload the document again. |
| OCR returns empty text | Image unreadable or preprocessing failed. | Try clearer scan or manual reference. |
| OCR confidence is low | Scan quality or model limitation. | Mark for review and avoid treating downstream output as final. |
| API returns `503` on `/api/pipeline/run` | `OPENROUTER_API_KEY` is missing, or `ALLOW_EXTERNAL_MANUSCRIPT_API` is not `true`. | Set both in `.env` and restart the backend, or set `APP_MODE=demo_mock` for a mock demo. |
| API returns `400` "model is not allowed" | The requested model is not in `OPENROUTER_ALLOWED_MODELS`. | Add the model ID to `OPENROUTER_ALLOWED_MODELS` and restart the backend. |
| API returns `413` | `jawi_text` is longer than `MAX_TEXT_CHARS`. | Send a shorter excerpt or raise `MAX_TEXT_CHARS`. |
| Browser blocks the request (CORS) | The frontend origin is not in `CORS_ALLOWED_ORIGINS`. | Add the origin and restart the backend. |
| "Tesseract executable not found" | Tesseract is not on PATH and `TESSERACT_CMD` is empty. | Set `TESSERACT_CMD` in `.env`. |
| LLM/API call fails during a run | Rate limit or provider outage. | The stage is retried up to 2 times. If it still fails, the stage is marked incomplete; run the pipeline again later. |
| "Kredit perkhidmatan AI telah habis" or "OpenRouter API error 402/401/403" | No OpenRouter credit left, or the key is wrong or revoked. | Not retried. Top up the credit or fix `OPENROUTER_API_KEY` in `.env`, restart the server, and upload again. |
| An OCR page is marked failed with "Stage exceeded ... timeout" | The page took longer than `OCR_PAGE_TIMEOUT_SECONDS` (default 600), usually on a CPU-only laptop. | Raise `OCR_PAGE_TIMEOUT_SECONDS` in `.env`, or run OCR on a GPU (`stages.ocr.device` shows which one ran). |
| Knowledge extraction JSON invalid | LLM output did not follow schema. | One repair call is made automatically. If it still fails, the stage is marked incomplete for human review. |
| Supabase write fails | Invalid key, table missing, network issue. | Check Supabase URL, keys, schema, and logs. |
| Uploads and the history list answer `503` "Storan dalam talian tidak dapat dihubungi" | `STORAGE_BACKEND=supabase` and Supabase cannot be reached after three attempts: no internet, a paused free project, a wrong key, or `schema.sql` not run again after 18 Dec 2026. | Open the Supabase dashboard (resume the project if paused), run `python scripts/supabase_check.py`, then `python scripts/preflight.py`. A run that was already going finishes and is saved when Supabase is back (`GET /api/health` shows `unsaved_runs`). |
