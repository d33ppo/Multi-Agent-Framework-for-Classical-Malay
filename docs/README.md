# Multi-Agent Framework for Classical Malay Understanding and Knowledge Extraction

## Short Description

This Final Year Project prototype processes selected scanned Jawi documents from Majalah Qalam, especially scanned image/PDF material from 1950-1969. The project improves Jawi OCR using manually prepared ground-truth data and then applies a multi-agent pipeline to produce romanisation, modern Malay translation, summary, and structured knowledge extraction.

## Problem Summary

Generic OCR tools perform poorly on Classical Malay Jawi documents because of scan quality, typography variation, Arabic-based characters, and Malay-specific Jawi letters. Weak OCR output causes downstream NLP agents to produce unreliable romanisation, translation, summaries, and extracted knowledge. The system therefore treats OCR improvement as the first major requirement before higher-level language understanding.

## System Features

| Feature | Description |
| --- | --- |
| Document upload | Accepts selected scanned Jawi image/PDF documents. |
| Preprocessing | Validates file type and prepares image/PDF pages for OCR. |
| Fine-tuned OCR | Extracts Jawi text using a custom OCR model trained with manual ground truth. |
| OCR benchmarking | Compares fine-tuned OCR against Tesseract and VLM-based OCR using accuracy and CER. |
| Multi-agent processing | Runs romanisation, translation, summarisation, and knowledge extraction. |
| Structured output | Displays and stores OCR text, romanised text, modern Malay translation, summary, entities, topics, and notes. |
| Human validation | Allows reviewer corrections against gold-standard references. |

## Multi-Agent Workflow

```mermaid
flowchart LR
    A[Upload Jawi PDF/Image] --> B[Preprocessing]
    B --> C[Fine-tuned OCR]
    C --> E[Romanisation: Method A neural + Method B dictionary]
    E --> GATE[Inter-Method Agreement Gate]
    GATE --> F[Translation Agent]
    F --> G[Summarisation Agent]
    F --> H[Knowledge Extraction Agent]
    G --> I[Structured Output]
    H --> I
    I --> J[Supabase Storage]
```

## Tech Stack

| Layer | Technology |
| --- | --- |
| Frontend | React |
| Backend | Python, FastAPI |
| OCR training and experiments | Python, Google Colab, PyTorch, OpenCV, PyMuPDF |
| Agent framework | LangChain |
| LLM access | OpenRouter or configured LLM APIs |
| Database and storage | Supabase |
| Deployment | Local prototype first, optional Docker later |

## Folder Structure

```text
project-root/
  backend/                 # Planned FastAPI backend
  frontend/                # Planned React frontend
  data/                    # Local development inputs/outputs
  notebooks/               # OCR training and experiment notebooks
  tests/                   # Unit, integration, and failure-case tests
  docs/                    # FYP documentation set
```

## Setup Guide

1. Create a Python virtual environment for the backend.
2. Install backend dependencies such as FastAPI, Uvicorn, OCR libraries, LangChain, and Supabase client.
3. Configure `.env` using the variables listed in [DEPLOYMENT.md](DEPLOYMENT.md).
4. Set up the React frontend.
5. Configure Supabase tables using [DATABASE_SCHEMA.md](DATABASE_SCHEMA.md).
6. Prepare a small pilot dataset with manually verified gold-standard text.
7. Build the Method B romanisation dictionary (see [DEPLOYMENT.md](DEPLOYMENT.md#romanisation-method-b-dictionary)).
8. Copy the fine-tuned OCR models into `models/` and set `OCR_MODEL_PATH` (see [DEPLOYMENT.md](DEPLOYMENT.md#fine-tuned-ocr-models)). The models are not committed. Without them, uploads use the Tesseract baseline.

## Run Commands

```bash
# Backend
cd backend
uvicorn main:app --reload
# or, from the repository root: python run_server.py (reload), --no-reload (live session),
# --tunnel (hands-on UAT through a Cloudflare quick tunnel, needs ACCESS_PASSWORD; see UAT_TUNNEL.md)
# Before a session, with the server running: python scripts/preflight.py (PASS / WARN / FAIL per check)

# Frontend
cd frontend
npm install
npm run dev

# Method B dictionary (one-off, after downloading source files and building the Za'ba gold set)
python jawi_dictionary.py build                    # needs wordfreq; reads data/gold/romanisation/train.jsonl
python jawi_dictionary.py coverage data/ground_truth/*.txt
python scripts/compare_method_b_english.py         # before/after of the English-word filter, train + validation only

# Offline stage evaluation metrics
python stage_metrics.py romanisation eval/romanisation.jsonl
python stage_metrics.py verify-references          # locked references vs ocr_training/results/references_sha256.txt
python stage_metrics.py knowledge eval/knowledge.jsonl   # rows without "gold" use data/gold/references/<id>.json
python stage_metrics.py rubric eval/translation_rubric.csv

# Downstream evaluation (pre-registered design of 5 Dec 2026): outputs under data/downstream_eval/<split>/
python scripts/eval_downstream.py generate --split validation --overwrite   # dry run
python scripts/eval_downstream.py generate --split test                     # once, from a clean checkout
python scripts/eval_downstream.py generate --split train --articles <ids> --conditions C1,C2 --no-passages
python scripts/eval_downstream.py sheets --run-dir data/downstream_eval/validation --pilot   # layout check only (raters do no pilot)
python scripts/eval_downstream.py sheets --run-dir data/downstream_eval/test --raters zaba,hasnoor --backup zaba2   # one blind .xlsx sheet per rater: 8 items, one meaning score + NAME tick, about 10 minutes
python scripts/eval_downstream.py add-raters --run-dir data/downstream_eval/test --names friend1 --group peer   # more raters later, same items
python scripts/eval_downstream.py merge --run-dir data/downstream_eval/test    # once, after the deadline (QATD amendment of 12 Dec 2026)
python scripts/eval_downstream.py report --run-dir data/downstream_eval/test --run-dir data/downstream_eval/train
# A live generate run uses only the pinned model (llm_config.DEFAULT_MODEL, so leave OPENROUTER_MODEL unset or equal
# to it), first checks that OpenRouter answers with that model id, and stops without saving anything at the first
# stage that does not complete (stops are listed in data/downstream_eval/aborted_runs.jsonl).

# Page-level OCR evaluation of the TrOCR provider on the locked test articles
python scripts/eval_page_cer.py --export exports/<label_studio_export>.json --pages-base <dataset folder>

# Tests
pytest                                  # everything; no test uses the network
pytest -m system                        # only the system tests (also: -m unit, -m integration)
python scripts/test_summary.py --out docs/test_results.md   # table per test level for the report
```

The current repository also contains an earlier lightweight Python pipeline. For the final prototype, the target architecture is the React + FastAPI + Supabase pipeline documented here.

## Documentation Links

| Document | Purpose |
| --- | --- |
| [PRD.md](PRD.md) | Product requirements, scope, metrics, and assumptions. |
| [SAD.md](SAD.md) | System architecture and agent failure handling. |
| [AGENTS.md](AGENTS.md) | Rules for Codex and AI coding agents. |
| [CLAUDE.md](CLAUDE.md) | Rules for Claude Code. |
| [DATABASE_SCHEMA.md](DATABASE_SCHEMA.md) | Supabase table design. |
| [API_SPEC.md](API_SPEC.md) | Backend API routes and examples. |
| [QATD.md](QATD.md) | QA plan and test cases. |
| [DEVIATIONS.md](DEVIATIONS.md) | Where the built system differs from the Academic Project 1 report, and why. |
| [TASKS.md](TASKS.md) | Implementation task breakdown. |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Local deployment and demo checklist. |
| [UAT_TUNNEL.md](UAT_TUNNEL.md) | Hands-on UAT: start the server with a session password and a Cloudflare quick tunnel on Windows (Malay and English). |

## Testing Guide

Testing should cover:

- OCR output and CER calculation.
- OCR benchmarking against Tesseract and VLM-based OCR.
- Agent output format and confidence/uncertainty fields.
- API endpoint validation.
- Supabase record creation.
- Failure cases such as invalid JSON, failed LLM/API calls, unreadable scans, and low OCR confidence.

## Demo Guide

For the FYP demo:

1. Upload a clear scanned Jawi sample.
2. Show preprocessing and OCR output.
3. Show OCR benchmark result and CER.
4. Run the full agent pipeline.
5. Display original OCR text, romanisation, translation, summary, and extracted knowledge.
6. Submit a human validation review.
7. Show stored records in Supabase.

## Prototype Limitations

- The final dataset size is still subject to supervisor or library collaborator confirmation.
- The prototype targets selected Majalah Qalam samples, not all Jawi archives.
- OCR performance may vary strongly by scan quality and typography.
- LLM outputs require validation because OCR errors can cause hallucination or mistranslation.
- The system is a local FYP prototype, not a production digital archive.

## Future Work

- Expand dataset coverage after supervisor approval.
- Improve OCR model accuracy beyond the 90% accuracy / 10% CER target.
- Add better Jawi-specific language model constraints.
- Add a richer human review interface.
- Add Docker deployment if required for demonstration.
