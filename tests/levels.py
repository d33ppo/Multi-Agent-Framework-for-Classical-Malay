"""
Test level of every test file, for the AP2 report's testing section and `pytest -m <level>`.

- unit: one module or function on its own, with its inputs made in the test (romaniser, gate,
  fault handler, output checks, metrics, OCR preprocessing, error messages, Markdown renderer).
- integration: several real modules working together behind a fake edge: the API routes with
  the job runner and storage, LangChain with a faked OpenRouter HTTP request, the Supabase copy
  with a faked PostgREST, the password gate, export, review and history.
- system: the whole system as a user meets it, only through HTTP: log in, upload, follow the
  run, read the result, export, review, log out; several users at once; failures injected on
  the way (tests/test_system.py). Only OCR (fixture text), OpenRouter (faked HTTP) and the
  romanisation models (small stand-ins) are replaced, because they need a GPU, the internet or
  a paid key.

Since 18 Dec 2026 one browser journey is automated too (tests/test_browser_smoke.py, headless
Chromium against a mock server, skipped without Node.js and Playwright). The phone test through
the tunnel and the UAT itself are not automated; QATD.md records them.
"""

LEVELS = {
    "unit": (
        "test_documents.py",
        "test_downstream_eval.py",
        "test_frontend_markdown.py",  # runs the Node unit tests of the frontend scripts
        "test_knowledge_validation.py",
        "test_method_b_english.py",
        "test_ocr_training_scripts.py",
        "test_ocr_trocr.py",
        "test_output_checks.py",
        "test_retry.py",
        "test_romanisation_eval.py",
        "test_romanisation_gate.py",
        "test_romanisation_neural.py",
        "test_stage_scoring.py",
    ),
    "integration": (
        "test_access_gate.py",
        "test_frontend_assets.py",
        "test_hardening.py",
        "test_input_check.py",
        "test_langchain_chain.py",
        "test_pipeline.py",
        "test_preflight.py",
        "test_queue_and_recovery.py",
        "test_rehearsal_tools.py",
        "test_reviews.py",
        "test_run_export.py",
        "test_run_history.py",
        "test_scan_check.py",
        "test_supabase_store.py",
        "test_supabase_sync.py",
        "test_uat_log.py",
        "test_upload_jobs.py",
    ),
    "system": (
        "test_browser_server_down.py",  # the reader page with the server gone (skipped without Node + Playwright)
        "test_browser_smoke.py",  # the reader page in headless Chromium (skipped without Node + Playwright)
        "test_browser_switch_run.py",  # opening another document while one is processed (skipped without Node + Playwright)
        "test_system.py",
    ),
}

LEVEL_OF_FILE = {name: level for level, names in LEVELS.items() for name in names}


def level_of(file_name: str) -> str | None:
    return LEVEL_OF_FILE.get(file_name)
