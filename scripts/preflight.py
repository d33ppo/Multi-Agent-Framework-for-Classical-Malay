"""
Morning check before a hands-on UAT session: is everything the participants will need working?

    python scripts/preflight.py                      # all checks, with one tiny OpenRouter call
    python scripts/preflight.py --offline            # no OpenRouter call (key and credit not checked)
    python scripts/preflight.py --quick              # skip loading the OCR and romanisation models
    python scripts/preflight.py --public-url https://<words>.trycloudflare.com

Run it in the repository folder with the same .env (and STORAGE_DIR) as the server, after
starting `python run_server.py --tunnel`. Each line is PASS, WARN or FAIL; the exit code is 1
when anything FAILs. It sends no manuscript text anywhere and never prints a key or password.

What it checks: session password; storage folder and free disk; upload and queue limits; the UAT task log; the OCR
provider and its evaluated weights, and whether the GPU is used; Method B dictionary and Method A
model (one short Jawi word each); OpenRouter key, its spending limit and one tiny live request
("Reply with the word OK", no manuscript text) through the configured model; Supabase (the main
store with STORAGE_BACKEND=supabase: tables and a private bucket; otherwise the optional copy);
the running server (gate on, polling mode, queue); and, if given, the public tunnel address.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests  # noqa: E402

from llm_text_runtime import (  # noqa: E402
    OPENROUTER_BASE_URL,
    LLMTextRuntime,
    _get_int_env,
    default_model,
    env_value,
    live_config_problem,
)

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
MIN_PASSWORD_LENGTH = 8
DISK_WARN_GB = 2.0
DISK_FAIL_GB = 0.5
UAT_MAX_PAGES = 5
HTTP_TIMEOUT_SECONDS = 15
TEST_JAWI_WORD = "ايبو"  # "ibu": in every dictionary build, not manuscript text


@dataclass
class Check:
    name: str
    status: str
    detail: str


# ── Configuration and storage ─────────────────────────────────────────────

def check_password() -> Check:
    password = env_value("ACCESS_PASSWORD")
    if not password:
        return Check("Session password", FAIL, "ACCESS_PASSWORD is not set; `run_server.py --tunnel` will refuse to start.")
    if len(password) < MIN_PASSWORD_LENGTH:
        return Check("Session password", FAIL, f"ACCESS_PASSWORD is shorter than {MIN_PASSWORD_LENGTH} characters.")
    return Check("Session password", PASS, f"set ({len(password)} characters).")


def check_storage() -> list[Check]:
    from document_storage import LocalStorage

    root = Path(LocalStorage().root)
    checks = []
    try:
        root.mkdir(parents=True, exist_ok=True)
        probe = root / f".preflight-{uuid.uuid4().hex}"
        probe.write_bytes(b"ok")
        probe.unlink()
        checks.append(Check("Storage folder", PASS, f"{root} is writable."))
    except OSError as exc:
        checks.append(Check("Storage folder", FAIL, f"{root} is not writable: {exc}"))
        return checks
    free_gb = shutil.disk_usage(root).free / 1024 ** 3
    status = FAIL if free_gb < DISK_FAIL_GB else WARN if free_gb < DISK_WARN_GB else PASS
    checks.append(Check("Free disk", status, f"{free_gb:.1f} GB free on the storage drive."))
    return checks


def check_limits() -> list[Check]:
    from job_runner import job_workers, max_queued_runs

    pages = _get_int_env("MAX_UPLOAD_PAGES") or 5
    page_status = PASS if pages <= UAT_MAX_PAGES else WARN
    page_detail = f"MAX_UPLOAD_PAGES={pages}."
    if page_status == WARN:
        page_detail += f" Set it to 3 so one long PDF cannot hold the queue (the UAT article has 1 page)."
    from uat_log import uat_log_enabled

    log = (Check("UAT task log", PASS, "UAT_LOG=true: participant codes and task steps are logged.")
           if uat_log_enabled() else
           Check("UAT task log", WARN, "UAT_LOG is not true: the server-side task evidence will be missing."))
    return [
        Check("Page limit", page_status, page_detail),
        Check("Queue", PASS, f"JOB_WORKERS={job_workers()}, MAX_QUEUED_RUNS={max_queued_runs()}."),
        log,
    ]


# ── Models ────────────────────────────────────────────────────────────────

def check_ocr(load_models: bool) -> list[Check]:
    from ocr_providers import build_ocr_provider

    try:
        provider = build_ocr_provider()
    except Exception as exc:  # noqa: BLE001 - report any setup problem
        return [Check("OCR provider", FAIL, f"{type(exc).__name__}: {exc}")]
    if provider.name != "trocr":
        return [Check("OCR provider", WARN, f"'{provider.name}', not the evaluated TrOCR. Set OCR_MODEL_PATH in .env.")]
    checks = []
    info = provider.model_info()
    if info["evaluated"] is False:
        checks.append(Check("OCR provider", FAIL, "weights differ from the evaluated models: " + "; ".join(info["mismatches"])))
    else:
        checks.append(Check("OCR provider", PASS, f"TrOCR {info['trocr_path']} + {info['detector_path']}, evaluated weights."))
    if not load_models:
        return checks
    try:
        import torch

        cuda = torch.cuda.is_available()
        name = torch.cuda.get_device_name(0) if cuda else "none"
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("GPU", FAIL, f"torch could not be loaded: {exc}"))
        return checks
    device = env_value("OCR_DEVICE", "auto").lower()
    if cuda and device in ("auto", "cuda"):
        checks.append(Check("GPU", PASS, f"OCR runs on CUDA ({name})."))
    else:
        checks.append(Check("GPU", WARN, "OCR will run on the CPU: one page can take several minutes, so the queue grows fast. "
                                         "Check the NVIDIA driver and that OCR_DEVICE is auto or cuda."))
    return checks


def check_romanisation(load_models: bool) -> list[Check]:
    from romanisation_agent import default_dictionary, default_neural_romaniser

    checks = []
    try:
        started = time.time()
        text = default_dictionary().romanise(TEST_JAWI_WORD).text
        checks.append(Check("Method B dictionary", PASS if text.strip() else FAIL,
                            f"'{TEST_JAWI_WORD}' -> '{text}' ({time.time() - started:.1f} s)."))
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("Method B dictionary", FAIL, f"{type(exc).__name__}: {exc}"))
    if not load_models:
        return checks
    try:
        started = time.time()
        text = default_neural_romaniser().romanise(TEST_JAWI_WORD)
        checks.append(Check("Method A model", PASS if text.strip() else FAIL,
                            f"'{TEST_JAWI_WORD}' -> '{text}' ({time.time() - started:.1f} s, loads the model)."))
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("Method A model", FAIL, f"{type(exc).__name__}: {exc}. Without it every run is flagged for review."))
    return checks


# ── OpenRouter ────────────────────────────────────────────────────────────

def check_openrouter(offline: bool) -> list[Check]:
    problem = live_config_problem()
    if problem:
        return [Check("OpenRouter", FAIL, problem)]
    if offline:
        return [Check("OpenRouter", WARN, "not called (--offline): key, credit and model are unchecked.")]
    checks = []
    try:
        response = requests.get(
            f"{OPENROUTER_BASE_URL}/key",
            headers={"Authorization": f"Bearer {env_value('OPENROUTER_API_KEY')}"},
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        if response.status_code in (401, 403):
            return [Check("OpenRouter key", FAIL, f"refused ({response.status_code}). Make a new key and put it in .env.")]
        response.raise_for_status()
        data = response.json().get("data") or {}
        remaining = data.get("limit_remaining")
        usage_today = data.get("usage_daily")
        detail = f"accepted; used today ${usage_today:.4f}" if isinstance(usage_today, (int, float)) else "accepted"
        if remaining is None:
            checks.append(Check("OpenRouter key", PASS, detail + "; no spending limit on the key. Account credit is only "
                                                               "visible at openrouter.ai/settings/credits."))
        elif remaining < 1:
            checks.append(Check("OpenRouter key", WARN, detail + f"; only ${remaining:.2f} left on the key's limit."))
        else:
            checks.append(Check("OpenRouter key", PASS, detail + f"; ${remaining:.2f} left on the key's limit."))
    except (requests.RequestException, ValueError) as exc:
        checks.append(Check("OpenRouter key", WARN, f"key details not available ({type(exc).__name__}); the live call below still tests it."))
    model = default_model()
    try:
        started = time.time()
        reported = LLMTextRuntime(model=model).check_model()
        checks.append(Check("OpenRouter call", PASS, f"{model} answered in {time.time() - started:.1f} s (reported as {reported})."))
    except Exception as exc:  # noqa: BLE001 - 402 no credit, 401 key, network
        message = str(exc)
        hint = " Top up the credit." if "402" in message else " Check the key in .env." if "401" in message or "403" in message else ""
        checks.append(Check("OpenRouter call", FAIL, f"{type(exc).__name__}: {message[:300]}.{hint}"))
    return checks


# ── Supabase ──────────────────────────────────────────────────────────────

def check_supabase() -> Check:
    from document_storage import storage_backend
    from supabase_sync import SupabaseMirror

    try:
        backend = storage_backend()
    except ValueError as exc:
        return Check("Supabase store", FAIL, str(exc))
    if backend == "supabase":
        return check_supabase_store()
    mirror = SupabaseMirror()
    if not mirror.enabled:
        return Check("Supabase copy", WARN, "not configured: runs are kept in local storage only.")
    try:
        counts = mirror.check()
    except Exception as exc:  # noqa: BLE001
        return Check("Supabase copy", WARN, f"{type(exc).__name__}: {exc}. Runs still work and stay local; "
                                            "run `python scripts/supabase_check.py --backfill` afterwards.")
    return Check("Supabase copy", WARN, f"connected; pipeline_runs has {counts.get('pipeline_runs')} rows. "
                                        "STORAGE_BACKEND is local, so files and runs are kept on this computer "
                                        "and Supabase only gets a copy. Set STORAGE_BACKEND=supabase for the UAT.")


def check_supabase_store() -> Check:
    """STORAGE_BACKEND=supabase: the tables, the record/events columns and a private bucket must be there."""
    try:
        from supabase_store import build_supabase_store

        storage, store = build_supabase_store()
        result = store.check()
    except Exception as exc:  # noqa: BLE001 - every problem here stops uploads
        return Check("Supabase store", FAIL, f"{type(exc).__name__}: {exc}. Uploads will fail with a 503. "
                                             "Check SUPABASE_URL and SUPABASE_SECRET_KEY, run supabase/schema.sql, "
                                             "and open the Supabase dashboard in case the project is paused.")
    bucket = result["bucket"]
    if bucket["public"]:
        return Check("Supabase store", FAIL, f"bucket '{bucket['bucket']}' is PUBLIC: anyone with a link can read "
                                             "the scans. Make it private in Supabase > Storage.")
    return Check("Supabase store", PASS, f"main store; private bucket '{bucket['bucket']}', "
                                         f"pipeline_runs has {result['rows'].get('pipeline_runs')} rows.")


# ── Running server and tunnel ─────────────────────────────────────────────

def check_server(url: str) -> list[Check]:
    """The local server: running, password gate on, polling mode, queue. Logs in like a participant."""
    base = url.rstrip("/")
    session = requests.Session()
    try:
        health = session.get(f"{base}/api/health", timeout=HTTP_TIMEOUT_SECONDS)
    except requests.RequestException:
        return [Check("Server", FAIL, f"nothing answers at {base}. Start `python run_server.py --tunnel`, then run this again.")]
    checks = []
    if health.status_code == 401:
        login = session.post(f"{base}/api/login", timeout=HTTP_TIMEOUT_SECONDS,
                             # A code is required while UAT_LOG=true; this one is never a participant's.
                             json={"password": env_value("ACCESS_PASSWORD"), "participant": "PREFLIGHT"})
        if login.status_code != 204:
            return [Check("Server", FAIL, f"the gate is on but the .env password was refused ({login.status_code}): "
                                          "restart the server after changing ACCESS_PASSWORD.")]
        checks.append(Check("Server", PASS, f"{base} answers, and the session password gate is on."))
        health = session.get(f"{base}/api/health", timeout=HTTP_TIMEOUT_SECONDS)
    elif health.status_code == 200:
        checks.append(Check("Server", WARN, f"{base} answers WITHOUT a password: the gate is off. Use `run_server.py --tunnel`."))
    else:
        return [Check("Server", FAIL, f"{base}/api/health answered {health.status_code}.")]
    try:
        config = session.get(f"{base}/api/config", timeout=HTTP_TIMEOUT_SECONDS).json()
        if config.get("live_events") is False:
            checks.append(Check("Polling mode", PASS, "on (progress shows through the quick tunnel)."))
        else:
            checks.append(Check("Polling mode", FAIL, "live events are on: progress will not show through a quick tunnel. Use --tunnel."))
        queue = health.json().get("queue") or {}
        checks.append(Check("Queue now", PASS, f"{queue.get('unfinished', '?')} run(s) waiting or running."))
    except (requests.RequestException, ValueError) as exc:
        checks.append(Check("Server config", WARN, f"could not be read ({type(exc).__name__})."))
    return checks


def check_public_url(url: str) -> Check:
    try:
        response = requests.get(url.rstrip("/") + "/api/config", timeout=HTTP_TIMEOUT_SECONDS, allow_redirects=False)
    except requests.RequestException as exc:
        return Check("Tunnel address", FAIL, f"{url} cannot be reached ({type(exc).__name__}). Is window 2 (cloudflared) running?")
    if response.status_code == 401:
        return Check("Tunnel address", PASS, f"{url} reaches the server and asks for the password.")
    if response.status_code == 200:
        return Check("Tunnel address", FAIL, f"{url} opens WITHOUT a password. Stop the tunnel and restart with --tunnel.")
    return Check("Tunnel address", FAIL, f"{url} answered {response.status_code} (Cloudflare error: is window 1 running on port 8000?).")


# ── Main ──────────────────────────────────────────────────────────────────

def run_checks(args: argparse.Namespace) -> list[Check]:
    checks = [check_password(), *check_storage(), *check_limits()]
    checks += check_ocr(load_models=not args.quick)
    checks += check_romanisation(load_models=not args.quick)
    checks += check_openrouter(offline=args.offline)
    checks.append(check_supabase())
    if args.url:
        checks += check_server(args.url)
    if args.public_url:
        checks.append(check_public_url(args.public_url))
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="do not call OpenRouter")
    parser.add_argument("--quick", action="store_true", help="do not load the OCR and romanisation models")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="the local server (empty to skip)")
    parser.add_argument("--public-url", default="", help="the trycloudflare.com address, to check from outside")
    args = parser.parse_args(argv)

    print(f"Preflight {time.strftime('%Y-%m-%d %H:%M')}  (STORAGE_DIR={os.environ.get('STORAGE_DIR') or 'storage'})")
    checks = run_checks(args)
    width = max(len(check.name) for check in checks)
    for check in checks:
        print(f"[{check.status}] {check.name.ljust(width)}  {check.detail}")
    counts = {status: sum(check.status == status for check in checks) for status in (PASS, WARN, FAIL)}
    print(f"\n{counts[PASS]} pass, {counts[WARN]} warn, {counts[FAIL]} fail. "
          + ("Fix every FAIL before opening the session." if counts[FAIL] else "Ready, after reading any WARN."))
    return 1 if counts[FAIL] else 0


if __name__ == "__main__":
    sys.exit(main())
