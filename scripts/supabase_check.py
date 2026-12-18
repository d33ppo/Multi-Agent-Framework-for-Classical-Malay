"""
Check the Supabase connection, and optionally copy every saved local run to Supabase.

    python scripts/supabase_check.py              # prove the URL, key and 4 tables work; prints row counts
    python scripts/supabase_check.py --backfill   # also copy all runs saved under storage/ (safe to repeat)

With STORAGE_BACKEND=supabase it also checks what the main store needs: the record and events
columns of pipeline_runs and a private Storage bucket (SUPABASE_BUCKET, default "qalam"), all made
by supabase/schema.sql. A backfill then copies the old local runs' table rows only, for the report;
they are not opened from the history list, which reads runs saved with their full record.

Reads SUPABASE_URL and SUPABASE_SECRET_KEY from .env. Never prints the key.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from document_storage import LocalStorage, storage_backend  # noqa: E402
from job_runner import RUN_ID_PATTERN  # noqa: E402
from llm_text_runtime import external_api_allowed  # noqa: E402
from supabase_sync import SupabaseError, SupabaseMirror  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backfill", action="store_true", help="copy every saved local run to Supabase")
    args = parser.parse_args(argv)

    mirror = SupabaseMirror()
    if not mirror.enabled:
        print("Supabase is not configured: set SUPABASE_URL and SUPABASE_SECRET_KEY in .env.")
        return 1
    print(f"Supabase project: {mirror.url}")
    try:
        counts = mirror.check()
    except (SupabaseError, OSError) as exc:
        print(f"FAILED: {exc}")
        print("Check the URL and key in .env, and that supabase/schema.sql was run in the SQL Editor.")
        return 1
    print("Connection OK. Rows per table: " + ", ".join(f"{table} {count}" for table, count in counts.items()))
    if storage_backend() == "supabase":
        from supabase_store import build_supabase_store

        try:
            result = build_supabase_store()[1].check()
        except (SupabaseError, OSError, ValueError) as exc:
            print(f"FAILED: {exc}")
            return 1
        bucket = result["bucket"]
        if bucket["public"]:
            print(f"FAILED: bucket '{bucket['bucket']}' is public. Make it private in Supabase > Storage.")
            return 1
        print(f"Main store OK (STORAGE_BACKEND=supabase): private bucket '{bucket['bucket']}', "
              "pipeline_runs has the record and events columns, and a test file was written, read back and deleted. "
              "Scans and manuscript text are kept in Supabase.")
    else:
        print("Manuscript text is copied: " + ("yes" if external_api_allowed() else "no (ALLOW_EXTERNAL_MANUSCRIPT_API is not true)"))

    if args.backfill:
        storage = LocalStorage()
        copied = failed = 0
        for key in storage.list("runs/"):
            parts = key.split("/")
            if len(parts) != 3 or parts[2] != "run.json" or not RUN_ID_PATTERN.match(parts[1]):
                continue
            try:
                mirror.push_run(json.loads(storage.load(key))["record"])
                copied += 1
            except Exception as exc:  # noqa: BLE001 - report every run, keep going
                failed += 1
                print(f"  {parts[1]}: {exc}")
        print(f"Backfill: {copied} run(s) copied, {failed} failed.")
        print("Rows per table now: " + ", ".join(f"{t} {c}" for t, c in mirror.check().items()))
        return 1 if failed else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
