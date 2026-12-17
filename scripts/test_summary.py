"""
Run the automated tests and print a table of results per test level, for the AP2 report.

    python scripts/test_summary.py                       # table on screen
    python scripts/test_summary.py --out docs/test_results.md

Levels come from tests/levels.py (unit, integration, system). The Node tests of the frontend
scripts (tests/*.js) run inside tests/test_frontend_markdown.py and count as its 2 unit tests. Run it on the laptop with
the full requirements (torch included), otherwise the TrOCR tests fail for that reason alone.
The table, the machine and the commit are written to --out so the report can cite them.
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.levels import level_of  # noqa: E402

ORDER = ("unit", "integration", "system")


def run_pytest(junit: Path) -> int:
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={junit}"]
    return subprocess.run(command, cwd=ROOT).returncode


def read_junit(junit: Path) -> tuple[dict, list[str]]:
    """Counts per level from a JUnit file, and the ids of the tests that failed."""
    counts = defaultdict(lambda: {"tests": 0, "passed": 0, "failed": 0, "skipped": 0, "files": set()})
    failed = []
    for case in ET.parse(junit).getroot().iter("testcase"):
        module = case.get("classname", "").split(".")
        file_name = next((f"{part}.py" for part in module if part.startswith("test_")), "")
        level = level_of(file_name) or "unclassified"
        row = counts[level]
        row["tests"] += 1
        row["files"].add(file_name)
        if case.find("failure") is not None or case.find("error") is not None:
            row["failed"] += 1
            failed.append(f"{file_name}::{case.get('name')}")
        elif case.find("skipped") is not None:
            row["skipped"] += 1
        else:
            row["passed"] += 1
    return counts, failed


def commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return sha + (" (with uncommitted changes)" if dirty else "")
    except OSError:
        return "unknown"


def table(counts: dict) -> str:
    lines = ["| Level | Test files | Tests | Passed | Failed | Skipped |", "| --- | --- | --- | --- | --- | --- |"]
    total = {"files": 0, "tests": 0, "passed": 0, "failed": 0, "skipped": 0}
    for level in [*ORDER, *(name for name in counts if name not in ORDER)]:
        if level not in counts:
            continue
        row = counts[level]
        lines.append(f"| {level} | {len(row['files'])} | {row['tests']} | {row['passed']} | {row['failed']} | {row['skipped']} |")
        total["files"] += len(row["files"])
        for key in ("tests", "passed", "failed", "skipped"):
            total[key] += row[key]
    lines.append(f"| **total** | {total['files']} | {total['tests']} | {total['passed']} | {total['failed']} | {total['skipped']} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="also write the summary to this Markdown file")
    args = parser.parse_args(argv)

    started = time.time()
    with tempfile.TemporaryDirectory() as folder:
        junit = Path(folder) / "junit.xml"
        run_pytest(junit)
        counts, failed = read_junit(junit)
    try:
        import torch  # noqa: F401
        torch_note = "installed"
    except ImportError:
        torch_note = "NOT installed: the TrOCR and training-script tests fail for that reason alone"
    report = "\n".join([
        f"# Automated test results ({time.strftime('%Y-%m-%d %H:%M')})",
        "",
        f"Commit {commit()} on {platform.system()} {platform.release()}, Python {platform.python_version()}, "
        f"torch {torch_note}. "
        f"Took {time.time() - started:.0f} s.",
        "",
        table(counts),
        "",
        "Levels are defined in tests/levels.py: unit = one module on its own; integration = several real "
        "modules behind a fake edge (API with job runner and storage, LangChain with faked OpenRouter HTTP, "
        "Supabase with faked PostgREST); system = the whole system through HTTP as a librarian meets it "
        "(tests/test_system.py, QATD ST-01 to ST-06). External services are faked; no test uses the network.",
        "",
        "Failed: " + (", ".join(failed) if failed else "none"),
        "",
    ])
    print(report)
    unclassified = counts.get("unclassified")
    if unclassified:
        print(f"Warning: {sorted(unclassified['files'])} have no level in tests/levels.py.")
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(f"Written to {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
