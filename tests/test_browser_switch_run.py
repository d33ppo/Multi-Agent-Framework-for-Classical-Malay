"""
Browser test (system level) of "Dokumen terdahulu" while a run is still being followed: found on
23 Dec 2026, where "Buka" on another document did nothing until the running one had ended.

tests/browser/switch_run.js loads frontend/index.html in headless Chromium and answers every /api
call itself, so no Python server is needed. Skipped unless Node.js and the Playwright Node package
are installed.
"""

import json
import subprocess
import unittest

from tests.test_browser_smoke import NODE, NODE_ENV, ROOT

SCRIPT = ROOT / "tests" / "browser" / "switch_run.js"


@unittest.skipIf(NODE_ENV is None, "Node.js with Playwright is not installed")
class SwitchRunBrowserTest(unittest.TestCase):
    def test_another_document_opens_while_one_is_processed(self):
        result = subprocess.run([NODE, str(SCRIPT)], env=NODE_ENV, cwd=ROOT, capture_output=True, text=True, timeout=300)
        lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
        self.assertTrue(lines, f"no result from the browser script:\n{result.stdout}\n{result.stderr}")
        report = json.loads(lines[-1])
        failed = [check for check in report["checks"] if not check["ok"]]
        self.assertEqual(failed, [], json.dumps(failed, ensure_ascii=False, indent=1))
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
