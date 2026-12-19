"""
Browser test (system level) of the reader page when the server stops answering: UAT bug of
19 Dec 2026, where the page kept saying "still processing" with the server off.

tests/browser/server_down.js loads frontend/index.html in headless Chromium and answers every /api
call itself, so no Python server is needed: the server "goes down" during OCR (refused
connections), comes back after a short outage, or is off before the upload. Skipped unless Node.js
and the Playwright Node package are installed.
"""

import json
import subprocess
import unittest

from tests.test_browser_smoke import NODE, NODE_ENV, ROOT

SCRIPT = ROOT / "tests" / "browser" / "server_down.js"


@unittest.skipIf(NODE_ENV is None, "Node.js with Playwright is not installed")
class ServerDownBrowserTest(unittest.TestCase):
    def test_page_never_looks_busy_when_the_server_is_gone(self):
        result = subprocess.run([NODE, str(SCRIPT)], env=NODE_ENV, cwd=ROOT, capture_output=True, text=True, timeout=300)
        lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
        self.assertTrue(lines, f"no result from the browser script:\n{result.stdout}\n{result.stderr}")
        report = json.loads(lines[-1])
        failed = [check for check in report["checks"] if not check["ok"]]
        self.assertEqual(failed, [], json.dumps(failed, ensure_ascii=False, indent=1))
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
