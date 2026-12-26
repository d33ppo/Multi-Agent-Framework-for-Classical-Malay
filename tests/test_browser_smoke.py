"""
Browser smoke test (system level): tests/browser/ui_smoke.js drives the reader page in headless
Chromium against a real server in mock mode, through one librarian's journey (tabs, page image,
Word download, a correction marked in its tab, changing the decision, print, English, phone).

Skipped unless Node.js and the Playwright Node package are installed. The server runs with
APP_MODE=demo_mock, fixture OCR, a temporary storage folder and Supabase off, so it touches no
real data and no paid service.
"""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

from tests.support import make_pdf

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tests" / "browser" / "ui_smoke.js"
NODE = shutil.which("node")
PASSWORD = "uji-pelayar-tiga-7"


def node_env() -> dict | None:
    """Environment in which Node finds Playwright (installed locally or globally), or None."""
    if NODE is None:
        return None
    env = dict(os.environ)
    npm = shutil.which("npm")
    if npm and "NODE_PATH" not in env:
        try:
            env["NODE_PATH"] = subprocess.run([npm, "root", "-g"], capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    found = subprocess.run([NODE, "-e", "require.resolve('playwright')"], env=env, cwd=ROOT, capture_output=True)
    return env if found.returncode == 0 else None


NODE_ENV = node_env()


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@unittest.skipIf(NODE_ENV is None, "Node.js with Playwright is not installed")
class BrowserSmokeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ui_smoke_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        fixtures = self.tmp / "fixtures"
        fixtures.mkdir()
        for page in (1, 2):
            (fixtures / f"smoke_{page}.txt").write_text("حکايت ڤترڠ هاتي\nکارڠن اوليه\n", encoding="utf-8")
        self.pdf = self.tmp / "smoke.pdf"
        self.pdf.write_bytes(make_pdf(pages=2))
        self.port = free_port()
        env = dict(
            os.environ, APP_MODE="demo_mock", OCR_PROVIDER="fixture", OCR_FIXTURE_DIR=str(fixtures),
            STORAGE_DIR=str(self.tmp / "storage"), ACCESS_PASSWORD=PASSWORD, LIVE_EVENTS="false",
            UAT_LOG="true", STORAGE_BACKEND="local", SUPABASE_DISABLED="true", OPENROUTER_API_KEY="",
        )
        self.server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(self.port)],
            cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        self.addCleanup(self.stop_server)
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/login", timeout=2)
                return
            except OSError:
                if self.server.poll() is not None:
                    self.fail(self.server.stderr.read().decode(errors="replace"))
                time.sleep(0.5)
        self.fail("The server did not start within 60 s.")

    def stop_server(self):
        self.server.terminate()
        try:
            self.server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.server.kill()

    def test_librarian_journey_in_a_browser(self):
        result = subprocess.run(
            [NODE, str(SCRIPT), f"http://127.0.0.1:{self.port}", PASSWORD, str(self.pdf)],
            cwd=ROOT, env=NODE_ENV, capture_output=True, text=True, timeout=300,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
