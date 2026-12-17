"""
The rehearsal and reporting tools: scripts/load_rehearsal.py (simulated librarians against the
server, here the app in-process) and tests/levels.py (every test file has a level).
"""

import importlib.util
import os
import sys
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app
from tests.levels import LEVEL_OF_FILE
from tests.support import make_pdf
from tests.test_upload_jobs import PAGE_1, PAGE_2, UploadTestCase

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rehearsal = load_script("load_rehearsal")
PASSWORD = "tiga-perkataan-melayu-7"


class LoadRehearsalTests(UploadTestCase):
    def setUp(self):
        super().setUp()
        os.environ.update(ACCESS_PASSWORD=PASSWORD, LIVE_EVENTS="false")
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)

    def run_users(self, users, password=PASSWORD):
        results = [None] * users
        threads = [
            threading.Thread(target=rehearsal.simulate_user, args=(
                n, "http://testserver", password, make_pdf(pages=2), "article.pdf", time.time(), results,
                lambda: TestClient(app)))
            for n in range(1, users + 1)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        return results

    def test_three_users_are_measured(self):
        results = self.run_users(3)
        self.assertEqual([row["status"] for row in results], ["completed"] * 3)
        self.assertEqual(sorted(row["queue_position"] for row in results)[1:], [2, 3])
        for row in results:
            self.assertEqual(row["http_status"], 202)
            self.assertIsNotNone(row["processing_s"])
            self.assertGreaterEqual(row["poll_calls"], 1)
        text = rehearsal.summary(results)
        self.assertIn("3 users, 3 runs finished", text)
        self.assertIn("Total wait per user", text)

    def test_wrong_password_is_reported_not_raised(self):
        results = self.run_users(1, password="bukan-kata-laluan")
        self.assertEqual(results[0]["error"], "login 401")
        self.assertIn("1 users, 0 runs finished", rehearsal.summary(results))


class TestLevelTests(UploadTestCase):
    def test_every_test_file_has_a_level(self):
        files = {path.name for path in Path(__file__).parent.glob("test_*.py")}
        self.assertEqual(files - set(LEVEL_OF_FILE), set(), "add the new file to tests/levels.py")
        self.assertEqual(set(LEVEL_OF_FILE) - files, set(), "tests/levels.py names a file that does not exist")
