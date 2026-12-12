"""
Tests for the history list of earlier uploads (GET /api/runs) and LocalStorage.list.

Uses the upload test setup from test_upload_jobs.py, so nothing touches the network.
"""

import json

from document_storage import LocalStorage
from job_runner import run_key
from tests.support import TempDirTestCase, make_image
from tests.test_upload_jobs import PAGE_1, UploadTestCase


class StorageListTests(TempDirTestCase):
    def test_lists_keys_under_a_prefix_only(self):
        storage = LocalStorage(self.tmp / "storage")
        storage.save("runs/a/run.json", b"{}")
        storage.save("runs/b/ocr/page_0001.json", b"{}")
        storage.save("documents/x/original.png", b"png")
        self.assertEqual(storage.list("runs/"), ["runs/a/run.json", "runs/b/ocr/page_0001.json"])
        self.assertEqual(storage.list("runs"), ["runs/a/run.json", "runs/b/ocr/page_0001.json"])
        self.assertEqual(storage.list("missing/"), [])

    def test_prefix_cannot_leave_the_storage_folder(self):
        storage = LocalStorage(self.tmp / "storage")
        with self.assertRaises(ValueError):
            storage.list("../")


class RunHistoryTests(UploadTestCase):
    def upload_scan(self, name):
        self.write_fixture(name.replace(".png", ".txt"), PAGE_1)
        return self.finished_run(self.upload(make_image("png"), name=name))

    def test_empty_history(self):
        self.assertEqual(self.client.get("/api/runs").json(), {"runs": []})

    def test_newest_first_with_status_and_review(self):
        first = self.upload_scan("first.png")
        second = self.upload_scan("second.png")
        # Same-second uploads would tie on created_at, so make the order explicit.
        self.runner.get(first["run_id"]).update(created_at="2026-12-10T01:00:00+00:00")
        self.runner.get(second["run_id"]).update(created_at="2026-12-10T02:00:00+00:00")
        self.client.post(f"/api/runs/{first['run_id']}/reviews", json={"decision": "approved", "reviewer": "Aminah"})

        runs = self.client.get("/api/runs").json()["runs"]
        self.assertEqual([run["file_name"] for run in runs], ["second.png", "first.png"])
        self.assertEqual(runs[0]["review"], None)
        self.assertEqual((runs[1]["review"]["decision"], runs[1]["review"]["reviewer"]), ("approved", "Aminah"))
        self.assertEqual(runs[1]["status"], first["status"])
        self.assertNotIn("outputs", runs[0])  # summaries only

    def test_saved_runs_are_listed_after_a_restart(self):
        run = self.upload_scan("scan.png")
        self.runner._runs.clear()
        runs = self.client.get("/api/runs").json()["runs"]
        self.assertEqual([item["run_id"] for item in runs], [run["run_id"]])

    def test_unreadable_record_is_skipped(self):
        run = self.upload_scan("scan.png")
        self.storage.save(run_key("f" * 32), b"not json")
        self.runner._runs.clear()
        self.assertEqual([item["run_id"] for item in self.client.get("/api/runs").json()["runs"]], [run["run_id"]])

    def test_limit(self):
        for number in range(3):
            self.upload_scan(f"scan{number}.png")
        self.assertEqual(len(self.client.get("/api/runs?limit=2").json()["runs"]), 2)
        for bad in ("0", "101", "abc"):
            with self.subTest(limit=bad):
                self.assertIn(self.client.get(f"/api/runs?limit={bad}").status_code, (400, 422))


class FrontendHistoryTests(UploadTestCase):
    def test_page_has_the_history_list(self):
        html = self.client.get("/").text
        for marker in ('id="historyCard"', "apiFetch('/api/runs?limit=20')", "openRun(run.run_id)", "Dokumen terdahulu"):
            self.assertIn(marker, html)
