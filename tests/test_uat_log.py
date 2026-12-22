"""
The UAT task log (uat_log.py) and its report (scripts/uat_log_report.py): the server-side
evidence for the unsupervised hands-on UAT, QATD amendment of 17 Dec 2026.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app
from tests.support import make_pdf
from tests.test_upload_jobs import PAGE_1, PAGE_2, UploadTestCase
from uat_log import LOG_KEY

PASSWORD = "tiga-perkataan-melayu-7"
SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "uat_log_report.py"
spec = importlib.util.spec_from_file_location("uat_log_report", SCRIPT)
report = importlib.util.module_from_spec(spec)
sys.modules["uat_log_report"] = report
spec.loader.exec_module(report)


class UatLogTestCase(UploadTestCase):
    def setUp(self):
        super().setUp()
        os.environ.update(ACCESS_PASSWORD=PASSWORD, LIVE_EVENTS="false", UAT_LOG="true")
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)

    def participant(self, code):
        client = TestClient(app)
        response = client.post("/api/login", json={"password": PASSWORD, "participant": code})
        self.assertEqual(response.status_code, 204, response.text)
        return client

    def upload_and_finish(self, client):
        response = client.post("/api/documents", files={"file": ("article.pdf", make_pdf(pages=2), "application/pdf")})
        self.assertEqual(response.status_code, 202, response.text)
        run_id = response.json()["run_id"]
        self.assertTrue(self.runner.get(run_id).wait_finished(timeout=30))
        self.assertTrue(client.get(f"/api/runs/{run_id}/events/poll?after=0&wait=0").json()["finished"])
        return run_id

    def log(self):
        path = self.storage.root / LOG_KEY
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


class TaskLogTests(UatLogTestCase):
    def test_a_full_task_sequence_is_logged_under_the_code_only(self):
        p1 = self.participant("p1")
        self.assertEqual(p1.get("/api/session").json(), {"participant": "P1", "uat_log": True})
        run_id = self.upload_and_finish(p1)
        p1.get(f"/api/runs/{run_id}/pages/1")
        p1.get(f"/api/runs/{run_id}/pages/1")  # logged once
        review = p1.post(f"/api/runs/{run_id}/reviews", json={"decision": "approved", "reviewer": "P1"})
        self.assertEqual(review.status_code, 201)
        self.assertEqual(p1.get(f"/api/runs/{run_id}/export?format=docx").status_code, 200)
        p1.post("/api/logout")

        events = [(e["participant"], e["event"]) for e in self.log()]
        self.assertEqual(events, [("P1", name) for name in (
            "login", "upload", "run_end_seen", "page_image", "review", "export", "logout")])
        export = self.log()[-2]
        self.assertEqual((export["format"], export["review_number"]), ("docx", 1))
        for line in self.log():
            self.assertLessEqual(set(line), {"time", "participant", "event", "run_id", "file_name", "status",
                                             "page", "full", "decision", "number", "corrected", "format", "review_number",
                                             "message", "where"})

    def test_report_gives_one_row_per_participant(self):
        p1, p2 = self.participant("P1"), self.participant("P2")
        run_id = self.upload_and_finish(p1)
        p1.get(f"/api/runs/{run_id}/pages/1")
        p1.get(f"/api/runs/{run_id}/export?format=docx")  # before the review: does not count for UAT-06
        p1.post(f"/api/runs/{run_id}/reviews", json={"decision": "corrected", "reviewer": "P1",
                                                      "corrections": {"summary": "Ringkasan baharu."}})
        p1.get(f"/api/runs/{run_id}/export?format=docx")
        p2.post("/api/documents", files={"file": ("article.pdf", make_pdf(pages=2), "application/pdf")})

        rows = {row["participant"]: row for row in report.evidence(self.log(), report.saved_reviews(self.storage))}
        self.assertEqual(
            {key: rows["P1"][key] for key in ("uat01_upload_and_end", "uat04_page_image", "uat05_review",
                                              "uat05_decision", "uat06_word_after_review")},
            {"uat01_upload_and_end": "yes", "uat04_page_image": "yes", "uat05_review": "yes",
             "uat05_decision": "corrected", "uat06_word_after_review": "yes"},
        )
        self.assertEqual((rows["P2"]["uat01_upload_and_end"], rows["P2"]["uat05_review"], rows["P2"]["runs_uploaded"]),
                         ("no", "no", 1))
        self.assertIsNotNone(rows["P1"]["minutes_to_word"])

    def test_report_script_writes_a_csv(self):
        self.upload_and_finish(self.participant("P3"))
        out = self.tmp / "evidence.csv"
        self.assertEqual(report.main(["--storage", str(self.storage.root), "--out", str(out)]), 0)
        self.assertIn("P3", out.read_text(encoding="utf-8"))

    def test_login_needs_a_valid_participant_code_while_the_log_is_on(self):
        client = TestClient(app)
        bad = client.post("/api/login", json={"password": PASSWORD, "participant": "<script>"})
        self.assertEqual(bad.status_code, 400)
        self.assertIn("ID pengguna", bad.json()["detail"])
        for missing in ({}, {"participant": ""}, {"participant": "   "}, {"participant": None}):
            with self.subTest(missing=missing):
                refused = client.post("/api/login", json={"password": PASSWORD, **missing})
                self.assertEqual(refused.status_code, 400)
                self.assertIn("Sila isi ID pengguna", refused.json()["detail"])
                self.assertNotIn("set-cookie", refused.headers)
                self.assertEqual(client.get("/api/session").status_code, 401)  # still outside the gate
        self.assertEqual(self.log(), [])

    def test_a_wrong_password_is_reported_before_a_missing_code(self):
        response = TestClient(app).post("/api/login", json={"password": "salah"})
        self.assertEqual(response.status_code, 401)

    def test_preflight_and_the_load_rehearsal_can_still_log_in(self):
        import scripts.load_rehearsal as rehearsal
        import scripts.preflight as preflight

        self.patch("scripts.preflight.requests.Session", lambda: TestClient(app))
        self.assertEqual(preflight.check_server("http://testserver")[0].status, preflight.PASS)
        results = [None]
        rehearsal.simulate_user(1, "http://testserver", PASSWORD, make_pdf(pages=2), "article.pdf", 0, results,
                                lambda: TestClient(app))
        self.assertEqual(results[0]["status"], "completed", results[0])
        self.assertEqual([e["participant"] for e in self.log() if e["event"] == "login"], ["PREFLIGHT", "SIM1"])


class LogOffTests(UatLogTestCase):
    def test_errors_on_the_device_are_logged_and_counted(self):
        p2 = self.participant("p2")
        response = p2.post("/api/client-errors", json={"message": "Fail tidak dapat dimuat turun.", "where": "shown"})
        self.assertEqual(response.status_code, 204)
        self.assertEqual(p2.post("/api/client-errors", json={"message": "x" * 501}).status_code, 422)
        self.assertEqual(TestClient(app).post("/api/client-errors", json={"message": "x"}).status_code, 401)
        line = self.log()[-1]
        self.assertEqual((line["participant"], line["event"], line["message"], line["where"]),
                         ("P2", "client_error", "Fail tidak dapat dimuat turun.", "shown"))
        rows = {row["participant"]: row for row in report.evidence(self.log(), {})}
        self.assertEqual(rows["P2"]["errors_seen"], 1)

    def test_nothing_is_written_without_uat_log(self):
        os.environ["UAT_LOG"] = "false"
        self.upload_and_finish(self.participant("P1"))
        self.assertEqual(self.log(), [])
        self.assertEqual(report.main(["--storage", str(self.storage.root)]), 1)
