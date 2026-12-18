"""
Tests for copying runs to Supabase (supabase_sync.py) and its wiring into the job runner.

Supabase is never called: a fake session records the requests. The upload tests reuse the setup of
test_upload_jobs.py (fixture OCR, fake OpenRouter, temporary storage).
"""

import os
import unittest

import requests

from job_runner import JobRunner
from supabase_sync import (
    DisabledMirror,
    SupabaseMirror,
    document_row,
    review_row,
    run_row,
    stage_rows,
)
from tests.support import EnvTestCase, make_image, make_pdf
from tests.test_upload_jobs import PAGE_1, PAGE_2, UploadTestCase

RUN_ID = "ab" * 16
DOC_ID = "cd" * 16
SECRET = "sb_secret_TEST_ONLY_not_a_real_key"


class FakeResponse:
    def __init__(self, status_code=201, text="", headers=None):
        self.status_code, self.text, self.headers = status_code, text, headers or {}


class FakeSession:
    """Records every request. `fail` makes posts raise or return an error status."""

    def __init__(self, fail=None):
        self.posts, self.gets, self.fail = [], [], fail

    def post(self, url, params=None, json=None, headers=None, timeout=None):
        self.posts.append({"table": url.rsplit("/", 1)[1], "params": params, "rows": json, "headers": headers})
        if isinstance(self.fail, Exception):
            raise self.fail
        return FakeResponse(self.fail or 201, "permission denied" if self.fail else "")

    def get(self, url, params=None, headers=None, timeout=None):
        self.gets.append(url)
        return FakeResponse(200, "[]", {"content-range": "0-0/3"})

    def rows(self, table):
        return [row for post in self.posts if post["table"] == table for row in post["rows"]]


def sample_record(**changes):
    record = {
        "run_id": RUN_ID,
        "document_id": DOC_ID,
        "file_name": "1950_07_005.pdf",
        "file_type": "pdf",
        "page_count": 1,
        "status": "needs_review",
        "created_at": "2026-12-14T04:00:00+00:00",
        "started_at": "2026-12-14T04:00:01+00:00",
        "finished_at": "2026-12-14T04:01:00+00:00",
        "model": "google/gemini-3.8-flash",
        "mode": "live",
        "ocr_provider": "trocr",
        "stages": {
            "render": {"status": "completed", "duration": 0.5, "error": None, "attempts": 1, "pages": 1, "dpi": 400},
            "agreement_gate": {"status": "flagged", "gate_status": "flagged", "agreement": 0.71, "threshold": 0.8},
            "summary": {"status": "skipped", "reason": "Text too short."},
        },
        "incomplete_stages": [],
        "needs_human_review": True,
        "output_checks": {"needs_review": False},
        "provenance": {"git_commit": "abc"},
        "outputs": {
            "ocr_text": "ايبو", "ocr_mean_confidence": 0.93,
            "romanisation": {"text": "ibu", "method_b": {}},
            "translation": "Ibu.", "summary": "", "knowledge": {"people": ["Za'ba"]},
        },
        "error": None,
        "reviews": [{"number": 1, "decision": "corrected", "reviewer": "Aminah", "note": "",
                     "corrections": {"translation": "Ibu yang baik."}, "created_at": "2026-12-14T04:05:00+00:00",
                     "run_status_at_review": "needs_review"}],
    }
    record.update(changes)
    return record


class RowTests(unittest.TestCase):
    def test_ids_become_dashed_uuids_and_keys_link_the_tables(self):
        record = sample_record()
        self.assertEqual(document_row(record)["id"], "cdcdcdcd-cdcd-cdcd-cdcd-cdcdcdcdcdcd")
        run = run_row(record, include_text=True)
        self.assertEqual(run["id"], "abababab-abab-abab-abab-abababababab")
        self.assertEqual(run["document_id"], document_row(record)["id"])
        self.assertEqual(document_row(record)["storage_key"], f"documents/{DOC_ID}/original.pdf")

    def test_jpeg_upload_fits_the_file_type_check_of_the_table(self):
        row = document_row(sample_record(file_type="jpg"))
        self.assertEqual(row["file_type"], "jpeg")  # schema.sql allows pdf, png, jpeg
        self.assertTrue(row["storage_key"].endswith("/original.jpg"))  # the real key is unchanged

    def test_manuscript_text_only_when_allowed(self):
        with_text = run_row(sample_record(), include_text=True)
        self.assertEqual((with_text["ocr_text"], with_text["romanisation"], with_text["translation"]), ("ايبو", "ibu", "Ibu."))
        self.assertIsNone(with_text["summary"])  # empty output is stored as NULL
        self.assertEqual(with_text["knowledge"], {"people": ["Za'ba"]})
        without = run_row(sample_record(), include_text=False)
        for column in ("ocr_text", "romanisation", "translation", "summary", "knowledge"):
            self.assertIsNone(without[column], column)
        self.assertEqual(without["status"], "needs_review")  # status and errors are always copied
        self.assertEqual(without["ocr_mean_confidence"], 0.93)

    def test_one_stage_row_per_stage_in_order_with_details(self):
        rows = stage_rows(sample_record())
        self.assertEqual([(row["stage"], row["stage_order"], row["status"]) for row in rows],
                         [("render", 1, "completed"), ("agreement_gate", 2, "flagged"), ("summary", 3, "skipped")])
        self.assertEqual(rows[0]["details"], {"pages": 1, "dpi": 400})
        self.assertEqual(rows[1]["details"]["agreement"], 0.71)
        self.assertEqual(rows[2]["error"], "Text too short.")  # a skip reason is kept as the stage message

    def test_review_corrections_follow_the_text_switch(self):
        review = sample_record()["reviews"][0]
        self.assertEqual(review_row(RUN_ID, review, include_text=True)["corrections"], {"translation": "Ibu yang baik."})
        row = review_row(RUN_ID, review, include_text=False)
        self.assertEqual(row["corrections"], {})
        self.assertEqual(row["corrected_outputs"], ["translation"])
        self.assertEqual((row["review_number"], row["decision"], row["reviewer"]), (1, "corrected", "Aminah"))


class MirrorTests(EnvTestCase):
    def test_disabled_without_url_and_key(self):
        for url, key in (("", ""), ("https://x.supabase.co", ""), ("", SECRET)):
            with self.subTest(url=url, key=bool(key)):
                mirror = SupabaseMirror(url=url, key=key, session=FakeSession())
                self.assertFalse(mirror.enabled)
                self.assertIsNone(mirror.submit(sample_record()))
                self.assertEqual(mirror.status()["backend"], "local_only")

    def test_can_be_switched_off_without_removing_the_key(self):
        os.environ["SUPABASE_DISABLED"] = "true"
        self.assertFalse(SupabaseMirror(url="https://x.supabase.co", key=SECRET).enabled)

    def test_push_upserts_parents_before_children(self):
        os.environ["ALLOW_EXTERNAL_MANUSCRIPT_API"] = "true"
        session = FakeSession()
        mirror = SupabaseMirror(url="https://x.supabase.co/", key=SECRET, session=session)
        mirror.push_run(sample_record())
        self.assertEqual([post["table"] for post in session.posts], ["documents", "pipeline_runs", "stage_results", "reviews"])
        self.assertEqual([post["params"]["on_conflict"] for post in session.posts], ["id", "id", "run_id,stage", "run_id,review_number"])
        headers = session.posts[0]["headers"]
        self.assertEqual(headers["apikey"], SECRET)
        self.assertNotIn("Authorization", headers)  # new secret keys are not JWTs
        self.assertIn("resolution=merge-duplicates", headers["Prefer"])
        self.assertEqual(session.rows("pipeline_runs")[0]["translation"], "Ibu.")

    def test_legacy_service_role_jwt_also_sends_authorization(self):
        session = FakeSession()
        SupabaseMirror(url="https://x.supabase.co", key="eyJhbGciOi.fake.jwt", session=session).push_run(sample_record())
        self.assertEqual(session.posts[0]["headers"]["Authorization"], "Bearer eyJhbGciOi.fake.jwt")

    def test_no_reviews_means_no_review_request(self):
        session = FakeSession()
        SupabaseMirror(url="https://x.supabase.co", key=SECRET, session=session).push_run(sample_record(reviews=[]))
        self.assertNotIn("reviews", [post["table"] for post in session.posts])

    def test_failure_is_recorded_not_raised_and_never_shows_the_key(self):
        for fail, expected in ((requests.ConnectionError("no network"), "ConnectionError"), (401, "HTTP 401")):
            with self.subTest(fail=fail):
                mirror = SupabaseMirror(url="https://x.supabase.co", key=SECRET, session=FakeSession(fail=fail))
                mirror.submit(sample_record()).result(timeout=5)
                status = mirror.status()
                self.assertIn(expected, status["last_error"])
                self.assertIsNone(status["last_success"])
                self.assertNotIn(SECRET, str(status))
                mirror.shutdown()

    def test_success_is_recorded(self):
        mirror = SupabaseMirror(url="https://x.supabase.co", key=SECRET, session=FakeSession())
        mirror.submit(sample_record()).result(timeout=5)
        self.assertIsNotNone(mirror.status()["last_success"])
        self.assertIsNone(mirror.status()["last_error"])
        mirror.shutdown()

    def test_check_reads_every_table(self):
        session = FakeSession()
        counts = SupabaseMirror(url="https://x.supabase.co", key=SECRET, session=session).check()
        self.assertEqual(counts, {"documents": 3, "pipeline_runs": 3, "stage_results": 3, "reviews": 3})
        self.assertEqual(len(session.gets), 4)


class JobRunnerMirrorTests(UploadTestCase):
    def use_mirror(self, session):
        self.runner.shutdown()
        self.mirror = SupabaseMirror(url="https://x.supabase.co", key=SECRET, session=session)
        self.runner = JobRunner(self.storage, workers=1, mirror=self.mirror)
        self.patch("backend.main._job_runner", self.runner)
        self.addCleanup(self.runner.shutdown)

    def test_run_is_copied_when_created_finished_and_reviewed(self):
        session = FakeSession()
        self.use_mirror(session)
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        run = self.finished_run(self.upload(make_pdf(2)))
        self.client.post(f"/api/runs/{run['run_id']}/reviews", json={"decision": "approved", "reviewer": "Aminah"})
        self.mirror._pool.submit(lambda: None).result(timeout=10)  # wait for queued copies

        statuses = [row["status"] for row in session.rows("pipeline_runs")]
        self.assertEqual(statuses[0], "pending")
        self.assertEqual(statuses[-1], run["status"])
        self.assertEqual(len(statuses), 3)  # created, finished, reviewed
        final_stages = session.rows("stage_results")[-7:]
        self.assertEqual([row["stage"] for row in final_stages],
                         ["render", "ocr", "romanisation", "agreement_gate", "translation", "summary", "knowledge"])
        self.assertEqual(session.rows("reviews")[-1]["decision"], "approved")
        health = self.client.get("/api/health").json()["database"]
        self.assertEqual(health["backend"], "supabase")
        self.assertNotIn(SECRET, str(health))

    def test_supabase_down_does_not_affect_the_run(self):
        self.use_mirror(FakeSession(fail=requests.ConnectionError("no network")))
        self.write_fixture("scan.txt", PAGE_1)
        run = self.finished_run(self.upload(make_image("png"), name="scan.png"))
        self.assertIn(run["status"], ("completed", "needs_review"))
        self.assertTrue(self.storage.exists(f"runs/{run['run_id']}/run.json"))  # local copy is complete
        self.mirror._pool.submit(lambda: None).result(timeout=10)
        self.assertIn("no network", self.client.get("/api/health").json()["database"]["last_error"])

    def test_without_configuration_health_says_local_only(self):
        self.assertIsInstance(self.runner.mirror, DisabledMirror)
        self.assertEqual(self.client.get("/api/health").json()["database"]["backend"], "local_only")


if __name__ == "__main__":
    unittest.main()
