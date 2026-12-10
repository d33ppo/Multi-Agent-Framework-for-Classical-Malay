"""
Tests for the librarian review (POST /api/runs/{run_id}/reviews) and how a review shows in the export.

Uses the upload test setup from test_upload_jobs.py: fixture OCR, a fake OpenRouter and a temporary
storage folder, so nothing touches the network.
"""

import json

from job_runner import review_key, run_key
from tests.support import FAKE_SUMMARY, FAKE_TRANSLATION, make_image, make_pdf
from tests.test_upload_jobs import PAGE_1, PAGE_2, UploadTestCase


class ReviewTestCase(UploadTestCase):
    def finished_upload(self):
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        return self.finished_run(self.upload(make_pdf(2)))

    def review(self, run_id, **body):
        body.setdefault("reviewer", "Aminah")
        return self.client.post(f"/api/runs/{run_id}/reviews", json=body)


class SubmitReviewTests(ReviewTestCase):
    def test_approve_is_stored_on_the_run_and_as_its_own_file(self):
        run = self.finished_upload()
        response = self.review(run["run_id"], decision="approved", note="  Sudah disemak dengan imej.  ")
        self.assertEqual(response.status_code, 201, response.text)
        review = response.json()
        self.assertEqual((review["number"], review["decision"], review["reviewer"]), (1, "approved", "Aminah"))
        self.assertEqual(review["note"], "Sudah disemak dengan imej.")
        self.assertEqual(review["run_status_at_review"], run["status"])

        after = self.client.get(f"/api/runs/{run['run_id']}").json()
        self.assertEqual(after["reviews"], [review])
        self.assertEqual(json.loads(self.storage.load(review_key(run["run_id"], 1))), review)

    def test_correction_keeps_the_ai_output_and_the_run_status(self):
        run = self.finished_upload()
        response = self.review(run["run_id"], decision="corrected",
                               corrections={"translation": "Terjemahan yang dibetulkan.", "summary": FAKE_SUMMARY})
        self.assertEqual(response.status_code, 201, response.text)
        # The summary was sent back unchanged, so only the translation counts as a correction.
        self.assertEqual(response.json()["corrections"], {"translation": "Terjemahan yang dibetulkan."})

        after = self.client.get(f"/api/runs/{run['run_id']}").json()
        self.assertEqual(after["outputs"]["translation"], FAKE_TRANSLATION)
        self.assertEqual(after["outputs"]["ocr_text"], run["outputs"]["ocr_text"])
        self.assertEqual(after["status"], run["status"])
        self.assertEqual(after["needs_human_review"], run["needs_human_review"])

    def test_a_correction_that_changes_nothing_is_refused(self):
        run = self.finished_upload()
        unchanged = {"translation": FAKE_TRANSLATION, "summary": "   "}
        response = self.review(run["run_id"], decision="corrected", corrections=unchanged)
        self.assertEqual(response.status_code, 400)
        self.assertIn("at least one output", response.json()["detail"])
        self.assertEqual(self.client.get(f"/api/runs/{run['run_id']}").json()["reviews"], [])

    def test_approve_or_reject_cannot_carry_corrected_text(self):
        run = self.finished_upload()
        for decision in ("approved", "rejected"):
            with self.subTest(decision=decision):
                response = self.review(run["run_id"], decision=decision, corrections={"summary": "Lain."})
                self.assertEqual(response.status_code, 400)

    def test_ocr_text_cannot_be_corrected(self):
        run = self.finished_upload()
        response = self.review(run["run_id"], decision="corrected", corrections={"ocr_text": "x"})
        self.assertEqual(response.status_code, 422)  # not a field of the request

    def test_invalid_requests(self):
        run = self.finished_upload()
        cases = {
            "unknown decision": ({"decision": "maybe"}, 422),
            "missing reviewer": ({"decision": "approved", "reviewer": None}, 422),
            "blank reviewer": ({"decision": "approved", "reviewer": "   "}, 400),
            "reviewer too long": ({"decision": "approved", "reviewer": "a" * 101}, 422),
        }
        for case, (body, status) in cases.items():
            with self.subTest(case=case):
                body = dict(body)
                if body.get("reviewer", "") is None:
                    body.pop("reviewer")
                    response = self.client.post(f"/api/runs/{run['run_id']}/reviews", json=body)
                else:
                    response = self.review(run["run_id"], **body)
                self.assertEqual(response.status_code, status, response.text)

    def test_unknown_run_is_404(self):
        for run_id in ("0" * 32, "not-a-run-id"):
            with self.subTest(run_id=run_id):
                self.assertEqual(self.review(run_id, decision="approved").status_code, 404)

    def test_run_that_is_still_going_is_409(self):
        self.write_fixture("scan.txt", PAGE_1)
        run = self.finished_run(self.upload(make_image("png"), name="scan.png"))
        self.runner.get(run["run_id"]).update(status="running")
        self.assertEqual(self.review(run["run_id"], decision="approved").status_code, 409)

    def test_later_reviews_are_added_and_earlier_ones_kept(self):
        run = self.finished_upload()
        self.review(run["run_id"], decision="rejected", note="Banyak nama salah.")
        self.review(run["run_id"], decision="approved", reviewer="Siti")
        reviews = self.client.get(f"/api/runs/{run['run_id']}").json()["reviews"]
        self.assertEqual([(r["number"], r["decision"]) for r in reviews], [(1, "rejected"), (2, "approved")])
        self.assertTrue(self.storage.exists(review_key(run["run_id"], 1)))
        self.assertTrue(self.storage.exists(review_key(run["run_id"], 2)))

    def test_review_survives_a_restart(self):
        run = self.finished_upload()
        self.review(run["run_id"], decision="approved")
        self.runner._runs.clear()  # as after a server restart: only the saved record is left
        saved = json.loads(self.storage.load(run_key(run["run_id"])))
        self.assertEqual(saved["record"]["reviews"][0]["decision"], "approved")
        self.assertEqual(self.client.get(f"/api/runs/{run['run_id']}").json()["reviews"][0]["reviewer"], "Aminah")

    def test_run_saved_before_reviews_existed_can_be_reviewed(self):
        run = self.finished_upload()
        saved = json.loads(self.storage.load(run_key(run["run_id"])))
        del saved["record"]["reviews"]
        self.storage.save(run_key(run["run_id"]), json.dumps(saved).encode("utf-8"), overwrite=True)
        self.runner._runs.clear()
        self.assertEqual(self.review(run["run_id"], decision="approved").status_code, 201)


class ReviewInExportTests(ReviewTestCase):
    def test_export_without_review_says_not_reviewed(self):
        run = self.finished_upload()
        text = self.client.get(f"/api/runs/{run['run_id']}/export?format=txt").content.decode("utf-8")
        self.assertIn("Semakan pustakawan: Belum disemak oleh pustakawan", text)

    def test_export_uses_the_latest_correction_and_names_the_reviewer(self):
        run = self.finished_upload()
        self.review(run["run_id"], decision="corrected", note="Nama tempat dibetulkan.",
                    corrections={"translation": "Terjemahan yang dibetulkan."})
        text = self.client.get(f"/api/runs/{run['run_id']}/export?format=txt").content.decode("utf-8")
        self.assertIn("Diperbetulkan oleh Aminah", text)
        self.assertIn("Catatan: Nama tempat dibetulkan.", text)
        self.assertIn("3. Terjemahan Bahasa Melayu moden (bantuan AI) (diperbetulkan oleh pustakawan)", text)
        self.assertIn("Terjemahan yang dibetulkan.", text)
        self.assertNotIn(FAKE_TRANSLATION, text)
        self.assertIn(FAKE_SUMMARY, text)  # not corrected, so the AI summary stays

    def test_export_shows_a_rejection(self):
        run = self.finished_upload()
        self.review(run["run_id"], decision="rejected")
        text = self.client.get(f"/api/runs/{run['run_id']}/export?format=txt").content.decode("utf-8")
        self.assertIn("Ditolak oleh Aminah", text)


class FrontendReviewTests(UploadTestCase):
    def test_page_has_the_three_review_actions(self):
        html = self.client.get("/").text
        for marker in ('id="reviewAction"', "submitReview('approved')", "openCorrection()", "submitReview('rejected')",
                       "/reviews`", 'id="reviewerName"'):
            self.assertIn(marker, html)
