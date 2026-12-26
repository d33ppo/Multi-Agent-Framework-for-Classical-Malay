"""
Tests for document upload and background pipeline runs.

Uploads are generated in memory, storage and OCR fixtures live in a temporary
folder, OpenRouter is replaced by a fake, and romanisation uses a tiny
dictionary. Nothing touches the network or the real storage folder.
"""

import io
import json
import os
import re
import threading
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from PIL import Image

import job_runner
from backend.main import app
from document_storage import LocalStorage
from job_runner import STAGES, JobRunner, page_image_key, page_preview_key, run_key
from llm_text_runtime import DEFAULT_MODEL
from ocr_providers import FixtureOCRProvider
from pdf_render import PREVIEW_MAX_WIDTH, page_preview_jpeg, render_page_png
from tests.support import (
    LIVE,
    FakeNeural,
    FakeResponse,
    TempDirTestCase,
    FAKE_SUMMARY,
    FAKE_TRANSLATION,
    fake_openrouter,
    make_dictionary,
    make_image,
    make_pdf,
)

# Ten words over two pages, so the orchestrator runs the summary stage too.
PAGE_1 = "ايبو ڤد ايبو ڤد ايبو"
PAGE_2 = "ڤد ايبو ڤد ايبو ڤد"
AGENTS = ("romanisation", "translation", "summary", "knowledge")


class EchoNeural:
    """Method A stand-in that agrees with the test dictionary, so the agreement gate passes."""

    def romanise(self, jawi_text):
        return make_dictionary().romanise(jawi_text).text


def openrouter_with_failing_translation(url, **kwargs):
    if "translator" in kwargs["json"]["messages"][0]["content"]:
        return FakeResponse("upstream unavailable", status_code=503)
    return fake_openrouter(url, **kwargs)


class UploadTestCase(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.fixtures = self.tmp / "fixtures"
        self.fixtures.mkdir()
        self.storage = LocalStorage(self.tmp / "storage")
        self.runner = JobRunner(self.storage, workers=1)

        self.patch("backend.main._job_runner", self.runner)
        self.patch("romanisation_agent.default_dictionary", make_dictionary)
        self.patch("romanisation_agent.default_neural_romaniser", EchoNeural)
        self.patch("fault_handler._sleep", mock.Mock())  # no real backoff wait
        os.environ.update(LIVE, OCR_PROVIDER="fixture", OCR_FIXTURE_DIR=str(self.fixtures))
        self.answer_with(fake_openrouter)
        self.client = TestClient(app)
        # Registered last so it runs first: background jobs end before any fake above is removed.
        self.addCleanup(self.runner.shutdown)

    def write_fixture(self, name, text):
        (self.fixtures / name).write_text(text, encoding="utf-8")

    def upload(self, data, name="article.pdf", **form):
        files = {"file": (name, data, "application/octet-stream")}
        return self.client.post("/api/documents", files=files, data=form)

    def finished_run(self, response):
        """Wait for the uploaded run to end and return its record from the API."""
        self.assertEqual(response.status_code, 202, response.text)
        run_id = response.json()["run_id"]
        self.assertTrue(self.runner.get(run_id).wait_finished(timeout=30), "run did not finish")
        return self.client.get(f"/api/runs/{run_id}").json()

    def stream(self, url):
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

    def stored_files(self):
        root = self.storage.root
        return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())

    @staticmethod
    def stage_statuses(run):
        return {name: stage["status"] for name, stage in run["stages"].items()}


class UploadValidationTests(UploadTestCase):
    def test_unsupported_file_type_is_rejected(self):
        uploads = (
            ("notes.pdf", b"plain text with a pdf file name"),
            ("scan.png", b"GIF89a not an accepted image type"),
            ("empty.pdf", b""),
        )
        for name, data in uploads:
            with self.subTest(name=name):
                response = self.upload(data, name)
                self.assertEqual(response.status_code, 400)
                self.assertIn("Unsupported file type", response.json()["detail"])
        self.assertEqual(self.stored_files(), [])

    def test_type_comes_from_the_content_not_the_file_name(self):
        self.write_fixture("scan.txt", PAGE_1)
        response = self.upload(make_image("png"), name="scan.pdf")
        run = self.finished_run(response)
        self.assertEqual((response.json()["file_type"], response.json()["page_count"]), ("png", 1))
        self.assertIn(f"documents/{run['document_id']}/original.png", self.stored_files())

    def test_oversize_file_is_rejected(self):
        os.environ["MAX_UPLOAD_MB"] = "1"
        megabyte = 1024 * 1024
        uploads = {
            "just over, found when the file is read": b"%PDF-" + b"0" * megabyte,
            "far over, refused from the Content-Length header": b"%PDF-" + b"0" * (2 * megabyte),
        }
        for case, data in uploads.items():
            with self.subTest(case=case):
                response = self.upload(data)
                self.assertEqual(response.status_code, 413)
                self.assertIn("limit is 1 MB", response.json()["detail"])
        self.assertEqual(self.stored_files(), [])

    def test_document_with_too_many_pages_is_rejected(self):
        os.environ["MAX_UPLOAD_PAGES"] = "2"
        response = self.upload(make_pdf(pages=3))
        self.assertEqual(response.status_code, 413)
        self.assertIn("3 pages", response.json()["detail"])
        self.assertEqual(self.stored_files(), [])

    def test_unreadable_pdf_is_rejected(self):
        response = self.upload(b"%PDF-1.7 this is not a real pdf")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.stored_files(), [])

    def test_missing_file_field_is_rejected(self):
        self.assertEqual(self.client.post("/api/documents", data={"model": DEFAULT_MODEL}).status_code, 422)

    def test_missing_key_returns_503_and_stores_nothing(self):
        del os.environ["OPENROUTER_API_KEY"]
        response = self.upload(make_pdf(pages=1))
        self.assertEqual(response.status_code, 503)
        self.assertIn("OPENROUTER_API_KEY", response.json()["detail"])
        self.assertEqual(self.stored_files(), [])
        self.post.assert_not_called()

    def test_model_not_on_the_allowlist_is_rejected(self):
        response = self.upload(make_pdf(pages=1), model="openai/gpt-4o")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.stored_files(), [])

    def test_unknown_ocr_provider_setting_returns_503(self):
        os.environ["OCR_PROVIDER"] = "magic"
        response = self.upload(make_pdf(pages=1))
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.stored_files(), [])


class UploadRunTests(UploadTestCase):
    def upload_two_page_article(self):
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        return self.upload(make_pdf(pages=2))

    def test_job_completes_with_fixture_ocr_and_mocked_llm(self):
        response = self.upload_two_page_article()
        self.assertEqual(response.status_code, 202)
        body = response.json()
        self.assertEqual((body["file_type"], body["page_count"]), ("pdf", 2))

        events = self.stream(body["events_url"])  # returns when the run has finished
        run = self.client.get(body["status_url"]).json()

        self.assertEqual(run["status"], "completed")
        self.assertEqual((run["mode"], run["model"], run["ocr_provider"]), ("live", DEFAULT_MODEL, "fixture"))
        self.assertEqual(self.stage_statuses(run), dict.fromkeys(STAGES, "completed"))
        self.assertEqual((run["incomplete_stages"], run["needs_human_review"], run["error"]), ([], False, None))
        self.assertIsNotNone(run["finished_at"])
        self.assertGreaterEqual(run["stages"]["agreement_gate"]["agreement"], 0.85)

        outputs = run["outputs"]
        self.assertEqual(outputs["ocr_text"], f"{PAGE_1}\n{PAGE_2}")
        self.assertEqual(
            outputs["ocr_pages"][0]["lines"],
            [{"text": PAGE_1, "box": None, "confidence": None, "order": None, "low_confidence": None}],
        )
        self.assertEqual(outputs["romanisation"]["text"], "ibu pada ibu pada ibu\npada ibu pada ibu pada")
        self.assertEqual(outputs["translation"], FAKE_TRANSLATION)
        self.assertEqual(outputs["summary"], FAKE_SUMMARY)
        self.assertEqual(outputs["knowledge"]["themes"], ["ujian"])

        order = [(event["type"], event.get("agent")) for event in events]
        self.assertEqual(
            order[:7],
            [
                ("agent_start", "render"), ("agent_done", "render"),
                ("agent_start", "ocr"), ("agent_done", "ocr"), ("scan_check_done", None),
                ("orchestrator_decision", None), ("agent_start", "romanisation"),
            ],
        )
        self.assertLess(order.index(("agreement_gate_done", None)), order.index(("agent_start", "translation")))
        self.assertEqual(events[1]["result"], {"pages": 2, "dpi": 300})
        self.assertEqual(events[3]["result"], outputs["ocr_text"])
        done = events[-1]
        self.assertEqual((done["type"], done["status"], done["run_id"]), ("pipeline_done", "completed", run["run_id"]))

    def test_original_ocr_output_is_stored_once_and_cannot_be_overwritten(self):
        run = self.finished_run(self.upload_two_page_article())
        document, run_folder = f"documents/{run['document_id']}", f"runs/{run['run_id']}"
        self.assertEqual(
            self.stored_files(),
            [
                f"{document}/original.pdf",
                # Only the screen copy of each page is kept; the PNG the OCR read was in a
                # temporary folder for the run and is rendered again from the original on request.
                f"{document}/preview/page_0001.jpg",
                f"{document}/preview/page_0002.jpg",
                f"{run_folder}/ocr/ocr_text.txt",
                f"{run_folder}/ocr/page_0001.json",
                f"{run_folder}/ocr/page_0002.json",
                f"{run_folder}/run.json",
            ],
        )
        ocr_key = f"{run_folder}/ocr/ocr_text.txt"
        self.assertEqual(self.storage.load(ocr_key).decode("utf-8"), f"{PAGE_1}\n{PAGE_2}")
        with self.assertRaises(FileExistsError):
            self.storage.save(ocr_key, "edited".encode("utf-8"))
        page = json.loads(self.storage.load(f"{run_folder}/ocr/page_0002.json"))
        self.assertEqual((page["provider"], page["page"], page["lines"][0]["text"]), ("fixture", 2, PAGE_2))

    def test_failing_stage_marks_the_run_for_review_but_the_run_still_finishes(self):
        self.answer_with(openrouter_with_failing_translation)
        response = self.upload_two_page_article()
        run = self.finished_run(response)

        self.assertEqual(run["status"], "needs_review")
        self.assertEqual(run["incomplete_stages"], ["translation"])
        self.assertTrue(run["needs_human_review"])
        translation = run["stages"]["translation"]
        self.assertEqual((translation["status"], translation["attempts"]), ("incomplete", 3))
        self.assertIn("503", translation["error"])
        statuses = self.stage_statuses(run)
        self.assertEqual((statuses["summary"], statuses["knowledge"]), ("completed", "completed"))
        # The romanised text was passed through as the last valid output.
        self.assertEqual(run["outputs"]["translation"], run["outputs"]["romanisation"]["text"])
        self.assertEqual(run["outputs"]["summary"], FAKE_SUMMARY)

        done = self.stream(response.json()["events_url"])[-1]
        self.assertEqual((done["type"], done["status"], done["incomplete_stages"]),
                         ("pipeline_done", "needs_review", ["translation"]))

    def test_flagged_agreement_gate_gives_needs_review(self):
        self.patch("romanisation_agent.default_neural_romaniser", FakeNeural)  # always "ibu pada"
        run = self.finished_run(self.upload_two_page_article())
        self.assertEqual((run["status"], run["incomplete_stages"]), ("needs_review", []))
        self.assertEqual(run["stages"]["agreement_gate"]["status"], "flagged")

    def test_one_failed_page_does_not_stop_the_run(self):
        self.write_fixture("article_1.txt", PAGE_1)  # no fixture for page 2
        run = self.finished_run(self.upload(make_pdf(pages=2)))

        self.assertEqual(run["status"], "needs_review")
        self.assertEqual(run["incomplete_stages"], ["ocr"])
        ocr = run["stages"]["ocr"]
        self.assertEqual((ocr["status"], ocr["failed_pages"]), ("incomplete", [2]))
        self.assertIn("article_2.txt", ocr["error"])
        self.assertEqual(run["outputs"]["ocr_text"], PAGE_1)
        self.assertEqual(run["stages"]["translation"]["status"], "completed")

    def test_ocr_pages_get_their_own_time_limit(self):
        # ERR-16: a CPU-only page can take longer than the fault handler's 180 s default.
        self.assertEqual(job_runner.ocr_page_timeout(), 600)
        os.environ["OCR_PAGE_TIMEOUT_SECONDS"] = "900"
        self.assertEqual(job_runner.ocr_page_timeout(), 900)

        calls = []
        real_run_stage = job_runner.run_stage

        def recording_run_stage(stage, *args, **kwargs):
            calls.append((stage, kwargs.get("timeout")))
            return real_run_stage(stage, *args, **kwargs)

        self.patch("job_runner.run_stage", recording_run_stage)
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        self.finished_run(self.upload(make_pdf(pages=2)))
        self.assertEqual([call for call in calls if call[0].startswith("ocr_page_")],
                         [("ocr_page_1", 900), ("ocr_page_2", 900)])

    def test_ocr_page_over_the_time_limit_is_marked_failed_and_the_run_continues(self):
        os.environ["OCR_PAGE_TIMEOUT_SECONDS"] = "1"
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        real_recognise = FixtureOCRProvider.recognise_page
        done = threading.Event()
        self.addCleanup(done.set)

        def slow_second_page(provider, page):
            if page.page_number == 2:
                done.wait(5)  # longer than the 1 s limit
            return real_recognise(provider, page)

        self.patch("ocr_providers.FixtureOCRProvider.recognise_page", slow_second_page)
        run = self.finished_run(self.upload(make_pdf(pages=2)))
        done.set()
        ocr = run["stages"]["ocr"]
        self.assertEqual((ocr["status"], ocr["failed_pages"]), ("incomplete", [2]))
        self.assertIn("timeout", ocr["error"])
        self.assertEqual(run["outputs"]["ocr_text"], PAGE_1)
        self.assertEqual(run["status"], "needs_review")

    def test_ocr_device_is_recorded(self):
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        run = self.finished_run(self.upload(make_pdf(pages=2)))
        self.assertIsNone(run["stages"]["ocr"]["device"])  # the fixture provider runs no model

        patcher = mock.patch.object(FixtureOCRProvider, "device_in_use", lambda provider: "cpu", create=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        response = self.upload(make_pdf(pages=2))
        run = self.finished_run(response)
        self.assertEqual(run["stages"]["ocr"]["device"], "cpu")
        events = self.stream(f"/api/runs/{run['run_id']}/events")
        ocr_done = [event for event in events if event["type"] == "agent_done" and event["agent"] == "ocr"]
        self.assertEqual(ocr_done[0]["device"], "cpu")

    def test_no_ocr_text_fails_the_run_and_skips_the_agents(self):
        response = self.upload(make_pdf(pages=2))  # no fixtures at all
        run = self.finished_run(response)

        self.assertEqual(run["status"], "failed")
        self.assertIn("No OCR text was produced", run["error"])
        statuses = self.stage_statuses(run)
        self.assertEqual((statuses["render"], statuses["ocr"]), ("completed", "incomplete"))
        for stage in ("agreement_gate", *AGENTS):
            self.assertEqual(statuses[stage], "skipped")
        self.post.assert_not_called()

        events = self.stream(response.json()["events_url"])
        skipped = [event["agent"] for event in events if event["type"] == "agent_skipped"]
        self.assertEqual(skipped, list(AGENTS))
        self.assertEqual((events[-1]["type"], events[-1]["status"]), ("pipeline_done", "failed"))

    def test_render_failure_fails_the_run(self):
        def broken_renderer(*_args, **_kwargs):
            raise RuntimeError("renderer crashed")

        self.patch("job_runner.iter_page_pngs", broken_renderer)
        run = self.finished_run(self.upload_two_page_article())
        statuses = self.stage_statuses(run)
        self.assertEqual((run["status"], statuses["render"], statuses["ocr"]), ("failed", "incomplete", "skipped"))
        self.assertIn("renderer crashed", run["error"])
        self.assertEqual(run["incomplete_stages"], ["render"])

    def test_demo_mock_mode_runs_without_a_key(self):
        del os.environ["OPENROUTER_API_KEY"]
        os.environ["APP_MODE"] = "demo_mock"
        run = self.finished_run(self.upload_two_page_article())
        self.assertEqual(run["mode"], "mock")
        self.assertIn(run["status"], ("completed", "needs_review"))
        self.assertIn("MOCK", run["outputs"]["translation"])
        self.post.assert_not_called()

    def test_text_endpoint_still_works(self):
        response = self.client.post("/api/pipeline/run", json={"jawi_text": f"{PAGE_1} {PAGE_2}"})
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        self.assertEqual(events[0]["type"], "orchestrator_decision")
        self.assertFalse(events[0]["skip_summary"])
        self.assertEqual((events[-1]["type"], events[-1]["incomplete_stages"]), ("pipeline_done", []))


class RunPageImageTests(UploadTestCase):
    """GET /api/runs/{run_id}/pages/{n} serves the rendered page the OCR read."""

    def test_each_page_is_shown_as_a_small_jpeg_and_the_full_png_on_request(self):
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        run = self.finished_run(self.upload(make_pdf(pages=2)))
        for page in (1, 2):
            with self.subTest(page=page):
                url = f"/api/runs/{run['run_id']}/pages/{page}"
                png = render_page_png(self.storage.load(f"documents/{run['document_id']}/original.pdf"), "pdf", page,
                                      run["stages"]["render"]["dpi"])
                self.assertFalse(self.storage.exists(page_image_key(run["document_id"], page)))
                shown = self.client.get(url)
                self.assertEqual((shown.status_code, shown.headers["content-type"]), (200, "image/jpeg"))
                self.assertEqual(shown.headers["x-content-type-options"], "nosniff")
                self.assertTrue(shown.content.startswith(b"\xff\xd8\xff"))
                # Kept when the page was rendered; the full page is rendered again exactly as OCR saw it.
                self.assertEqual(shown.content, self.storage.load(page_preview_key(run["document_id"], page)))
                self.assertEqual(self.client.get(url).content, shown.content)
                full = self.client.get(f"{url}?full=true")
                self.assertEqual((full.status_code, full.headers["content-type"]), (200, "image/png"))
                self.assertEqual(full.content, png)

    def test_page_images_for_ocr_live_only_in_a_temporary_folder_for_the_run(self):
        made = []
        real = job_runner.tempfile.TemporaryDirectory

        def recording(*args, **kwargs):
            folder = real(*args, **kwargs)
            made.append(Path(folder.name))
            return folder

        self.patch("job_runner.tempfile.TemporaryDirectory", recording)
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        run = self.finished_run(self.upload(make_pdf(pages=2)))
        self.assertEqual(run["outputs"]["ocr_text"], f"{PAGE_1}\n{PAGE_2}")
        self.assertEqual(len(made), 1)
        self.assertFalse(made[0].exists())  # deleted when the run ended

    def test_older_run_with_a_kept_png_still_shows_it(self):
        self.write_fixture("scan.txt", PAGE_1)
        run = self.finished_run(self.upload(make_image("png"), name="scan.png"))
        # A run from before 18 Dec 2026: the PNG was kept and the screen copy made on first request.
        legacy = make_image("png")
        self.storage.save(page_image_key(run["document_id"], 1), legacy)
        (self.storage.root / page_preview_key(run["document_id"], 1)).unlink()
        self.runner.previews = job_runner.PreviewCache()  # as after a restart: nothing in memory
        url = f"/api/runs/{run['run_id']}/pages/1"
        self.assertEqual(self.client.get(f"{url}?full=true").content, legacy)
        shown = self.client.get(url)
        self.assertEqual(shown.headers["content-type"], "image/jpeg")
        self.assertEqual(self.storage.load(page_preview_key(run["document_id"], 1)), shown.content)

    def test_large_page_is_scaled_down_for_the_screen(self):
        buffer = io.BytesIO()
        Image.new("RGB", (3200, 4400), (230, 220, 200)).save(buffer, "PNG")
        with Image.open(io.BytesIO(page_preview_jpeg(buffer.getvalue()))) as preview:
            self.assertEqual(preview.format, "JPEG")
            self.assertEqual(preview.size, (PREVIEW_MAX_WIDTH, 2200))

    def test_page_is_still_shown_when_the_small_copy_cannot_be_made(self):
        self.patch("backend.main.page_preview_jpeg", mock.Mock(side_effect=OSError("broken image")))
        self.patch("job_runner.page_preview_jpeg", mock.Mock(side_effect=OSError("broken image")))
        self.write_fixture("scan.txt", PAGE_1)
        run = self.finished_run(self.upload(make_image("png"), name="scan.png"))
        response = self.client.get(f"/api/runs/{run['run_id']}/pages/1")
        self.assertEqual((response.status_code, response.headers["content-type"]), (200, "image/png"))

    def test_image_upload_is_served_as_its_rendered_page(self):
        self.write_fixture("scan.txt", PAGE_1)
        run = self.finished_run(self.upload(make_image("jpeg"), name="scan.jpg"))
        response = self.client.get(f"/api/runs/{run['run_id']}/pages/1?full=true")
        self.assertEqual((response.status_code, response.headers["content-type"]), (200, "image/png"))

    def test_pages_outside_the_run_are_404(self):
        self.write_fixture("scan.txt", PAGE_1)
        run = self.finished_run(self.upload(make_image("png"), name="scan.png"))
        for page in ("0", "2", "-1", "99999"):
            with self.subTest(page=page):
                self.assertEqual(self.client.get(f"/api/runs/{run['run_id']}/pages/{page}").status_code, 404)
        self.assertEqual(self.client.get(f"/api/runs/{run['run_id']}/pages/abc").status_code, 422)
        for run_id in ("0" * 32, "not-a-run-id", "..%2F..%2Fsecret"):
            with self.subTest(run_id=run_id):
                self.assertEqual(self.client.get(f"/api/runs/{run_id}/pages/1").status_code, 404)

    def test_run_whose_rendering_failed_has_no_page_image(self):
        self.patch("job_runner.iter_page_pngs", mock.Mock(side_effect=RuntimeError("renderer crashed")))
        self.write_fixture("scan.txt", PAGE_1)
        run = self.finished_run(self.upload(make_image("png"), name="scan.png"))
        self.assertEqual(run["stages"]["render"]["pages"], 0)
        self.assertEqual(self.client.get(f"/api/runs/{run['run_id']}/pages/1").status_code, 404)


class RunLookupTests(UploadTestCase):
    def test_unknown_run_is_404(self):
        for run_id in ("0" * 32, "not-a-run-id", "..%2F..%2Fsecret"):
            with self.subTest(run_id=run_id):
                self.assertEqual(self.client.get(f"/api/runs/{run_id}").status_code, 404)
                self.assertEqual(self.client.get(f"/api/runs/{run_id}/events").status_code, 404)

    def test_finished_run_can_be_read_after_a_restart(self):
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        run = self.finished_run(self.upload(make_pdf(pages=2)))

        restarted = JobRunner(self.storage, workers=1)
        self.addCleanup(restarted.shutdown)
        reloaded = restarted.get(run["run_id"])
        self.assertIsNone(run.pop("queue"))  # the API adds the queue place; it is not part of the record
        self.assertEqual(reloaded.to_dict(), run)
        self.assertEqual(reloaded.events[-1]["type"], "pipeline_done")

    def test_run_interrupted_by_a_restart_is_reported_as_failed(self):
        run_id = "a" * 32
        record = {
            "run_id": run_id, "status": "running", "model": DEFAULT_MODEL, "mode": "live",
            "incomplete_stages": [], "stages": {name: {"status": "pending"} for name in STAGES},
        }
        saved = json.dumps({"record": record, "events": []}).encode("utf-8")
        self.storage.save(run_key(run_id), saved)

        response = self.client.get(f"/api/runs/{run_id}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "failed")
        self.assertIn("restarted", response.json()["error"])
        events = self.stream(f"/api/runs/{run_id}/events")
        self.assertEqual((events[-1]["type"], events[-1]["status"]), ("pipeline_done", "failed"))

    def test_only_recent_finished_runs_are_kept_in_memory(self):
        self.patch("job_runner.MAX_RUNS_IN_MEMORY", 1)
        self.write_fixture("scan.txt", PAGE_1)
        first = self.finished_run(self.upload(make_image("png"), name="scan.png"))
        second = self.finished_run(self.upload(make_image("png"), name="scan.png"))
        self.finished_run(self.upload(make_image("png"), name="scan.png"))

        self.assertNotIn(first["run_id"], self.runner._runs)
        self.assertLessEqual(len(self.runner._runs), 2)
        # A run dropped from memory is still served from its saved record.
        self.assertEqual(self.client.get(f"/api/runs/{first['run_id']}").json(), first)
        self.assertEqual(self.client.get(f"/api/runs/{second['run_id']}").json()["status"], second["status"])


class FrontendUploadTests(UploadTestCase):
    """The static page can upload a scan and show every stage an upload run reports."""

    def test_page_has_an_upload_control_that_uses_the_upload_route(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        html = page.text
        self.assertIn('id="fileInput" type="file"', html)
        self.assertIn("apiFetch('/api/documents'", html)
        self.assertIn("await followRun(runId)", html)  # the event stream, or polling when it is off or breaks
        self.assertIn("/events/poll?after=", html)

    def test_page_has_a_row_for_every_stage_an_upload_run_reports(self):
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        run = self.finished_run(self.upload(make_pdf(2)))
        events = self.stream(f"/api/runs/{run['run_id']}/events")
        agents = {event["agent"] for event in events if event["type"] in ("agent_start", "agent_done", "agent_skipped")}
        self.assertIn("ocr", agents)

        html = self.client.get("/").text
        for agent in agents:
            self.assertIn(f'id="step-{agent}"', html, f"no pipeline log row for stage {agent!r}")
        self.assertIn('id="card-ocr"', html)  # the OCR text has its own result card



class FrontendReaderViewTests(UploadTestCase):
    """The page opens in a plain Malay reader view; technical details sit behind a toggle."""

    def setUp(self):
        super().setUp()
        self.html = self.client.get("/").text.replace("\r\n", "\n")  # a Windows checkout has CRLF

    def test_page_opens_in_the_reader_view_with_a_technical_toggle(self):
        self.assertIn('class="bg-white min-h-screen view-reader"', self.html)
        self.assertIn('id="techToggle"', self.html)
        self.assertIn("body.view-reader .tech-only { display: none !important; }", self.html)
        self.assertIn('id="card-review"', self.html)

    def test_codes_ratios_and_confidence_are_technical_only(self):
        for element in ('id="card-checks" class="tech-only', 'id="metaBar" class="tech-only',
                        'id="ocrMeta" class="tech-only', 'id="quality-gate-label">',
                        'id="step-orchestrator"\n          class="tech-only'):
            self.assertIn(element, self.html)
        self.assertIn('<span class="tech-only text-xs text-slate-500 flex-1" id="quality-gate-label">', self.html)

    def test_every_counted_flag_code_has_a_malay_sentence(self):
        from output_checks import check_grounding, check_summary, check_translation

        flags = {
            "translation": check_translation("", "x")["flags"]
            + check_translation("the and of to is in that", "x" * 500)["flags"],
            "summary": check_summary("", "x")["flags"] + check_summary("Satu ayat sahaja di sini.", "x")["flags"],
            "grounding": check_grounding("Ali pergi pada 1950.", "Tiada nama.")["flags"],
        }
        script = self.html.split("const FLAG_TEXT_MS = {", 1)[1].split("\n    };", 1)[0]
        # Each stage's entries sit between its own "stage: {" line and the next stage's.
        parts = re.split(r"\n      (\w+): \{", script)
        blocks = dict(zip(parts[1::2], parts[2::2]))
        for stage, stage_flags in flags.items():
            block = blocks[stage]
            for flag in stage_flags:
                self.assertIn(f"{flag['code']}:", block, f"no Malay text for {stage} flag {flag['code']!r}")

    def test_reader_view_shows_the_original_scan_from_the_page_route(self):
        self.assertIn('id="card-scan"', self.html)
        self.assertIn('id="scanImage"', self.html)
        self.assertIn("/pages/${page}", self.html)
        self.assertIn("showScan(event)", self.html)  # shown as soon as the pages are rendered
        self.assertIn("Imej halaman asal", self.html)

    def test_outputs_are_in_tabs_and_print_shows_them_all(self):
        for card in ("ocr", "romanisation", "translation", "summary", "knowledge"):
            self.assertIn(f'data-card="{card}" aria-controls="card-{card}"', self.html)
            self.assertIn(f'<div id="card-{card}" class="hidden box" role="tabpanel">', self.html)
        self.assertIn("MutationObserver(syncOutputTabs)", self.html)
        print_css = self.html.split("@media print", 1)[1].split("</style>", 1)[0]
        self.assertIn(".panel-off { display: block !important; }", print_css)
        self.assertIn("#outputTabsWrap { display: none !important; }", print_css)
        # The scan link opens the full PNG; the image on the page is the small JPEG copy.
        self.assertIn("href = `${url}?full=true`", self.html)

    def test_librarian_corrections_are_marked_in_their_tabs(self):
        self.assertIn('<script src="/assets/text_diff.js"></script>', self.html)
        self.assertEqual(self.client.get("/assets/text_diff.js").status_code, 200)
        for key in ("romanisation", "translation", "summary"):
            self.assertIn(f'id="tabMark-{key}" class="tab-mark hidden"', self.html)
            self.assertIn(f'id="editNote-{key}" class="edit-note hidden"', self.html)
        self.assertIn("TextDiff.diffWords(plain(before), plain(after))", self.html)
        self.assertNotIn("innerHTML = part", self.html)  # changed words are text nodes, never HTML

    def test_a_saved_decision_can_be_changed_by_a_new_review(self):
        self.assertIn("L('Ubah keputusan', 'Change decision')", self.html)
        self.assertIn("(!!human && !review.reopened)", self.html)
        # A second correction starts from the latest corrected text.
        self.assertIn("fixed.translation ?? (outputs.translation || '')", self.html)

    def test_downloads_show_a_malay_error_instead_of_raw_json(self):
        self.assertIn("onclick=\"downloadExport(event, 'docx')\"", self.html)
        self.assertIn("onclick=\"downloadExport(event, 'txt')\"", self.html)
        self.assertIn('id="exportError" role="alert"', self.html)
        self.assertIn("ErrorMessages.translate(err.message, I18n.lang).text", self.html)

    def test_device_errors_are_reported_before_the_other_scripts_load(self):
        head = self.html.split('<script src="/assets/i18n.js"></script>', 1)[0]
        self.assertIn("window.addEventListener('error'", head)
        self.assertIn("window.addEventListener('unhandledrejection'", head)
        self.assertIn("fetch('/api/client-errors'", head)

    def test_no_script_uses_look_behind_which_older_iphones_cannot_parse(self):
        frontend = Path(__file__).resolve().parent.parent / "frontend"
        sources = [self.html] + [path.read_text(encoding="utf-8") for path in frontend.glob("*.js")]
        for source in sources:
            self.assertNotRegex(source, r"\(\?<[!=]")

    def test_llm_text_is_rendered_through_the_safe_markdown_renderer(self):
        self.assertIn('<script src="/assets/safe_markdown.js"></script>', self.html)
        script = self.client.get("/assets/safe_markdown.js")
        self.assertEqual(script.status_code, 200)
        self.assertIn("renderSafeMarkdown", script.text)
        self.assertNotIn("innerHTML", script.text)
        for element in ("translationText", "summaryText"):
            self.assertIn(f"SafeMarkdown.renderSafeMarkdown(document.getElementById('{element}'), result)", self.html)
            self.assertNotIn(f"getElementById('{element}').textContent", self.html)
            self.assertNotIn(f"getElementById('{element}').innerHTML", self.html)

    def test_errors_are_shown_in_malay_through_error_messages_js(self):
        self.assertIn('<script src="/assets/error_messages.js"></script>', self.html)
        script = self.client.get("/assets/error_messages.js")
        self.assertEqual(script.status_code, 200)
        self.assertIn("toMalay", script.text)
        self.assertIn("ErrorMessages.translate(raw, I18n.lang)", self.html)  # inside showError
        self.assertIn('id="errorBox" role="alert"', self.html)
        # The server's English wording is not glued onto a Malay sentence any more.
        self.assertNotIn("Proses gagal: ${event.error}", self.html)

    def test_text_meets_the_contrast_and_size_choices(self):
        # slate-400 on white is 2.56:1, below WCAG 2.2 AA (4.5:1); slate-500 is 4.76:1.
        self.assertNotIn("text-slate-400", self.html)
        # White digits need the 700 shades (5.0:1 or more); the 500 shades are 2.2:1 to 4.2:1.
        for colour in ("blue", "emerald", "violet", "amber"):
            self.assertNotIn(f"bg-{colour}-500 text-white", self.html)
        self.assertNotIn("bg-green-600 text-white", self.html)
        # The texts a librarian reads are 16 px (text-base), not 14 px.
        for element in ("romanizedText", "translationText", "summaryText"):
            tag = re.search(rf'id="{element}" class="([^"]*)"', self.html).group(1)
            self.assertIn("text-base", tag, element)

    def test_banner_logo_is_optional_and_falls_back_to_jawi(self):
        # The logo file is gitignored; a missing file must not leave a broken image.
        self.assertIn('src="/assets/vendor/brand/logo.png"', self.html)
        self.assertIn("onerror=\"this.remove(); document.getElementById('bannerJawi').hidden = false;\"", self.html)
        self.assertIn('id="bannerJawi"', self.html)

    def test_english_view_has_the_same_flag_sentences_and_loads_the_switch(self):
        self.assertIn('<script src="/assets/i18n.js"></script>', self.html)
        self.assertIn('data-lang-choice="en"', self.html)
        def codes(name):
            block = self.html.split(f"const {name} = {{", 1)[1].split("\n    };", 1)[0]
            return set(re.findall(r"\n        (\w+):", block))
        self.assertEqual(codes("FLAG_TEXT_EN"), codes("FLAG_TEXT_MS"))
        script = self.client.get("/assets/i18n.js")
        self.assertEqual(script.status_code, 200)
        self.assertIn("qalam-lang", script.text)

    def test_page_reads_as_a_finished_service(self):
        # No prototype or test wording on the screens a librarian sees.
        for text in ("Projek Tahun Akhir", "peserta", "pengkaji", "sesi ujian", "user acceptance test"):
            self.assertNotIn(text, self.html)
            self.assertNotIn(text, (Path(__file__).resolve().parent.parent / "frontend" / "login.html").read_text(encoding="utf-8"))

    def test_page_has_no_em_dash(self):
        self.assertNotIn("\u2014", self.html)
        self.assertNotIn("\u2014", self.client.get("/assets/safe_markdown.js").text)
        self.assertNotIn("\u2014", self.client.get("/assets/error_messages.js").text)


if __name__ == "__main__":
    unittest.main()
