"""
Queue visibility, the busy limit, and recovery after a restart: what a remote participant meets
when several people upload at once through the tunnel (QATD ERR-21 to ERR-23).

Runs are held in OCR by a provider that waits for the test to release it, so the queue can be
looked at while it is full. Storage is a temporary folder and OpenRouter is faked.
"""

import json
import os
import threading
import types
from unittest import mock

import run_server
from job_runner import RESTART_ERROR, JobRunner, run_key
from ocr_providers import FixtureOCRProvider
from tests.support import make_image
from tests.test_upload_jobs import PAGE_1, UploadTestCase

STAGES_RUNNING = {"render": "completed", "ocr": "running"}


class HeldProvider(FixtureOCRProvider):
    """Reads the fixture text, but only after the test sets `release` (one shared gate)."""

    def __init__(self, fixture_dir, release):
        super().__init__(fixture_dir)
        self.release = release
        self.started = threading.Semaphore(0)

    def recognise_page(self, page):
        self.started.release()
        if not self.release.wait(timeout=30):
            raise TimeoutError("test never released the provider")
        return super().recognise_page(page)


class QueueTestCase(UploadTestCase):
    def setUp(self):
        super().setUp()
        self.write_fixture("article.txt", PAGE_1)
        self.release = threading.Event()
        self.addCleanup(self.release.set)  # never leave a job thread waiting
        self.provider = HeldProvider(self.fixtures, self.release)
        self.patch("backend.main.build_ocr_provider", lambda: self.provider)

    def upload_png(self):
        response = self.upload(make_image("png"), name="article.png")
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()

    def wait_until_first_run_is_in_ocr(self):
        self.assertTrue(self.provider.started.acquire(timeout=10), "first run never reached OCR")


class QueuePositionTests(QueueTestCase):
    def test_waiting_runs_show_their_place_and_an_estimated_wait(self):
        os.environ["RUN_SECONDS_ESTIMATE"] = "120"
        first = self.upload_png()
        self.wait_until_first_run_is_in_ocr()
        second, third = self.upload_png(), self.upload_png()

        self.assertIsNone(self.client.get(f"/api/runs/{first['run_id']}").json()["queue"])
        self.assertEqual(second["queue"], {"position": 2, "ahead": 1, "workers": 1, "estimated_wait_seconds": 120})
        third_queue = self.client.get(f"/api/runs/{third['run_id']}").json()["queue"]
        self.assertEqual((third_queue["ahead"], third_queue["estimated_wait_seconds"]), (2, 240))

        poll = self.client.get(f"/api/runs/{third['run_id']}/events/poll?after=0&wait=0").json()
        self.assertEqual(poll["queue"]["position"], 3)
        self.assertFalse(poll["finished"])
        self.assertEqual(self.client.get("/api/health").json()["queue"], {"unfinished": 3, "max": 10, "workers": 1})

        self.release.set()
        for job in (first, second, third):
            run = self.runner.get(job["run_id"])
            self.assertTrue(run.wait_finished(timeout=30))
            self.assertIn(run.to_dict()["status"], ("completed", "needs_review"))  # not failed
            poll = self.client.get(f"/api/runs/{job['run_id']}/events/poll?after=0&wait=0").json()
            self.assertIsNone(poll["queue"])
        self.assertEqual(self.client.get("/api/health").json()["queue"]["unfinished"], 0)

    def test_estimate_uses_how_long_finished_runs_took(self):
        self.runner._durations = [60.0, 100.0]
        self.upload_png()
        self.wait_until_first_run_is_in_ocr()
        second = self.upload_png()
        self.assertEqual(second["queue"]["estimated_wait_seconds"], 80)

    def test_the_event_stream_tells_a_waiting_run_its_place_without_storing_it(self):
        self.upload_png()
        self.wait_until_first_run_is_in_ocr()
        second = self.upload_png()
        self.patch("backend.main.SSE_KEEPALIVE_SECONDS", 0.05)

        reader = threading.Timer(0.3, self.release.set)
        reader.start()
        self.addCleanup(reader.cancel)
        events = self.stream(f"/api/runs/{second['run_id']}/events")

        self.assertEqual(events[0]["type"], "queue_status")
        self.assertEqual(events[0]["position"], 2)
        self.assertEqual(events[-1]["type"], "pipeline_done")
        stored = self.runner.get(second["run_id"]).events
        self.assertNotIn("queue_status", {event["type"] for event in stored})
        # A client that falls back to polling counts only stored events, so nothing is replayed twice.
        stream_stage_events = [event for event in events if event["type"] != "queue_status"]
        self.assertEqual(len(stream_stage_events), len(stored))


class BusyLimitTests(QueueTestCase):
    def test_upload_over_the_queue_limit_is_refused_and_not_stored(self):
        os.environ["MAX_QUEUED_RUNS"] = "2"
        self.upload_png()
        self.wait_until_first_run_is_in_ocr()
        self.upload_png()
        files_before = self.stored_files()

        response = self.upload(make_image("png"), name="article.png")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["retry-after"], "300")
        self.assertIn("The system is busy: 2 documents are waiting", response.json()["detail"])
        self.assertEqual(self.stored_files(), files_before)

        self.release.set()
        for run in list(self.runner._runs.values()):
            self.assertTrue(run.wait_finished(timeout=30))
        self.assertEqual(self.upload(make_image("png"), name="article.png").status_code, 202)


class RestartRecoveryTests(UploadTestCase):
    def save_unfinished_run(self, run_id, status):
        record = {
            "run_id": run_id, "document_id": "d" * 32, "file_name": "lost.pdf", "file_type": "pdf",
            "page_count": 1, "status": status, "created_at": "2026-12-24T01:00:00+00:00",
            "started_at": None, "finished_at": None, "model": "m", "mode": "live", "ocr_provider": "fixture",
            "stages": {name: {"status": STAGES_RUNNING.get(name, "pending")} for name in
                       ("render", "ocr", "romanisation", "agreement_gate", "translation", "summary", "knowledge")},
            "incomplete_stages": [], "needs_human_review": False, "output_checks": {}, "provenance": {},
            "outputs": {}, "error": None, "reviews": [],
        }
        self.storage.save(run_key(run_id), json.dumps({"record": record, "events": []}).encode("utf-8"))

    def test_runs_cut_off_by_a_restart_are_failed_when_the_server_starts(self):
        running, pending = "a" * 32, "b" * 32
        self.save_unfinished_run(running, "running")
        self.save_unfinished_run(pending, "pending")
        mirror = mock.Mock()

        runner = JobRunner(self.storage, workers=1, mirror=mirror)
        self.addCleanup(runner.shutdown)

        for run_id in (running, pending):
            saved = json.loads(self.storage.load(run_key(run_id)))
            self.assertEqual(saved["record"]["status"], "failed")
            self.assertEqual(saved["record"]["error"], RESTART_ERROR)
            self.assertEqual(saved["events"][-1]["type"], "pipeline_done")
        stages = json.loads(self.storage.load(run_key(running)))["record"]["stages"]
        self.assertEqual(stages["ocr"]["status"], "incomplete")  # no step is left spinning
        self.assertEqual(mirror.submit.call_count, 2)  # Supabase gets the final status too
        self.patch("backend.main._job_runner", runner)
        statuses = {run["run_id"]: run["status"] for run in self.client.get("/api/runs").json()["runs"]}
        self.assertEqual(statuses, {running: "failed", pending: "failed"})

    def test_finished_and_unreadable_records_are_left_alone(self):
        self.write_fixture("article.txt", PAGE_1)
        done = self.finished_run(self.upload(make_image("png"), name="article.png"))
        before = self.storage.load(run_key(done["run_id"]))
        self.storage.save(run_key("c" * 32), b"{not json")

        runner = JobRunner(self.storage, workers=1)
        self.addCleanup(runner.shutdown)

        self.assertEqual(runner.recover_interrupted_runs(), [])
        self.assertEqual(self.storage.load(run_key(done["run_id"])), before)


class KeepAwakeTests(UploadTestCase):
    def test_does_nothing_outside_windows(self):
        self.assertFalse(run_server.keep_awake("linux"))

    def test_asks_windows_to_stay_awake(self):
        kernel32 = mock.Mock()
        kernel32.SetThreadExecutionState.return_value = 1
        fake_ctypes = types.SimpleNamespace(windll=types.SimpleNamespace(kernel32=kernel32))
        with mock.patch.dict("sys.modules", {"ctypes": fake_ctypes}):
            self.assertTrue(run_server.keep_awake("win32"))
        kernel32.SetThreadExecutionState.assert_called_once_with(
            run_server.ES_CONTINUOUS | run_server.ES_SYSTEM_REQUIRED
        )

    def test_on_by_default_with_tunnel_only(self):
        os.environ["ACCESS_PASSWORD"] = "a-long-password"
        for argv, expected in ((["--tunnel"], True), ([], False), (["--tunnel", "--no-keep-awake"], False),
                               (["--keep-awake"], True)):
            with self.subTest(argv=argv):
                calls = []
                self.patch("run_server.keep_awake", lambda: calls.append(1) or True)
                with mock.patch("uvicorn.run"), mock.patch("builtins.print"):
                    run_server.main(argv)
                self.assertEqual(bool(calls), expected)
