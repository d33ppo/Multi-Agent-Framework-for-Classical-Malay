"""
System tests: the whole system as a librarian meets it, only through HTTP, with the session
password on and polling instead of the event stream (the hands-on UAT setup through a Cloudflare
quick tunnel). QATD ST-01 to ST-06.

Only what needs a GPU, the internet or a paid key is replaced: OCR reads fixture text, OpenRouter
answers from a fake (tests/support.py) and the romanisers are small stand-ins. Everything else is
the real code: password gate, upload checks, storage, job runner and queue, render, fault handler,
agreement gate, LangChain chain, output checks, export, review and history.
"""

import io
import os
import threading

import docx
import pymupdf
from fastapi.testclient import TestClient

from backend.main import app
from job_runner import RESTART_ERROR, JobRunner
from ocr_providers import FixtureOCRProvider
from tests.support import FAKE_TRANSLATION, FakeResponse, fake_openrouter, make_image, make_pdf
from tests.test_upload_jobs import PAGE_1, PAGE_2, UploadTestCase

PASSWORD = "tiga-perkataan-melayu-7"
DOCUMENT = "1950_07_003"
TERMINAL = ("completed", "needs_review", "failed")


class HeldProvider(FixtureOCRProvider):
    """Fixture OCR that waits for the test to set `release` before reading each page."""

    def __init__(self, fixture_dir, release):
        super().__init__(fixture_dir)
        self.release = release
        self.started = threading.Semaphore(0)
        self._lock = threading.Lock()
        self.active = self.most_active = 0

    def recognise_page(self, page):
        with self._lock:
            self.active += 1
            self.most_active = max(self.most_active, self.active)
        try:
            self.started.release()
            if not self.release.wait(timeout=60):
                raise TimeoutError("the test never released OCR")
            return super().recognise_page(page)
        finally:
            with self._lock:
                self.active -= 1


class SystemTestCase(UploadTestCase):
    """The UAT server setup: password gate on, polling mode, OCR fixtures for the UAT article."""

    def setUp(self):
        super().setUp()
        os.environ.update(ACCESS_PASSWORD=PASSWORD, LIVE_EVENTS="false")
        self.write_fixture(f"{DOCUMENT}_1.txt", PAGE_1)
        self.write_fixture(f"{DOCUMENT}_2.txt", PAGE_2)
        self.release = threading.Event()
        self.addCleanup(self.release.set)  # runs before the job runner shuts down

    def hold_ocr(self):
        provider = HeldProvider(self.fixtures, self.release)
        self.patch("backend.main.build_ocr_provider", lambda: provider)
        return provider

    def librarian(self):
        """A new browser: its own cookies, logged in with the session password."""
        client = TestClient(app)
        response = client.post("/api/login", json={"password": PASSWORD})
        self.assertEqual(response.status_code, 204, response.text)
        return client

    def upload_as(self, client, data=None, name=f"{DOCUMENT}.pdf"):
        files = {"file": (name, make_pdf(pages=2) if data is None else data, "application/pdf")}
        return client.post("/api/documents", files=files)

    def follow(self, client, run_id, after=0, max_calls=200):
        """Poll like the page does until the run finishes. Returns the events received."""
        events = []
        for _ in range(max_calls):
            batch = client.get(f"/api/runs/{run_id}/events/poll?after={after}&wait=5")
            self.assertEqual(batch.status_code, 200, batch.text)
            body = batch.json()
            events += body["events"]
            after = body["next"]
            if body["finished"]:
                return events
        self.fail(f"run {run_id} did not finish")


class LibrarianJourneyTests(SystemTestCase):
    """ST-01: log in, upload, follow, read, see the scan, export, review, history, log out."""

    def test_full_journey_through_http(self):
        stranger = TestClient(app)
        self.assertEqual(stranger.get("/api/runs").status_code, 401)
        self.assertEqual(stranger.get("/", follow_redirects=False).headers["location"], "/login")
        self.assertEqual(stranger.post("/api/login", json={"password": "salah-sama-sekali"}).status_code, 401)

        client = self.librarian()
        config = client.get("/api/config").json()
        self.assertEqual((config["live_events"], config["access_gate"]), (False, True))

        accepted = self.upload_as(client)
        self.assertEqual(accepted.status_code, 202, accepted.text)
        run_id = accepted.json()["run_id"]
        events = self.follow(client, run_id)

        done = events[-1]
        self.assertEqual((done["type"], done["status"], done["error"]), ("pipeline_done", "completed", None))
        started = [event["agent"] for event in events if event["type"] == "agent_start"]
        self.assertEqual(started[:3], ["render", "ocr", "romanisation"])
        self.assertIn("translation", started)
        self.assertEqual([e["type"] for e in events].count("pipeline_done"), 1)

        run = client.get(f"/api/runs/{run_id}").json()
        self.assertEqual(run["status"], "completed")
        self.assertIn(PAGE_1, run["outputs"]["ocr_text"])
        self.assertEqual(run["outputs"]["translation"], FAKE_TRANSLATION)
        self.assertIsNone(run["queue"])

        page = client.get(f"/api/runs/{run_id}/pages/1")
        self.assertEqual((page.status_code, page.headers["content-type"]), (200, "image/jpeg"))
        self.assertEqual(client.get(f"/api/runs/{run_id}/pages/3").status_code, 404)

        word = client.get(f"/api/runs/{run_id}/export?format=docx")
        self.assertEqual(word.status_code, 200)
        text = "\n".join(p.text for p in docx.Document(io.BytesIO(word.content)).paragraphs)
        self.assertIn(FAKE_TRANSLATION, text)

        correction = "Ibu pada zaman dahulu dihormati oleh seluruh keluarga."
        review = client.post(f"/api/runs/{run_id}/reviews", json={
            "decision": "corrected", "reviewer": "P1", "note": "nama disemak",
            "corrections": {"translation": correction},
        })
        self.assertEqual(review.status_code, 201, review.text)
        after = client.get(f"/api/runs/{run_id}").json()
        self.assertEqual(after["outputs"]["translation"], FAKE_TRANSLATION)  # AI text kept
        self.assertEqual(after["status"], "completed")  # status unchanged by a review
        plain = client.get(f"/api/runs/{run_id}/export?format=txt").text
        self.assertIn(correction, plain)
        self.assertIn("P1", plain)

        history = client.get("/api/runs").json()["runs"]
        self.assertEqual((history[0]["run_id"], history[0]["review"]["decision"]), (run_id, "corrected"))

        self.assertEqual(client.post("/api/logout").status_code, 204)
        self.assertEqual(client.get("/api/runs").status_code, 401)


class ConcurrentUsersTests(SystemTestCase):
    """ST-02: six librarians upload at the same moment, as in the UAT window."""

    USERS = 6

    def test_six_users_at_once_are_queued_in_order_and_all_finish(self):
        provider = self.hold_ocr()
        clients = [self.librarian() for _ in range(self.USERS)]
        accepted = [None] * self.USERS
        gate = threading.Barrier(self.USERS)

        def upload(index):
            gate.wait()
            accepted[index] = self.upload_as(clients[index])

        threads = [threading.Thread(target=upload, args=(i,)) for i in range(self.USERS)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        self.assertTrue(all(r is not None and r.status_code == 202 for r in accepted), [getattr(r, "text", r) for r in accepted])
        run_ids = [r.json()["run_id"] for r in accepted]
        self.assertTrue(provider.started.acquire(timeout=10), "no run reached OCR")

        # While OCR is held: one run is working, the other five know their place.
        queues = [clients[i].get(f"/api/runs/{run_id}").json()["queue"] for i, run_id in enumerate(run_ids)]
        self.assertEqual(sum(queue is None for queue in queues), 1)
        self.assertEqual(sorted(q["position"] for q in queues if q), [2, 3, 4, 5, 6])
        self.assertEqual(clients[0].get("/api/health").json()["queue"]["unfinished"], self.USERS)

        self.release.set()
        results = {}

        def follow(index):
            results[index] = self.follow(clients[index], run_ids[index])

        followers = [threading.Thread(target=follow, args=(i,)) for i in range(self.USERS)]
        for thread in followers:
            thread.start()
        for thread in followers:
            thread.join(timeout=60)

        self.assertEqual(len(results), self.USERS)
        for index, run_id in enumerate(run_ids):
            events = results[index]
            self.assertEqual(events[-1]["type"], "pipeline_done")
            self.assertEqual(events[-1]["status"], "completed")
            self.assertEqual(len(events), len(self.runner.get(run_id).events))  # nothing lost or repeated
        self.assertEqual(provider.most_active, 1)  # JOB_WORKERS=1: one run at a time, never two at once
        self.assertEqual(len(clients[0].get("/api/runs").json()["runs"]), self.USERS)


class FailureInjectionTests(SystemTestCase):
    """ST-03 to ST-05: credit runs out mid-session, the server restarts, the connection drops."""

    def count_calls(self, responder):
        calls = []

        def counted(url, **kwargs):
            calls.append(kwargs["json"]["messages"][0]["content"][:40])
            return responder(url, **kwargs)

        self.answer_with(counted)
        return calls

    def test_credit_runs_out_then_is_topped_up(self):
        client = self.librarian()
        first = self.upload_as(client).json()["run_id"]
        self.assertEqual(self.follow(client, first)[-1]["status"], "completed")

        calls = self.count_calls(lambda url, **kwargs: FakeResponse('{"error":"Insufficient credits"}', status_code=402))
        second = self.upload_as(client).json()["run_id"]
        done = self.follow(client, second)[-1]
        run = client.get(f"/api/runs/{second}").json()

        self.assertEqual(done["status"], "needs_review")  # not failed: OCR and Rumi are still useful
        self.assertIn("translation", run["incomplete_stages"])
        self.assertIn("402", run["stages"]["translation"]["error"])
        self.assertEqual(run["stages"]["translation"]["attempts"], 1)  # no retry on a 402
        self.assertEqual(len(calls), len(set(calls)), "an LLM stage was retried after a 402")
        self.assertIn(PAGE_1, run["outputs"]["ocr_text"])
        self.assertTrue(run["outputs"]["romanisation"]["text"])
        self.assertEqual(client.get(f"/api/runs/{second}/export?format=docx").status_code, 200)

        self.answer_with(fake_openrouter)  # credit added: no restart needed
        third = self.upload_as(client).json()["run_id"]
        self.assertEqual(self.follow(client, third)[-1]["status"], "completed")

    def test_server_restart_during_a_run(self):
        provider = self.hold_ocr()
        client = self.librarian()
        lost = self.upload_as(client).json()["run_id"]
        self.assertTrue(provider.started.acquire(timeout=10))

        restarted = JobRunner(self.storage, workers=1)  # a new process on the same storage folder
        self.addCleanup(restarted.shutdown)
        self.patch("backend.main._job_runner", restarted)

        events = self.follow(client, lost)
        self.assertEqual((events[-1]["status"], events[-1]["error"]), ("failed", RESTART_ERROR))
        record = client.get(f"/api/runs/{lost}").json()
        self.assertNotIn("running", {stage["status"] for stage in record["stages"].values()})
        self.assertEqual(client.get("/api/runs").json()["runs"][0]["status"], "failed")

        # The librarian uploads again on the restarted server, and it works.
        self.patch("backend.main.build_ocr_provider", lambda: FixtureOCRProvider(self.fixtures))
        again = self.upload_as(client).json()["run_id"]
        self.assertEqual(self.follow(client, again)[-1]["status"], "completed")

    def test_connection_drop_then_resume_in_a_new_page(self):
        provider = self.hold_ocr()
        client = self.librarian()
        run_id = self.upload_as(client).json()["run_id"]
        self.assertTrue(provider.started.acquire(timeout=10))

        before = client.get(f"/api/runs/{run_id}/events/poll?after=0&wait=0").json()
        seen = before["next"]
        self.assertGreater(seen, 0)
        self.assertFalse(before["finished"])

        # The tunnel drops; the run carries on in the server.
        self.release.set()
        self.assertTrue(self.runner.get(run_id).wait_finished(timeout=30))

        # The page is reloaded (new cookies, logs in again) and carries on from the events it had.
        rest = self.follow(self.librarian(), run_id, after=seen)
        self.assertEqual(before["events"] + rest, self.runner.get(run_id).events)
        self.assertEqual(rest[-1]["type"], "pipeline_done")


class BadInputTests(SystemTestCase):
    """ST-06: every refused upload stores nothing, and the system still works afterwards."""

    def test_refusals_then_a_good_upload(self):
        os.environ.update(MAX_UPLOAD_MB="1", MAX_UPLOAD_PAGES="3", MAX_QUEUED_RUNS="1")
        client = self.librarian()

        locked = pymupdf.open(stream=make_pdf(pages=1), filetype="pdf").tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="pemilik", user_pw="pengguna"
        )
        refused = {
            "a Word file named .pdf": (b"PK\x03\x04 not a pdf", "laporan.pdf", 400),
            "damaged PDF": (b"%PDF-1.7 broken", "rosak.pdf", 422),
            "password-protected PDF": (locked, "berkunci.pdf", 422),
            "too many pages": (make_pdf(pages=4), "panjang.pdf", 413),
            "too large": (b"%PDF-" + b"0" * (1024 * 1024 + 10), "besar.pdf", 413),
        }
        for case, (data, name, status) in refused.items():
            with self.subTest(case=case):
                self.assertEqual(self.upload_as(client, data, name).status_code, status)
        self.assertEqual(self.stored_files(), [])

        provider = self.hold_ocr()
        first = self.upload_as(client)
        self.assertEqual(first.status_code, 202)
        self.assertTrue(provider.started.acquire(timeout=10))
        busy = self.upload_as(client)
        self.assertEqual(busy.status_code, 503)
        self.assertIn("busy", busy.json()["detail"])

        self.release.set()
        self.assertEqual(self.follow(client, first.json()["run_id"])[-1]["status"], "completed")
        self.write_fixture(f"{DOCUMENT}.txt", PAGE_1)
        image = self.upload_as(client, make_image("png"), f"{DOCUMENT}.png")
        self.assertEqual(image.status_code, 202)
        self.assertIn(self.follow(client, image.json()["run_id"])[-1]["status"], TERMINAL)
