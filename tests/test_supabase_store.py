"""
Tests for Supabase as the only store (supabase_store.py, STORAGE_BACKEND=supabase).

Supabase is never called. FakeSupabase answers the few Storage and PostgREST requests the backend
makes, from memory, and can be switched "down" (connection refused) or made to fail a number of
requests first. The upload tests reuse the setup of test_upload_jobs.py (fixture OCR, fake
OpenRouter), with the job runner built on the Supabase store instead of a local folder.
"""

from __future__ import annotations

import copy
import json
import os
import unittest
from urllib.parse import unquote

import requests

from backend.main import build_job_runner
from document_storage import STORAGE_UNAVAILABLE_MESSAGE, LocalStorage, StorageUnavailableError
from job_runner import JobRunner, page_image_key, page_preview_key, review_key
from pdf_render import render_page_png
from supabase_store import SupabaseRunStore, SupabaseStorage, build_supabase_store
from supabase_sync import SupabaseError, SupabaseMirror
from tests.support import EnvTestCase, make_image, make_pdf
from tests.test_upload_jobs import PAGE_1, PAGE_2, UploadTestCase

URL = "https://x.supabase.co"
SECRET = "sb_secret_TEST_ONLY_not_a_real_key"
BUCKET = "qalam"


class Answer:
    def __init__(self, status_code=200, body=b"", headers=None):
        self.status_code = status_code
        self.content = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.text = self.content.decode("utf-8", "replace")
        self.headers = headers or {}

    def json(self):
        return json.loads(self.content)


class FakeSupabase:
    """An in-memory Supabase: one Storage bucket and the four tables, enough for supabase_store."""

    KEYS = {"documents": ("id",), "pipeline_runs": ("id",), "stage_results": ("run_id", "stage"),
            "reviews": ("run_id", "review_number")}

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.tables: dict[str, dict[tuple, dict]] = {table: {} for table in self.KEYS}
        self.down = False
        self.fail_next = 0          # answer this many requests with HTTP 503 first
        self.lose_next_answer = 0   # do this many writes, then time out as if the answer was lost
        self.requests: list[tuple[str, str]] = []
        self.headers_seen: list[dict] = []

    # The requests.Session methods the backend calls.
    def post(self, url, **kwargs):
        return self._handle("POST", url, **kwargs)

    def get(self, url, **kwargs):
        return self._handle("GET", url, **kwargs)

    def head(self, url, **kwargs):
        return self._handle("HEAD", url, **kwargs)

    def delete(self, url, **kwargs):
        return self._handle("DELETE", url, **kwargs)

    def _handle(self, method, url, params=None, json=None, data=None, headers=None, timeout=None):
        assert timeout is not None, "every Supabase request needs a time limit"
        self.requests.append((method, url))
        self.headers_seen.append(headers or {})
        if self.down:
            raise requests.ConnectionError("no network")
        if self.fail_next:
            self.fail_next -= 1
            return Answer(503, {"message": "busy"})
        path = url[len(URL):]
        if path.startswith("/storage/v1/"):
            answer = self._storage(method, unquote(path[len("/storage/v1/"):]), data, headers or {})
        else:
            answer = self._rest(method, path[len("/rest/v1/"):], params or {}, json)
        if method == "POST" and self.lose_next_answer:
            self.lose_next_answer -= 1
            raise requests.Timeout("read timed out")
        return answer

    def _storage(self, method, path, data, headers):
        if path == f"bucket/{BUCKET}":
            return Answer(200, {"id": BUCKET, "public": False})
        if path.startswith("bucket/"):
            return Answer(400, {"statusCode": "404", "error": "Bucket not found"})
        if method == "DELETE" and path.startswith(f"object/{BUCKET}/"):
            self.objects.pop(path[len(f"object/{BUCKET}/"):], None)
            return Answer(200, [])
        if method == "POST" and path.startswith(f"object/{BUCKET}/"):
            key = path[len(f"object/{BUCKET}/"):]
            if key in self.objects and headers.get("x-upsert") != "true":
                return Answer(400, {"statusCode": "409", "error": "Duplicate", "message": "The resource already exists"})
            self.objects[key] = bytes(data)
            return Answer(200, {"Key": f"{BUCKET}/{key}"})
        if path.startswith(f"object/authenticated/{BUCKET}/"):
            key = path[len(f"object/authenticated/{BUCKET}/"):]
            if key not in self.objects:
                return Answer(400, b"" if method == "HEAD" else {"statusCode": "404", "error": "not_found"})
            return Answer(200, b"" if method == "HEAD" else self.objects[key])
        raise AssertionError(f"unexpected storage request {method} {path}")

    def _rest(self, method, table, params, rows):
        if method == "POST":
            for row in rows:
                key = tuple(row[name] for name in self.KEYS[table])
                self.tables[table][key] = {**self.tables[table].get(key, {}), **copy.deepcopy(row)}
            return Answer(201, b"")
        found = list(self.tables[table].values())
        for name, condition in params.items():
            if name in ("select", "order", "limit"):
                continue
            if condition.startswith("eq."):
                found = [row for row in found if row.get(name) == condition[3:]]
            elif condition.startswith("in.("):
                found = [row for row in found if row.get(name) in condition[4:-1].split(",")]
            elif condition == "not.is.null":
                found = [row for row in found if row.get(name) is not None]
        if params.get("order") == "created_at.desc":
            found.sort(key=lambda row: row.get("created_at") or "", reverse=True)
        if "limit" in params:
            found = found[: int(params["limit"])]
        return Answer(200, [self._select(table, row, params.get("select", "*")) for row in found],
                      {"content-range": f"0-0/{len(self.tables[table])}"})

    def _select(self, table, row, select):
        if select == "*":
            return row
        out = {}
        for part in self._split(select):
            if part.startswith("documents("):
                document = self.tables["documents"].get((row["document_id"],), {})
                out["documents"] = {name: document.get(name) for name in part[10:-1].split(",")}
            elif part.startswith("reviews("):
                names = part[8:-1].split(",")
                out["reviews"] = [{name: review.get(name) for name in names}
                                  for review in self.tables["reviews"].values() if review["run_id"] == row["id"]]
            elif ":" in part:
                alias, path = part.split(":")
                column, key = path.split("->")
                out[alias] = (row.get(column) or {}).get(key)
            else:
                out[part] = row.get(part)
        return out

    @staticmethod
    def _split(select):
        parts, depth, current = [], 0, ""
        for char in select:
            depth += char == "("
            depth -= char == ")"
            if char == "," and depth == 0:
                parts.append(current)
                current = ""
            else:
                current += char
        return parts + [current]

    def run_row(self, run_id):
        from supabase_sync import _uuid

        return self.tables["pipeline_runs"].get((_uuid(run_id),))


def make_client(fake):
    return SupabaseMirror(url=URL, key=SECRET, session=fake)


class SupabaseStorageTests(EnvTestCase):
    def setUp(self):
        super().setUp()
        self.fake = FakeSupabase()
        self.storage = SupabaseStorage(make_client(self.fake), BUCKET)

    def test_save_load_exists_and_write_once(self):
        self.storage.save("documents/abc/original.pdf", b"%PDF-1")
        self.assertEqual(self.storage.load("documents/abc/original.pdf"), b"%PDF-1")
        self.assertTrue(self.storage.exists("documents/abc/original.pdf"))
        self.assertFalse(self.storage.exists("documents/abc/other.pdf"))
        with self.assertRaises(FileExistsError):
            self.storage.save("documents/abc/original.pdf", b"changed")
        self.assertEqual(self.storage.load("documents/abc/original.pdf"), b"%PDF-1")
        with self.assertRaises(FileNotFoundError):
            self.storage.load("documents/abc/missing.pdf")

    def test_secret_key_goes_in_the_apikey_header_only(self):
        self.storage.save("runs/a/ocr/ocr_text.txt", "ايبو".encode("utf-8"))
        headers = self.fake.headers_seen[-1]
        self.assertEqual(headers["apikey"], SECRET)
        self.assertNotIn("Authorization", headers)  # a new secret key is not a JWT
        self.assertEqual(headers["Content-Type"], "text/plain; charset=utf-8")

    def test_busy_supabase_is_retried(self):
        self.fake.fail_next = 2
        self.storage.save("documents/abc/original.pdf", b"%PDF-1")
        self.assertEqual(self.storage.load("documents/abc/original.pdf"), b"%PDF-1")
        self.assertEqual(len(self.fake.requests), 4)

    def test_upload_whose_answer_was_lost_is_not_reported_as_a_duplicate(self):
        self.fake.lose_next_answer = 1
        self.storage.save("documents/abc/original.pdf", b"%PDF-1")  # the retry finds our own file
        self.assertEqual(self.fake.objects["documents/abc/original.pdf"], b"%PDF-1")

    def test_supabase_down_raises_a_storage_error_without_the_key(self):
        self.fake.down = True
        with self.assertRaises(StorageUnavailableError) as caught:
            self.storage.save("documents/abc/original.pdf", b"%PDF-1")
        self.assertIsInstance(caught.exception, SupabaseError)
        self.assertNotIn(SECRET, str(caught.exception))
        self.assertEqual(len(self.fake.requests), 3)  # three attempts, then give up

    def test_keys_cannot_leave_their_folder(self):
        for key in ("../secret", "/etc/passwd", "runs//x", "runs/../x", ""):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.storage.save(key, b"x")

    def test_check_reports_a_private_bucket_and_the_probe_leaves_nothing(self):
        self.assertEqual(self.storage.check(), {"bucket": BUCKET, "public": False})
        self.storage.probe()
        self.assertEqual(self.fake.objects, {})
        self.assertIn("DELETE", [method for method, _ in self.fake.requests])
        with self.assertRaises(SupabaseError):
            SupabaseStorage(make_client(self.fake), "other").check()

    def test_needs_url_and_key(self):
        with self.assertRaises(ValueError):
            SupabaseStorage(SupabaseMirror(url="", key=""))


class SupabaseUploadTestCase(UploadTestCase):
    """The upload journey with Supabase as the only store."""

    def setUp(self):
        super().setUp()
        self.fake = FakeSupabase()
        self.use_supabase()

    def use_supabase(self):
        self.runner.shutdown()
        client = make_client(self.fake)
        self.bucket = SupabaseStorage(client, BUCKET)
        self.store = SupabaseRunStore(client, self.bucket)
        self.runner = JobRunner(self.bucket, workers=1, store=self.store)
        self.patch("backend.main._job_runner", self.runner)
        self.addCleanup(self.runner.shutdown)
        return self.runner

    def finished_run(self, response):
        run = super().finished_run(response)
        self.settle()
        return run

    def settle(self):
        """Wait until the job thread has made its final save and the background saves are sent."""
        self.runner._pool.submit(lambda: None).result(timeout=30)
        self.store.wait_for_saves()

    def upload_article(self):
        self.write_fixture("article_1.txt", PAGE_1)
        self.write_fixture("article_2.txt", PAGE_2)
        return self.finished_run(self.upload(make_pdf(pages=2)))


class SupabaseJourneyTests(SupabaseUploadTestCase):
    def test_files_go_to_the_bucket_and_the_run_to_the_table(self):
        run = self.upload_article()
        self.assertEqual(run["status"], "completed")
        document, folder = f"documents/{run['document_id']}", f"runs/{run['run_id']}"
        self.assertEqual(sorted(self.fake.objects), [
            f"{document}/original.pdf",
            f"{document}/preview/page_0001.jpg",
            f"{document}/preview/page_0002.jpg",
            f"{folder}/ocr/ocr_text.txt",
            f"{folder}/ocr/page_0001.json",
            f"{folder}/ocr/page_0002.json",
        ])
        self.assertEqual(self.fake.objects[f"{folder}/ocr/ocr_text.txt"].decode("utf-8"), f"{PAGE_1}\n{PAGE_2}")
        row = self.fake.run_row(run["run_id"])
        self.assertEqual((row["status"], row["record"]["status"]), ("completed", "completed"))
        self.assertEqual(row["record"]["outputs"]["ocr_text"], f"{PAGE_1}\n{PAGE_2}")
        self.assertEqual(row["translation"], run["outputs"]["translation"])  # text columns are filled too
        self.assertEqual(row["events"][-1]["type"], "pipeline_done")
        self.assertEqual(len(self.fake.tables["stage_results"]), 7)
        self.assertEqual(len(self.fake.tables["documents"]), 1)
        # Nothing was written to the local storage folder.
        self.assertEqual(self.stored_files(), [])

    def test_run_is_read_back_from_supabase_after_a_restart(self):
        run = self.upload_article()
        review = self.client.post(f"/api/runs/{run['run_id']}/reviews",
                                  json={"decision": "approved", "reviewer": "Aminah"})
        self.assertEqual(review.status_code, 201, review.text)
        self.assertIn(review_key(run["run_id"], 1), self.fake.objects)
        self.assertEqual(len(self.fake.tables["reviews"]), 1)

        self.use_supabase()  # a new server process: nothing in memory
        again = self.client.get(f"/api/runs/{run['run_id']}").json()
        self.assertEqual(again["outputs"], run["outputs"])
        self.assertEqual(again["reviews"][0]["decision"], "approved")
        history = self.client.get("/api/runs").json()["runs"]
        self.assertEqual([item["run_id"] for item in history], [run["run_id"]])
        self.assertEqual((history[0]["file_name"], history[0]["page_count"]), ("article.pdf", 2))
        self.assertEqual(history[0]["review"]["decision"], "approved")
        events = self.client.get(f"/api/runs/{run['run_id']}/events/poll?after=0&wait=0").json()
        self.assertEqual(events["events"][-1]["type"], "pipeline_done")

    def test_page_scan_comes_from_the_bucket_and_full_size_is_rendered_again(self):
        run = self.upload_article()
        url = f"/api/runs/{run['run_id']}/pages/2"
        shown = self.client.get(url)
        self.assertEqual(shown.content, self.fake.objects[page_preview_key(run["document_id"], 2)])
        full = self.client.get(f"{url}?full=true")
        original = self.fake.objects[f"documents/{run['document_id']}/original.pdf"]
        self.assertEqual(full.content, render_page_png(original, "pdf", 2, run["stages"]["render"]["dpi"]))
        self.assertNotIn(page_image_key(run["document_id"], 2), self.fake.objects)

    def test_page_switching_is_served_from_memory_without_waiting_for_supabase(self):
        run = self.upload_article()
        before = len(self.fake.requests)
        self.fake.down = True  # even with Supabase away, recent pages still show
        for page in (1, 2, 1):
            response = self.client.get(f"/api/runs/{run['run_id']}/pages/{page}")
            self.assertEqual((response.status_code, response.headers["content-type"]), (200, "image/jpeg"))
            self.assertEqual(response.content, self.fake.objects[page_preview_key(run["document_id"], page)])
        self.assertEqual(len(self.fake.requests), before)

    def test_page_copy_is_read_from_supabase_once_after_a_restart(self):
        run = self.upload_article()
        self.use_supabase()
        url = f"/api/runs/{run['run_id']}/pages/2"
        self.assertEqual(self.client.get(url).status_code, 200)
        downloads = lambda: sum(1 for method, address in self.fake.requests
                                if method == "GET" and address.endswith("/preview/page_0002.jpg"))
        self.assertEqual(downloads(), 1)
        self.assertEqual(self.client.get(url).status_code, 200)
        self.assertEqual(downloads(), 1)

    def test_health_names_supabase_as_the_main_store_without_the_key(self):
        self.upload_article()
        health = self.client.get("/api/health").json()["database"]
        self.assertEqual((health["backend"], health["role"], health["bucket"]), ("supabase", "main store", BUCKET))
        self.assertIsNone(health["last_error"])
        self.assertNotIn(SECRET, json.dumps(health))

    def test_interrupted_run_is_marked_failed_in_supabase_on_restart(self):
        run = self.upload_article()
        row = self.fake.run_row(run["run_id"])
        row["status"], row["record"]["status"] = "running", "running"
        self.use_supabase()
        row = self.fake.run_row(run["run_id"])
        self.assertEqual((row["status"], row["record"]["status"]), ("failed", "failed"))
        self.assertIn("restarted", row["record"]["error"])


class SupabaseFailureTests(SupabaseUploadTestCase):
    def test_upload_while_supabase_is_down_gets_a_malay_503_and_nothing_runs(self):
        self.fake.down = True
        response = self.upload(make_pdf(pages=1))
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], STORAGE_UNAVAILABLE_MESSAGE)
        self.assertEqual(self.runner.unfinished_count(), 0)

    def test_history_and_old_runs_while_supabase_is_down_get_the_same_message(self):
        self.fake.down = True
        for url in ("/api/runs", f"/api/runs/{'a' * 32}"):
            with self.subTest(url=url):
                response = self.client.get(url)
                self.assertEqual((response.status_code, response.json()["detail"]), (503, STORAGE_UNAVAILABLE_MESSAGE))

    def test_supabase_dropping_out_during_a_run_does_not_stop_it_and_the_final_save_is_retried(self):
        timers = []
        self.patch("supabase_store.threading.Timer", lambda delay, function: timers.append(function) or FakeTimer())
        self.write_fixture("scan.txt", PAGE_1)
        original_render = self.runner._render

        def render_then_drop(run, workdir):
            paths = original_render(run, workdir)
            self.fake.down = True  # Supabase goes away after the pages are rendered
            return paths

        self.runner._render = render_then_drop
        run = self.finished_run(self.upload(make_image("png"), name="scan.png"))
        self.assertIn(run["status"], ("completed", "needs_review"))  # served from memory
        self.assertIn(self.fake.run_row(run["run_id"])["record"]["status"], ("pending", "running"))
        self.assertEqual(self.client.get("/api/health").json()["database"]["unsaved_runs"], 1)

        self.fake.down = False
        timers[0]()  # the background retry 30 s later
        self.assertEqual(self.fake.run_row(run["run_id"])["record"]["status"], run["status"])
        self.assertEqual(self.client.get("/api/health").json()["database"]["unsaved_runs"], 0)


class FakeTimer:
    daemon = False

    def start(self):
        pass

    def cancel(self):
        pass


class PreviewCacheTests(unittest.TestCase):
    def test_oldest_pages_are_dropped_past_the_size_limit(self):
        from job_runner import PreviewCache

        cache = PreviewCache(max_bytes=10)
        cache.put("a", b"1234")
        cache.put("b", b"1234")
        self.assertEqual(cache.get("a"), b"1234")  # "a" is now the most recently used
        cache.put("c", b"1234")  # 12 bytes: "b" goes
        self.assertIsNone(cache.get("b"))
        self.assertEqual((cache.get("a"), cache.get("c")), (b"1234", b"1234"))
        cache.put("huge", b"x" * 11)  # bigger than the whole cache: not kept
        self.assertIsNone(cache.get("huge"))


class BackendChoiceTests(EnvTestCase):
    def test_local_is_the_default(self):
        runner = build_job_runner()
        self.addCleanup(runner.shutdown)
        self.assertIsInstance(runner.storage, LocalStorage)
        self.assertEqual(runner.store.name, "local")

    def test_supabase_backend_uses_the_bucket_and_tables(self):
        os.environ.update(STORAGE_BACKEND="supabase", SUPABASE_URL=URL, SUPABASE_SECRET_KEY=SECRET,
                          SUPABASE_BUCKET="qalam-uat")
        self.patch("supabase_store.requests.Session", FakeSupabase)
        runner = build_job_runner()
        self.addCleanup(runner.shutdown)
        self.assertIsInstance(runner.storage, SupabaseStorage)
        self.assertEqual((runner.store.name, runner.storage.bucket), ("supabase", "qalam-uat"))

    def test_supabase_backend_without_keys_or_with_a_typo_refuses_to_start(self):
        os.environ["STORAGE_BACKEND"] = "supabase"
        with self.assertRaises(ValueError):
            build_job_runner()
        os.environ["STORAGE_BACKEND"] = "supabse"
        with self.assertRaises(ValueError):
            build_job_runner()

    def test_build_supabase_store_shares_one_client(self):
        os.environ.update(SUPABASE_URL=URL, SUPABASE_SECRET_KEY=SECRET)
        storage, store = build_supabase_store(session=FakeSupabase())
        self.assertIs(storage.client, store.client)
        self.assertEqual(store.check()["bucket"], {"bucket": BUCKET, "public": False})



class PreflightSupabaseTests(EnvTestCase):
    def setUp(self):
        super().setUp()
        from tests.test_preflight import preflight

        self.preflight = preflight
        self.fake = FakeSupabase()
        os.environ.update(STORAGE_BACKEND="supabase", SUPABASE_URL=URL, SUPABASE_SECRET_KEY=SECRET)
        self.patch("supabase_store.requests.Session", lambda: self.fake)

    def test_main_store_passes_with_tables_and_a_private_bucket(self):
        check = self.preflight.check_supabase()
        self.assertEqual((check.name, check.status), ("Supabase store", "PASS"))
        self.assertNotIn(SECRET, check.detail)

    def test_public_bucket_or_supabase_down_fails(self):
        original = FakeSupabase._storage
        self.patch("tests.test_supabase_store.FakeSupabase._storage",
                   lambda fake, *args: Answer(200, {"id": BUCKET, "public": True})
                   if args[1] == f"bucket/{BUCKET}" else original(fake, *args))
        self.assertEqual(self.preflight.check_supabase().status, "FAIL")
        self.fake.down = True
        check = self.preflight.check_supabase()
        self.assertEqual(check.status, "FAIL")
        self.assertIn("paused", check.detail)

    def test_local_backend_is_a_warning_for_the_uat(self):
        os.environ["STORAGE_BACKEND"] = "local"
        self.patch("supabase_sync.requests.Session", lambda: self.fake)
        check = self.preflight.check_supabase()
        self.assertEqual(check.status, "WARN")
        self.assertIn("STORAGE_BACKEND=supabase", check.detail)


if __name__ == "__main__":
    unittest.main()
