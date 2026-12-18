"""
scripts/preflight.py, the morning check before a UAT session. OpenRouter is faked, the server
checks talk to the FastAPI app in-process, and the model checks are replaced where they would
load torch. Nothing leaves the machine.
"""

import importlib.util
import os
import sys
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend.main import app
from document_storage import LocalStorage
from job_runner import JobRunner
from tests.support import LIVE, FakeResponse, TempDirTestCase

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "preflight.py"
spec = importlib.util.spec_from_file_location("preflight", SCRIPT)
preflight = importlib.util.module_from_spec(spec)
sys.modules["preflight"] = preflight  # dataclasses look the module up while the script loads
spec.loader.exec_module(preflight)


class KeyResponse:
    def __init__(self, status_code=200, data=None):
        self.status_code = status_code
        self._data = data or {}

    def json(self):
        return {"data": self._data}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise preflight.requests.HTTPError(str(self.status_code))


class PreflightTestCase(TempDirTestCase):
    def statuses(self, checks):
        return {check.name: check.status for check in checks}


class ConfigChecks(PreflightTestCase):
    def test_password_must_be_set_and_long_enough(self):
        self.assertEqual(preflight.check_password().status, "FAIL")
        os.environ["ACCESS_PASSWORD"] = "short"
        self.assertEqual(preflight.check_password().status, "FAIL")
        os.environ["ACCESS_PASSWORD"] = "tiga-perkataan-melayu-7"
        check = preflight.check_password()
        self.assertEqual(check.status, "PASS")
        self.assertNotIn("tiga", check.detail)  # never printed

    def test_storage_is_written_and_left_clean(self):
        os.environ["STORAGE_DIR"] = str(self.tmp / "store")
        checks = preflight.check_storage()
        self.assertEqual(self.statuses(checks)["Storage folder"], "PASS")
        self.assertEqual(list((self.tmp / "store").iterdir()), [])

    def test_a_long_page_limit_is_a_warning(self):
        self.assertEqual(self.statuses(preflight.check_limits())["Page limit"], "PASS")  # default 5 since 18 Dec
        os.environ["MAX_UPLOAD_PAGES"] = "30"
        self.assertEqual(self.statuses(preflight.check_limits())["Page limit"], "WARN")
        os.environ["MAX_UPLOAD_PAGES"] = "3"
        self.assertEqual(self.statuses(preflight.check_limits())["Page limit"], "PASS")


class OpenRouterChecks(PreflightTestCase):
    def setUp(self):
        super().setUp()
        os.environ.update(LIVE)

    def test_missing_key_fails_without_any_call(self):
        os.environ.pop("OPENROUTER_API_KEY")
        with mock.patch.object(preflight.requests, "get") as get:
            checks = preflight.check_openrouter(offline=False)
        self.assertEqual(self.statuses(checks), {"OpenRouter": "FAIL"})
        get.assert_not_called()

    def test_offline_makes_no_call(self):
        with mock.patch.object(preflight.requests, "get") as get:
            self.assertEqual(preflight.check_openrouter(offline=True)[0].status, "WARN")
        get.assert_not_called()

    def test_working_key_and_model_pass(self):
        self.answer_with(lambda url, **kwargs: FakeResponse("OK"))
        key = KeyResponse(data={"limit_remaining": 4.5, "usage_daily": 0.0123})
        with mock.patch.object(preflight.requests, "get", return_value=key) as get:
            checks = preflight.check_openrouter(offline=False)
        self.assertEqual(self.statuses(checks), {"OpenRouter key": "PASS", "OpenRouter call": "PASS"})
        self.assertIn("$4.50 left", checks[0].detail)
        self.assertEqual(get.call_args.args[0], "https://openrouter.ai/api/v1/key")
        sent = self.post.call_args.kwargs["json"]["messages"][0]["content"]
        self.assertEqual(sent, "Reply with the word OK.")  # no manuscript text is sent

    def test_no_credit_fails_with_a_hint(self):
        self.answer_with(lambda url, **kwargs: FakeResponse('{"error":"Insufficient credits"}', status_code=402))
        with mock.patch.object(preflight.requests, "get", return_value=KeyResponse(data={"limit_remaining": None})):
            checks = preflight.check_openrouter(offline=False)
        statuses = self.statuses(checks)
        self.assertEqual(statuses["OpenRouter call"], "FAIL")
        self.assertIn("Top up the credit", checks[-1].detail)

    def test_refused_key_fails(self):
        with mock.patch.object(preflight.requests, "get", return_value=KeyResponse(status_code=401)):
            checks = preflight.check_openrouter(offline=False)
        self.assertEqual(self.statuses(checks), {"OpenRouter key": "FAIL"})


class ServerChecks(PreflightTestCase):
    def setUp(self):
        super().setUp()
        runner = JobRunner(LocalStorage(self.tmp / "storage"), workers=1)
        self.addCleanup(runner.shutdown)
        self.patch("backend.main._job_runner", runner)
        self.patch("backend.main._login_throttle", mock.Mock(blocked=lambda key: False))
        self.client = TestClient(app)
        self.patch_session = mock.patch.object(preflight.requests, "Session", lambda: self.client)
        self.patch_session.start()
        self.addCleanup(self.patch_session.stop)

    def test_tunnel_setup_passes(self):
        os.environ.update(ACCESS_PASSWORD="tiga-perkataan-melayu-7", LIVE_EVENTS="false")
        checks = preflight.check_server("http://testserver")
        self.assertEqual(self.statuses(checks), {"Server": "PASS", "Polling mode": "PASS", "Queue now": "PASS"})

    def test_open_server_and_live_events_are_flagged(self):
        checks = preflight.check_server("http://testserver")
        self.assertEqual(self.statuses(checks), {"Server": "WARN", "Polling mode": "FAIL", "Queue now": "PASS"})

    def test_server_not_running_fails(self):
        def refuse(*args, **kwargs):
            raise preflight.requests.ConnectionError("refused")

        with mock.patch.object(preflight.requests, "Session", lambda: mock.Mock(get=refuse)):
            self.assertEqual(preflight.check_server("http://127.0.0.1:1")[0].status, "FAIL")


class PublicUrlChecks(PreflightTestCase):
    def test_answers(self):
        for status, expected in ((401, "PASS"), (200, "FAIL"), (530, "FAIL")):
            with self.subTest(status=status), mock.patch.object(
                preflight.requests, "get", return_value=mock.Mock(status_code=status)
            ):
                self.assertEqual(preflight.check_public_url("https://a-b.trycloudflare.com").status, expected)


class MainTests(PreflightTestCase):
    def test_exit_code_is_1_when_anything_fails(self):
        fail = [preflight.Check("x", "FAIL", "bad")]
        ok = [preflight.Check("x", "PASS", "fine"), preflight.Check("y", "WARN", "hm")]
        with mock.patch("builtins.print"):
            with mock.patch.object(preflight, "run_checks", return_value=fail):
                self.assertEqual(preflight.main(["--offline"]), 1)
            with mock.patch.object(preflight, "run_checks", return_value=ok):
                self.assertEqual(preflight.main(["--offline"]), 0)
