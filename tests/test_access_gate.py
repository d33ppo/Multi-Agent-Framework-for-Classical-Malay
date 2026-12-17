"""
Tests for the hands-on UAT access: the shared-password gate (ACCESS_PASSWORD), the polling
route that replaces the event stream through a Cloudflare quick tunnel, and the run_server.py
switches. Uses the upload test setup, so nothing touches the network.
"""

import os
import unittest

from fastapi.testclient import TestClient

import run_server
from backend import main
from backend.access_gate import COOKIE_NAME, MAX_FAILED_LOGINS, LoginThrottle, access_token
from tests.support import make_image
from tests.test_upload_jobs import PAGE_1, UploadTestCase

PASSWORD = "qalam-uat-2026"


class GateOffTests(UploadTestCase):
    def test_everything_open_when_unset(self):
        self.assertEqual(self.client.get("/api/health").status_code, 200)
        self.assertEqual(self.client.get("/").status_code, 200)
        config = self.client.get("/api/config").json()
        self.assertEqual((config["access_gate"], config["live_events"]), (False, True))

    def test_login_route_is_off(self):
        self.assertEqual(self.client.post("/api/login", json={"password": "x"}).status_code, 404)

    def test_login_page_goes_to_the_app(self):
        response = self.client.get("/login", follow_redirects=False)
        self.assertEqual((response.status_code, response.headers["location"]), (303, "/"))


class GateOnTests(UploadTestCase):
    def setUp(self):
        super().setUp()
        os.environ["ACCESS_PASSWORD"] = PASSWORD
        self.patch("backend.main._login_throttle", LoginThrottle())

    def login(self, client=None, password=PASSWORD):
        return (client or self.client).post("/api/login", json={"password": password})

    def test_api_needs_the_password(self):
        for method, url in (("get", "/api/health"), ("get", "/api/config"), ("get", "/api/runs"),
                            ("get", "/api/runs/abc/events/poll"), ("get", "/docs"), ("get", "/openapi.json")):
            with self.subTest(url=url):
                response = getattr(self.client, method)(url, follow_redirects=False)
                if url.startswith("/api/"):
                    self.assertEqual(response.status_code, 401)
                    self.assertIn("log masuk", response.json()["detail"])
                else:
                    self.assertEqual((response.status_code, response.headers["location"]), (303, "/login"))

    def test_upload_refused_without_password_and_nothing_stored(self):
        response = self.upload(make_image("png"), name="scan.png")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(self.stored_files(), [])

    def test_pages_redirect_to_login_page(self):
        for url in ("/", "/assets/index.html", "/api/../"):
            with self.subTest(url=url):
                response = self.client.get(url, follow_redirects=False)
                self.assertEqual(response.status_code, 303)
                self.assertEqual(response.headers["location"], "/login")
        login_page = self.client.get("/login")
        self.assertEqual(login_page.status_code, 200)
        self.assertIn("Kata laluan", login_page.text)

    def test_only_the_login_page_assets_are_open_before_login(self):
        # The language switch must load on the login page; every other asset stays behind the gate.
        self.assertEqual(self.client.get("/assets/i18n.js").status_code, 200)
        for url in ("/assets/error_messages.js", "/assets/vendor/tailwind.css", "/assets/vendor/brand/../../index.html",
                    "/assets/vendor/brand/other.png"):
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url, follow_redirects=False).status_code, 303)

    def test_wrong_password(self):
        response = self.login(password="wrong-password")
        self.assertEqual(response.status_code, 401)
        self.assertIn("Kata laluan salah", response.json()["detail"])
        self.assertNotIn(COOKIE_NAME, response.cookies)
        self.assertEqual(self.client.get("/api/runs").status_code, 401)

    def test_right_password_sets_a_safe_cookie_and_opens_everything(self):
        response = self.login()
        self.assertEqual(response.status_code, 204)
        cookie = response.headers["set-cookie"]
        self.assertIn(f"{COOKIE_NAME}={access_token(PASSWORD)}", cookie)
        for flag in ("HttpOnly", "SameSite=lax", "Path=/", "Max-Age=43200"):
            self.assertIn(flag.lower(), cookie.lower())
        self.assertNotIn("secure", cookie.lower())  # plain http on localhost
        self.assertNotIn(PASSWORD, cookie)

        self.assertEqual(self.client.get("/api/runs").status_code, 200)
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/login", follow_redirects=False).headers["location"], "/")
        self.assertTrue(self.client.get("/api/config").json()["access_gate"])

        self.write_fixture("scan.txt", PAGE_1)
        run = self.finished_run(self.upload(make_image("png"), name="scan.png"))
        self.assertIn(run["status"], ("completed", "needs_review"))  # the run went through the gate

    def test_cookie_is_secure_behind_the_tunnel(self):
        response = self.client.post("/api/login", json={"password": PASSWORD},
                                    headers={"X-Forwarded-Proto": "https"})
        self.assertIn("secure", response.headers["set-cookie"].lower())

    def test_forged_or_old_cookie_is_refused(self):
        for value in ("", "x" * 64, access_token("an-older-password")):
            with self.subTest(value=value[:8]):
                client = TestClient(main.app, cookies={COOKIE_NAME: value})
                self.assertEqual(client.get("/api/runs").status_code, 401)

    def test_logout_clears_the_cookie(self):
        self.login()
        self.assertEqual(self.client.post("/api/logout").status_code, 204)
        self.assertEqual(self.client.get("/api/runs").status_code, 401)

    def test_too_many_wrong_passwords_are_throttled(self):
        for _ in range(MAX_FAILED_LOGINS):
            self.assertEqual(self.login(password="guess").status_code, 401)
        blocked = self.login()  # even the right password waits out the window
        self.assertEqual(blocked.status_code, 429)
        self.assertIn("10 minit", blocked.json()["detail"])

    def test_throttle_is_per_visitor_behind_the_tunnel(self):
        for _ in range(MAX_FAILED_LOGINS):
            self.client.post("/api/login", json={"password": "guess"}, headers={"CF-Connecting-IP": "203.0.113.5"})
        other = self.client.post("/api/login", json={"password": PASSWORD}, headers={"CF-Connecting-IP": "203.0.113.9"})
        self.assertEqual(other.status_code, 204)


class LoginThrottleTests(unittest.TestCase):
    def test_window_expires(self):
        throttle = LoginThrottle(limit=2, window=0)
        throttle.record_failure("a")
        throttle.record_failure("a")
        self.assertFalse(throttle.blocked("a"))  # a zero-second window has already passed

    def test_success_clears(self):
        throttle = LoginThrottle(limit=1, window=600)
        throttle.record_failure("a")
        self.assertTrue(throttle.blocked("a"))
        throttle.clear("a")
        self.assertFalse(throttle.blocked("a"))


class PollRouteTests(UploadTestCase):
    def test_poll_returns_the_same_events_as_the_stream(self):
        self.write_fixture("scan.txt", PAGE_1)
        run = self.finished_run(self.upload(make_image("png"), name="scan.png"))
        streamed = self.stream(f"/api/runs/{run['run_id']}/events")

        polled = self.client.get(f"/api/runs/{run['run_id']}/events/poll?after=0&wait=0").json()
        self.assertEqual(polled["events"], streamed)
        self.assertEqual((polled["next"], polled["finished"]), (len(streamed), True))
        self.assertEqual(polled["events"][-1]["type"], "pipeline_done")

        rest = self.client.get(f"/api/runs/{run['run_id']}/events/poll?after=3&wait=0").json()
        self.assertEqual(rest["events"], streamed[3:])
        end = self.client.get(f"/api/runs/{run['run_id']}/events/poll?after={len(streamed)}&wait=0").json()
        self.assertEqual((end["events"], end["finished"]), ([], True))

    def test_poll_errors(self):
        self.assertEqual(self.client.get("/api/runs/missing/events/poll").status_code, 404)
        self.write_fixture("scan.txt", PAGE_1)
        run = self.finished_run(self.upload(make_image("png"), name="scan.png"))
        self.assertEqual(self.client.get(f"/api/runs/{run['run_id']}/events/poll?after=-1").status_code, 400)

    def test_live_events_flag_in_config(self):
        os.environ["LIVE_EVENTS"] = "false"
        self.assertFalse(self.client.get("/api/config").json()["live_events"])


class RunServerTests(UploadTestCase):
    def test_default_is_development_reload(self):
        settings = run_server.server_settings(run_server.parse_args([]))
        self.assertEqual(settings, {"host": "0.0.0.0", "port": 8000, "reload": True})

    def test_no_reload(self):
        settings = run_server.server_settings(run_server.parse_args(["--no-reload", "--port", "8010"]))
        self.assertEqual(settings, {"host": "0.0.0.0", "port": 8010, "reload": False})

    def test_tunnel_needs_a_password(self):
        with self.assertRaises(SystemExit) as error:
            run_server.server_settings(run_server.parse_args(["--tunnel"]))
        self.assertIn("ACCESS_PASSWORD", str(error.exception))
        os.environ["ACCESS_PASSWORD"] = "short"
        with self.assertRaises(SystemExit):
            run_server.server_settings(run_server.parse_args(["--tunnel"]))

    def test_tunnel_settings(self):
        os.environ["ACCESS_PASSWORD"] = PASSWORD
        settings = run_server.server_settings(run_server.parse_args(["--tunnel"]))
        self.assertEqual(settings, {"host": "127.0.0.1", "port": 8000, "reload": False})
        self.assertEqual(os.environ["LIVE_EVENTS"], "false")
        client = TestClient(main.app, cookies={COOKIE_NAME: access_token(PASSWORD)})
        self.assertFalse(client.get("/api/config").json()["live_events"])
