"""
Shared-password gate for sessions where the server can be reached from outside the laptop,
such as the hands-on UAT through a Cloudflare quick tunnel.

Off when ACCESS_PASSWORD is unset, so local use and the tests behave as before. When it is
set, every route except the login page and the login/logout calls needs the access cookie:
API routes answer 401 and pages redirect to /login. The cookie is HttpOnly and SameSite=Lax,
and Secure when the request came in over HTTPS (the tunnel). It is derived from the password,
so a server restart keeps people signed in and changing the password signs everyone out.
"""
from __future__ import annotations

import hashlib
import hmac
import threading
import time

from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse, RedirectResponse

from llm_text_runtime import env_value

COOKIE_NAME = "qalam_access"
COOKIE_MAX_AGE_SECONDS = 12 * 60 * 60  # one working day
LOGIN_PAGE = "/login"
LOGIN_ROUTE = "/api/login"
LOGOUT_ROUTE = "/api/logout"
OPEN_PATHS = frozenset({LOGIN_PAGE, LOGIN_ROUTE, LOGOUT_ROUTE})
# What the login page itself shows before anyone has logged in: the language switch script and
# the optional banner logo. Nothing else under /assets is open.
OPEN_ASSETS = frozenset({"/assets/i18n.js", "/assets/vendor/brand/logo.png"})
MIN_PASSWORD_LENGTH = 8
MAX_FAILED_LOGINS = 10
FAILED_LOGIN_WINDOW_SECONDS = 10 * 60
_TOKEN_MESSAGE = b"qalam-access-cookie-v1"


def access_password() -> str:
    return env_value("ACCESS_PASSWORD")


def gate_enabled() -> bool:
    return bool(access_password())


def access_token(password: str) -> str:
    return hmac.new(password.encode("utf-8"), _TOKEN_MESSAGE, hashlib.sha256).hexdigest()


def password_matches(candidate: str) -> bool:
    password = access_password()
    return bool(password) and hmac.compare_digest(candidate.encode("utf-8"), password.encode("utf-8"))


def has_access(connection: HTTPConnection) -> bool:
    password = access_password()
    if not password:
        return True
    cookie = connection.cookies.get(COOKIE_NAME, "")
    return hmac.compare_digest(cookie.encode("utf-8"), access_token(password).encode("utf-8"))


def is_https(connection: HTTPConnection) -> bool:
    """True for HTTPS, including a proxy on this machine (cloudflared) that says so."""
    forwarded = connection.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return connection.url.scheme == "https" or forwarded == "https"


def client_key(connection: HTTPConnection) -> str:
    """
    Who is trying to log in. Behind the tunnel every request comes from cloudflared on
    127.0.0.1, so the visitor's address is in CF-Connecting-IP.
    """
    forwarded = connection.headers.get("cf-connecting-ip", "").strip()
    if forwarded:
        return forwarded[:64]
    return connection.client.host if connection.client else "unknown"


class LoginThrottle:
    """At most MAX_FAILED_LOGINS wrong passwords per client in FAILED_LOGIN_WINDOW_SECONDS."""

    def __init__(self, limit: int = MAX_FAILED_LOGINS, window: float = FAILED_LOGIN_WINDOW_SECONDS):
        self.limit = limit
        self.window = window
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> list[float]:
        recent = [t for t in self._failures.get(key, []) if now - t < self.window]
        if recent:
            self._failures[key] = recent
        else:
            self._failures.pop(key, None)
        return recent

    def blocked(self, key: str) -> bool:
        with self._lock:
            return len(self._recent(key, time.monotonic())) >= self.limit

    def record_failure(self, key: str) -> None:
        with self._lock:
            now = time.monotonic()
            self._failures[key] = self._recent(key, now) + [now]

    def clear(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


class AccessGate:
    """ASGI middleware: refuse every request without the access cookie while the gate is on."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http" or path in OPEN_PATHS or path in OPEN_ASSETS or not gate_enabled():
            await self.app(scope, receive, send)
            return
        if has_access(HTTPConnection(scope)):
            await self.app(scope, receive, send)
            return
        if scope["path"].startswith("/api/"):
            response = JSONResponse(
                {"detail": "Sila log masuk dahulu. (Please log in first.)"},
                status_code=401,
            )
        else:
            response = RedirectResponse(LOGIN_PAGE, status_code=303)
        await response(scope, receive, send)
