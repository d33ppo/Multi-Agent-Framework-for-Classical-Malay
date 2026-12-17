"""
Start the Classical Malay Pipeline API server.

    python run_server.py                  # development: reloads when a file changes
    python run_server.py --no-reload      # a live session: editing a file cannot restart it
    python run_server.py --tunnel         # hands-on UAT through a Cloudflare quick tunnel

Then open http://localhost:8000 in your browser.

--tunnel means --no-reload, listen on 127.0.0.1 only (cloudflared on the same laptop is the only
way in), and LIVE_EVENTS=false, because Cloudflare quick tunnels do not carry Server-Sent Events
and the page then follows runs by polling. It refuses to start without ACCESS_PASSWORD, so the
public tunnel address never opens the system without the session password. On Windows it also
asks the system not to sleep while the server runs (--keep-awake is on by default with --tunnel);
closing the lid can still put the laptop to sleep unless Windows is told to do nothing on lid close.
Guide: docs/UAT_TUNNEL.md.
"""
from __future__ import annotations

import argparse
import os
import sys

from llm_text_runtime import env_value  # also loads .env, so ACCESS_PASSWORD can live there

MIN_PASSWORD_LENGTH = 8

# Windows SetThreadExecutionState flags: keep the system (not the display) awake until reset.
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start the Classical Malay Pipeline API server.")
    parser.add_argument("--no-reload", action="store_true",
                        help="Do not restart when a file changes (use this during a live session).")
    parser.add_argument("--tunnel", action="store_true",
                        help="Hands-on UAT through a Cloudflare quick tunnel: no reload, 127.0.0.1 only, "
                             "polling instead of live events; needs ACCESS_PASSWORD.")
    parser.add_argument("--keep-awake", action=argparse.BooleanOptionalAction, default=None,
                        help="Windows only: stop the laptop sleeping while the server runs "
                             "(default: on with --tunnel, off otherwise).")
    parser.add_argument("--host", default=None, help="Address to listen on (default 0.0.0.0, or 127.0.0.1 with --tunnel).")
    parser.add_argument("--port", type=int, default=8000, help="Port (default 8000).")
    return parser.parse_args(argv)


def server_settings(args: argparse.Namespace) -> dict:
    """uvicorn settings for the arguments. Raises SystemExit when --tunnel has no usable password."""
    password = env_value("ACCESS_PASSWORD")
    if args.tunnel:
        if not password:
            raise SystemExit("--tunnel needs ACCESS_PASSWORD (in .env or the terminal). "
                             "Without it anyone with the tunnel address could use the system.")
        if len(password) < MIN_PASSWORD_LENGTH:
            raise SystemExit(f"ACCESS_PASSWORD must have at least {MIN_PASSWORD_LENGTH} characters for --tunnel.")
        os.environ["LIVE_EVENTS"] = "false"
    return {
        "host": args.host or ("127.0.0.1" if args.tunnel else "0.0.0.0"),
        "port": args.port,
        "reload": not (args.no_reload or args.tunnel),
    }


def keep_awake(platform: str = sys.platform) -> bool:
    """
    Ask Windows not to sleep while this process runs (the setting ends with the process).
    Returns True when it was set. Does nothing on other systems.
    """
    if platform != "win32":
        return False
    try:
        import ctypes

        result = ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    except (AttributeError, OSError):
        return False
    return bool(result)


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    args = parse_args(argv)
    settings = server_settings(args)
    wants_awake = args.tunnel if args.keep_awake is None else args.keep_awake
    if wants_awake:
        awake = keep_awake()
        print("Keep awake: " + ("ON (the laptop will not sleep while this window runs; closing the lid still can)"
                                if awake else "not available on this system"))
    gate = "ON" if env_value("ACCESS_PASSWORD") else "OFF (set ACCESS_PASSWORD to turn it on)"
    live = env_value("LIVE_EVENTS", "true")
    print(f"Password gate: {gate}")
    print(f"Reload on file change: {'yes' if settings['reload'] else 'no'} | live events: {live} | "
          f"listening on {settings['host']}:{settings['port']}")
    sys.stdout.flush()
    uvicorn.run("backend.main:app", **settings)


if __name__ == "__main__":
    main()
