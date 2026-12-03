"""
Suite-wide guard: the tests never use the network.

OpenRouter is faked in tests/support.py. As a second line of defence, any socket
connection to a non-loopback address fails the test that made it, and the Hugging
Face libraries are put in offline mode so they never try to download a model.
"""

import ipaddress
import os
import socket

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex


class NetworkBlockedError(RuntimeError):
    """A test tried to open a connection outside this machine."""


def _is_local(address) -> bool:
    if not isinstance(address, tuple):  # Unix sockets and other local families
        return True
    host = address[0]
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check(address) -> None:
    if not _is_local(address):
        raise NetworkBlockedError(f"Network access is blocked in tests (tried {address!r}).")


def _guarded_connect(self, address):
    _check(address)
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    _check(address)
    return _real_connect_ex(self, address)


socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect_ex
