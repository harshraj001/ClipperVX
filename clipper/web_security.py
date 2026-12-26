"""Keeps the web page private to the person who started it.

The page can read files, spend API credit and post to a YouTube channel, so by default only this
computer can open it. To open it from another device a password is required.
"""

import hmac
import ipaddress
import os
from urllib.parse import urlsplit

from flask import Flask, Response, jsonify, request

LOCAL_NAMES = {"localhost", "127.0.0.1", "::1"}
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def password() -> str:
    return os.getenv("CLIPPER_PASSWORD", "")


def is_local_address(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_can_listen(host: str, debug: bool = False):
    """Refuse to open the page to a network without a password, or with the debugger on."""
    if is_local_address(host):
        return
    if debug:
        raise RuntimeError("Debug mode lets visitors run code on this computer. Use it with 127.0.0.1 only.")
    if not password():
        raise RuntimeError(
            f"Listening on {host} lets other people on the network use ClipperVX and your accounts. "
            "Set CLIPPER_PASSWORD first, or leave the host at 127.0.0.1."
        )


def _host_name(host_header: str) -> str:
    return urlsplit(f"//{host_header}").hostname or ""


def _allowed_names() -> set:
    extra = os.getenv("CLIPPER_ALLOWED_HOSTS", "")
    return LOCAL_NAMES | {name.strip().lower() for name in extra.split(",") if name.strip()}


def protect(app: Flask):
    @app.before_request
    def guard():
        secret = password()
        if secret:
            given = request.authorization.password if request.authorization else None
            if not hmac.compare_digest((given or "").encode(), secret.encode()):
                return Response("A password is needed.", 401, {"WWW-Authenticate": 'Basic realm="ClipperVX"'})
        elif _host_name(request.host) not in _allowed_names():
            # Another website can point its own name at 127.0.0.1 to get past the browser's rules
            return jsonify({"error": "This address is not allowed. Open http://localhost instead."}), 403

        # A page on another site must not press buttons here
        origin = request.headers.get("Origin")
        if request.method not in SAFE_METHODS and origin and urlsplit(origin).netloc != request.host:
            return jsonify({"error": "Requests from other websites are not allowed"}), 403
        return None

    @app.after_request
    def headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response
