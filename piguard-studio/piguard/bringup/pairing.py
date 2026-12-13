"""Outbound pairing for an owned PiGuard Studio session."""

from __future__ import annotations

import getpass
import os
import re
import sys
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler


class NoPairingRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def session_endpoint(server: str, session_id: str) -> str:
    if not re.fullmatch(r"pg-[0-9a-f]{24}", session_id):
        raise ValueError("Use the session handle issued by Studio.")
    url = urlsplit(server)
    loopback_http = url.scheme == "http" and url.hostname in ("127.0.0.1", "::1", "localhost")
    if (
        not (url.scheme == "https" or loopback_http)
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
    ):
        raise ValueError("Use a Studio HTTPS base URL or a loopback HTTP address.")
    path = f"{url.path.rstrip('/')}/api/bringup/session/{session_id}"
    return urlunsplit((url.scheme, url.netloc, path, "", ""))


def pairing_headers(endpoint: str) -> dict[str, str]:
    secret = os.environ.get("PIGUARD_PAIRING_SECRET")
    if not secret and sys.stdin.isatty():
        secret = getpass.getpass("Studio pairing credential: ").strip()
    if not secret or not re.fullmatch(r"[A-Za-z0-9_-]{43}", secret):
        raise ValueError("Enter the Studio pairing credential or set PIGUARD_PAIRING_SECRET.")
    headers = {"X-PiGuard-Pairing-Secret": secret}
    target = urlsplit(endpoint)
    if target.scheme == "https" and target.hostname and target.hostname.endswith(".hf.space"):
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"
    return headers
