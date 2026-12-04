"""Logins and signed tokens for the dashboard, the mobile app and device uploads.

Two roles:
  supervisor  logs in with CHAP_SUPERVISOR_PASSWORD; sees the whole crew.
  worker      logs in with their anonymised participant ID and a personal code derived from
              CHAP_SECRET (`python run.py --worker-code W03`); sees and acknowledges only their own
              data, and may upload samples for their own ID (phone or sensor bridge).

Tokens are HMAC-SHA256 signed, expire after `ttl_hours`, and carry no personal data. With no secret
on a loopback-only server, auth is off (single-user development); run.py refuses to listen on a
network address without both settings.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class Auth:
    def __init__(self, secret: str | None = None, supervisor_password: str | None = None,
                 required: bool | None = None, ttl_hours: float = 12):
        secret = secret if secret is not None else os.environ.get("CHAP_SECRET", "")
        self.password = supervisor_password if supervisor_password is not None else \
            os.environ.get("CHAP_SUPERVISOR_PASSWORD", "")
        self.required = bool(secret and self.password) if required is None else required
        if self.required and (len(secret) < 16 or not self.password):
            raise RuntimeError("Set CHAP_SECRET (16+ characters) and CHAP_SUPERVISOR_PASSWORD to require logins.")
        self.secret = secret.encode() if secret else secrets.token_bytes(32)
        self.ttl = ttl_hours * 3600
        self.failures: dict[str, list[float]] = {}

    def _sign(self, payload: bytes) -> str:
        return _b64(hmac.new(self.secret, payload, hashlib.sha256).digest())

    def worker_code(self, participant_id: str) -> str:
        """The personal login code for one anonymised ID (8 characters, A-Z and 2-7)."""
        digest = hmac.new(self.secret, b"worker:" + participant_id.encode(), hashlib.sha256).digest()
        return base64.b32encode(digest).decode()[:8]

    def issue(self, role: str, participant_id: str | None = None) -> str:
        payload = json.dumps({"r": role, "p": participant_id, "e": int(time.time() + self.ttl)},
                             separators=(",", ":")).encode()
        return f"{_b64(payload)}.{self._sign(payload)}"

    def verify(self, token: str | None) -> dict | None:
        try:
            body, signature = (token or "").split(".")
            payload = _unb64(body)
            if not hmac.compare_digest(signature, self._sign(payload)):
                return None
            claims = json.loads(payload)
        except (ValueError, TypeError):
            return None
        if claims.get("e", 0) < time.time() or claims.get("r") not in ("supervisor", "worker"):
            return None
        return {"role": claims["r"], "participant_id": claims.get("p")}

    def login(self, role: str, client: str, password: str | None = None, participant_id: str | None = None,
              code: str | None = None) -> dict:
        now = time.time()
        recent = [t for t in self.failures.get(client, []) if now - t < 300]
        if len(recent) >= 10:
            raise PermissionError("Too many failed logins. Wait 5 minutes.")
        ok = False
        if role == "supervisor":
            ok = bool(self.password) and hmac.compare_digest((password or "").encode(), self.password.encode())
        elif role == "worker" and participant_id:
            ok = hmac.compare_digest((code or "").strip().upper().encode(), self.worker_code(participant_id).encode())
        if not ok:
            self.failures[client] = recent + [now]
            raise PermissionError("Wrong login details.")
        self.failures.pop(client, None)
        return {"token": self.issue(role, participant_id if role == "worker" else None), "role": role,
                "participant_id": participant_id if role == "worker" else None, "expires_in": int(self.ttl)}
