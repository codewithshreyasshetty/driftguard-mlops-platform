"""HTTP API on the standard library only.

Endpoints:
  GET  /health    liveness + serving version + latency/shadow stats
  GET  /model     champion version, fingerprint, coefficients, metrics
  POST /predict   {"features": {...}} -> churn probability + risk band
  POST /predict/batch {"rows": [{...}, ...]}
Optional auth: if DRIFTGUARD_API_KEY is set in the environment, every
request must carry a matching X-API-Key header (constant-time compare).
The key is read from the environment only, never from code or a file.
"""
from __future__ import annotations

import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY_BYTES = 256 * 1024


def build_service():
    from . import data as data_mod
    from .model import train_logistic
    from .registry import Registry
    from .service import PredictionService

    rows = data_mod.generate(4000, seed=42)
    train, _test = data_mod.split(rows)
    model = train_logistic(
        data_mod.feature_matrix(train), [r.label for r in train], data_mod.FEATURES)
    registry = Registry()
    registry.register(model, note="bootstrap champion (synthetic data)")
    return PredictionService(registry, train)


def make_handler(service):
    api_key = os.environ.get("DRIFTGUARD_API_KEY", "")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep stdout clean
            pass

        def _send(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _authorised(self):
            if not api_key:
                return True
            supplied = self.headers.get("X-API-Key", "")
            return hmac.compare_digest(supplied, api_key)

        def do_GET(self):
            if not self._authorised():
                return self._send(401, {"error": "invalid or missing API key"})
            if self.path == "/health":
                return self._send(200, service.health())
            if self.path == "/model":
                champ = service.registry.champion()
                return self._send(200, {
                    "version": champ["version"],
                    "fingerprint": champ["model"].fingerprint(),
                    "coefficients": champ["model"].coefficients(),
                    "metrics": champ["model"].metrics,
                })
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._authorised():
                return self._send(401, {"error": "invalid or missing API key"})
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY_BYTES:
                return self._send(413, {"error": "body missing or too large"})
            try:
                payload = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeDecodeError):
                return self._send(400, {"error": "body must be valid JSON"})
            try:
                if self.path == "/predict":
                    return self._send(200, service.predict(payload.get("features")))
                if self.path == "/predict/batch":
                    return self._send(200, {"results": service.predict_batch(payload.get("rows"))})
            except ValueError as exc:
                return self._send(422, {"error": str(exc)})
            return self._send(404, {"error": "not found"})

    return Handler


def main():
    port = int(os.environ.get("PORT", "8000"))
    service = build_service()
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(service))
    print(f"DriftGuard serving on http://127.0.0.1:{port} "
          f"(champion {service.health()['serving_version']})")
    server.serve_forever()


if __name__ == "__main__":
    main()
