"""Pruebas offline de la auditoria 1.5.0, parte 1 (seguridad y sesion)."""

import importlib.util
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import colab_t3 as ct  # noqa: E402


def load_agent_module():
    spec = importlib.util.spec_from_file_location("audit150_agent", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _HttpServer:
    def __init__(self, handler_cls):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class _AuthHandler(BaseHTTPRequestHandler):
    api_key = "secret"
    mode = "enforced"

    def log_message(self, *args):
        pass

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok"})
            return
        if self.path == "/v1/models":
            header = self.headers.get("Authorization")
            if self.mode == "open":
                self._send(200, {"data": [{"id": "m"}]})
            elif self.mode == "no_key_open" and header is None:
                self._send(200, {"data": [{"id": "m"}]})
            elif header == "Bearer " + self.api_key:
                self._send(200, {"data": [{"id": "m"}]})
            else:
                self._send(401, {"error": "unauthorized"})
            return
        self._send(404, {"error": "not found"})


class EndpointAuthTests(unittest.TestCase):
    def start(self, mode):
        handler = type("Handler", (_AuthHandler,), {"mode": mode})
        srv = _HttpServer(handler)
        self.addCleanup(srv.close)
        return srv

    def test_check_endpoint_ok_when_engine_requires_key(self):
        srv = self.start("enforced")
        result = ct.check_endpoint(f"http://127.0.0.1:{srv.port}/v1", "secret", "m")
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["auth_required"])
        self.assertEqual(result["unauth_status"], 401)
        self.assertEqual(result["bad_key_status"], 401)

    def test_check_endpoint_rejects_open_or_fake_key_open_engine(self):
        for mode in ("open", "no_key_open"):
            with self.subTest(mode=mode):
                srv = self.start(mode)
                result = ct.check_endpoint(f"http://127.0.0.1:{srv.port}/v1", "secret", "m")
                self.assertFalse(result["ok"])
                self.assertFalse(result["auth_required"])
                self.assertIn("API key", result["detail"])

    def test_agent_url_works_requires_401_without_key_and_fake_key(self):
        agent = load_agent_module()
        enforced = self.start("enforced")
        root = f"http://127.0.0.1:{enforced.port}"
        self.assertTrue(agent._url_works(root, "secret"))
        self.assertFalse(agent._url_works(root, "wrong"))
        opened = self.start("open")
        self.assertFalse(agent._url_works(f"http://127.0.0.1:{opened.port}", "secret"))

    def test_cloudflared_aborts_before_exposing_engine_without_auth(self):
        agent = load_agent_module()
        srv = self.start("open")
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.STATE_PATH = tmp / "server.json"
        agent.CLOUDFLARED_BIN = tmp / "cloudflared"
        agent.TUNNEL_LOG = tmp / "cloudflared.log"
        cfg = {"port": srv.port, "api_key": "secret", "alias": "m"}
        state = {"pid": 1, "config": cfg, "instance_id": "inst",
                 "config_hash": agent.config_hash(cfg),
                 "cloudflared_pid": None, "tunnel_url": None}
        agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
        with mock.patch.object(agent, "ensure_cloudflared_bin") as ensure, \
                mock.patch.object(agent.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "API key|no valida"):
                agent.action_cloudflared({})
        ensure.assert_not_called()
        popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
