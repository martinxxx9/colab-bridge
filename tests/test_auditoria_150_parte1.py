"""Pruebas offline de la auditoria 1.5.0, parte 1 (seguridad y sesion)."""

import contextlib
import importlib.util
import itertools
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import colab_t3 as ct  # noqa: E402

if find_spec("PySide6"):
    import studio  # noqa: E402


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


class AdoptionSafetyTests(unittest.TestCase):
    def _gpu(self):
        return {"name": "NVIDIA A100", "vram_mib": 81920, "vram_free_mib": 80000,
                "driver": "580", "compute_capability": "8.0"}

    def _params(self, **extra):
        params = {"repo": "o/m", "alias": "alias", "model_file": "f.gguf", "mmproj_file": "",
                  "port": 8090, "api_key": "k", "llama_tag": "b13335", "context": 0,
                  "output": 16384, "format": "gguf", "backend": "llamacpp"}
        params.update(extra)
        return params

    def test_adoption_skipped_when_rotate_key_or_restart(self):
        for flag in ("rotate_key", "restart"):
            with self.subTest(flag=flag):
                agent = load_agent_module()
                tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
                agent.WORK = tmp
                agent.STATE_PATH = tmp / "server.json"
                agent.API_KEY_FILE = tmp / ".api-key"
                agent.API_KEY_FILE.write_text("old-key\n", encoding="utf-8")
                with mock.patch.object(agent, "detect_gpu", return_value=self._gpu()), \
                        mock.patch.object(agent, "resolve_context", return_value=16384), \
                        mock.patch.object(agent, "port_in_use", return_value=True), \
                        mock.patch.object(agent, "read_json", return_value=None), \
                        mock.patch.object(agent, "stop_orphan_cloudflared"), \
                        mock.patch.object(agent, "adopt_running_server") as adopt, \
                        mock.patch.object(agent, "find_listener_pid", return_value=None):
                    with self.assertRaisesRegex(RuntimeError, "puerto remoto"):
                        agent.action_bootstrap(self._params(**{flag: True}))
                adopt.assert_not_called()
                self.assertFalse(agent.STATE_PATH.exists())

    def test_adoption_requires_pid_identity_and_cmdline(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        cfg = agent.expected_config(self._params(), 16384)
        common = [
            mock.patch.object(agent, "server_health", return_value=(True, 200, {})),
            mock.patch.object(agent, "served_model_ids", return_value=["alias"]),
            mock.patch.object(agent, "_served_context_value", return_value=16384),
            mock.patch.object(agent, "stop_orphan_cloudflared"),
        ]
        for p in common:
            p.start(); self.addCleanup(p.stop)
        with mock.patch.object(agent, "find_listener_pid", return_value=None):
            self.assertIsNone(agent.adopt_running_server(cfg, 16384, 16384, self._gpu()))
        with mock.patch.object(agent, "find_listener_pid", return_value=4321), \
                mock.patch.object(agent, "process_identity", return_value=None):
            self.assertIsNone(agent.adopt_running_server(cfg, 16384, 16384, self._gpu()))
        identity = {"pid": 4321, "starttime": "1", "cmdline": "llama-server ..."}
        with mock.patch.object(agent, "find_listener_pid", return_value=4321), \
                mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "process_identity", return_value=identity), \
                mock.patch.object(agent, "_looks_like_expected_server", return_value=False):
            self.assertIsNone(agent.adopt_running_server(cfg, 16384, 16384, self._gpu()))
        self.assertFalse(agent.STATE_PATH.exists())

    def test_adoption_stops_cloudflared_and_records_verified_identity(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        cfg = agent.expected_config(self._params(), 16384)
        identity = {"pid": 4321, "starttime": "99", "cmdline": "llama-server --port 8090"}
        stopped = []

        def fake_identity(pid):
            if int(pid) == 777:
                return {"pid": 777, "starttime": "1", "cmdline": "cloudflared tunnel --url http://127.0.0.1:8090"}
            return identity

        def fake_terminate(pid, label, ident=None, markers=(), grace=15, **kwargs):
            stopped.append((pid, markers))
            return True

        with mock.patch.object(agent, "server_health", return_value=(True, 200, {})), \
                mock.patch.object(agent, "served_model_ids", return_value=["alias"]), \
                mock.patch.object(agent, "_served_context_value", return_value=16384), \
                mock.patch.object(agent, "find_listener_pid", return_value=4321), \
                mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "process_identity", side_effect=fake_identity), \
                mock.patch.object(agent, "_looks_like_expected_server", return_value=True), \
                mock.patch.object(agent, "find_cloudflared_pids_for_port", return_value=[777]), \
                mock.patch.object(agent, "terminate_pid", side_effect=fake_terminate):
            result = agent.adopt_running_server(cfg, 16384, 16384, self._gpu())
            first_id = result["instance_id"]
            again = agent.adopt_running_server(cfg, 16384, 16384, self._gpu())
        self.assertTrue(result["reused"])
        self.assertEqual(result["server_pid"], 4321)
        self.assertEqual(again["instance_id"], first_id)
        self.assertEqual([pid for pid, _ in stopped], [777, 777])
        self.assertEqual(agent.API_KEY_FILE.read_text(encoding="utf-8"), "k\n")
        disk = json.loads(agent.STATE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(disk["pid"], 4321)
        self.assertEqual(disk["pid_identity"], identity)
        self.assertIsNone(disk["cloudflared_pid"])

    def test_adoption_rejects_mismatched_model_with_same_alias(self):
        agent = load_agent_module()
        cfg = {"port": 8090, "alias": "alias", "model_file": "f.gguf", "repo": "o/m"}
        tokens = ["/opt/llama-server", "-m", "/models/other.gguf", "--port", "8090",
                  "--alias", "alias"]
        with mock.patch.object(agent, "_server_cmdline_tokens", return_value=tokens):
            self.assertFalse(agent._looks_like_expected_server(4321, cfg))

    def test_rotate_key_stops_verified_orphan_and_starts_new_server(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.SERVER_LOG = tmp / "server.log"
        agent.API_KEY_FILE = tmp / ".api-key"
        agent.MODELS = tmp / "models"
        model = tmp / "f.gguf"
        model.write_bytes(b"not a real gguf")
        identity = {"pid": 4321, "starttime": "7",
                    "cmdline": "llama-server -m f.gguf --port 8090 --alias alias"}
        proc = mock.Mock(pid=9999)
        params = self._params(rotate_key=True, tunnel_mode="ssh", api_key=None)
        params.pop("api_key", None)
        with contextlib.ExitStack() as stack:
            def patch(name, *args, **kwargs):
                return stack.enter_context(mock.patch.object(agent, name, *args, **kwargs))

            patch("detect_gpu", return_value=self._gpu())
            patch("resolve_context", return_value=16384)
            patch("read_json", return_value=None)
            patch("stop_orphan_cloudflared")
            patch("port_in_use", side_effect=[True, False])
            patch("find_listener_pid", return_value=4321)
            patch("_looks_like_expected_server", return_value=True)
            patch("process_identity", return_value=identity)
            terminate = patch("terminate_pid", return_value=agent.TERMINATE_STOPPED)
            patch("_wait_port_free", return_value=True)
            patch("find_other_bridge_server_pids", return_value=[])
            stack.enter_context(mock.patch.object(
                agent.shutil, "disk_usage", return_value=mock.Mock(free=200 * 1024**3)))
            patch("ensure_llama", return_value=(tmp / "llama-server", tmp, {}))
            ensure_model = patch("ensure_model", return_value=model)
            patch("gguf_command", return_value=["llama-server"])
            patch("prepare_log")
            popen = stack.enter_context(mock.patch.object(
                agent.subprocess, "Popen", return_value=proc))
            patch("start_log_pump")
            patch("reap_async")
            patch("wait_ready", return_value="alias")
            patch("served_context", return_value=16384)
            patch("pid_alive", return_value=True)
            result = agent.action_bootstrap(params)
        self.assertFalse(result["reused"])
        terminate.assert_called_once()
        self.assertEqual(terminate.call_args.args[:2], (4321, "servidor del modelo anterior"))
        ensure_model.assert_called_once()
        popen.assert_called_once()
        disk = json.loads(agent.STATE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(disk["pid"], 9999)
        self.assertNotEqual(disk["config"]["api_key"], "old-key")

    def test_rotate_key_rejects_unverified_listener_before_download(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        params = self._params(rotate_key=True, tunnel_mode="ssh")
        params.pop("api_key", None)
        for looks, identity in ((False, {"pid": 4321}), (True, None)):
            with self.subTest(looks=looks, identity=identity), \
                    mock.patch.object(agent, "detect_gpu", return_value=self._gpu()), \
                    mock.patch.object(agent, "resolve_context", return_value=16384), \
                    mock.patch.object(agent, "read_json", return_value=None), \
                    mock.patch.object(agent, "stop_orphan_cloudflared"), \
                    mock.patch.object(agent, "port_in_use", return_value=True), \
                    mock.patch.object(agent, "find_listener_pid", return_value=4321), \
                    mock.patch.object(agent, "_looks_like_expected_server", return_value=looks), \
                    mock.patch.object(agent, "process_identity", return_value=identity), \
                    mock.patch.object(agent, "terminate_pid") as terminate, \
                    mock.patch.object(agent.shutil, "disk_usage",
                                      side_effect=AssertionError("no debe llegar a descargar")), \
                    mock.patch.object(agent, "ensure_llama",
                                      side_effect=AssertionError("no descargar")), \
                    mock.patch.object(agent, "ensure_model",
                                      side_effect=AssertionError("no descargar")):
                with self.assertRaisesRegex(RuntimeError, "no se pudo verificar|no coincide"):
                    agent.action_bootstrap(params)
            terminate.assert_not_called()

    def test_vllm_bootstrap_writes_api_key_file(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.SERVER_LOG = tmp / "server.log"
        agent.API_KEY_FILE = tmp / ".api-key"
        model_dir = tmp / "model"
        model_dir.mkdir()
        (model_dir / "model.safetensors").write_bytes(b"x")
        params = self._params(format="safetensors", backend="vllm", repo="o/m",
                              model_file="model.safetensors", model_files=["model.safetensors"],
                              llama_tag="b13335")
        proc = mock.Mock(pid=4321)
        with mock.patch.object(agent, "detect_gpu", return_value=self._gpu()), \
                mock.patch.object(agent, "check_backend_env"), \
                mock.patch.object(agent, "resolve_context", return_value=16384), \
                mock.patch.object(agent, "port_in_use", return_value=False), \
                mock.patch.object(agent, "read_json", return_value=None), \
                mock.patch.object(agent, "stop_orphan_cloudflared"), \
                mock.patch.object(agent, "ensure_vllm"), \
                mock.patch.object(agent, "ensure_safetensors", return_value=model_dir), \
                mock.patch.object(agent, "serve_command", return_value=["vllm"]), \
                mock.patch.object(agent.shutil, "disk_usage",
                                  return_value=mock.Mock(free=200 * 1024**3)), \
                mock.patch.object(agent, "prepare_log"), \
                mock.patch.object(agent.subprocess, "Popen", return_value=proc), \
                mock.patch.object(agent, "start_log_pump"), \
                mock.patch.object(agent, "reap_async"), \
                mock.patch.object(agent, "process_identity", return_value={"pid": 4321}), \
                mock.patch.object(agent, "wait_ready", return_value="alias"), \
                mock.patch.object(agent, "served_context", return_value=16384), \
                mock.patch.object(agent, "pid_alive", return_value=True):
            result = agent.action_bootstrap(params)
        self.assertFalse(result["reused"])
        self.assertEqual(agent.API_KEY_FILE.read_text(encoding="utf-8"), "k\n")


class TerminationTests(unittest.TestCase):
    def setUp(self):
        self.agent = load_agent_module()
        self.agent.KNOWN_SECRETS.clear()
        self.addCleanup(self.agent.KNOWN_SECRETS.clear)

    def test_identity_mismatch_is_not_ours_and_does_not_signal(self):
        agent = self.agent
        with mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "pid_matches", return_value=False), \
                mock.patch.object(agent, "_signal_pid") as signal:
            result = agent.terminate_pid(123, "x", {"starttime": "1"}, ("llama-server",))
        self.assertEqual(result, agent.TERMINATE_NOT_OURS)
        signal.assert_not_called()

    def test_dead_pid_with_busy_port_is_failed_not_stopped(self):
        agent = self.agent
        with mock.patch.object(agent, "pid_alive", return_value=False), \
                mock.patch.object(agent, "port_in_use", return_value=True):
            self.assertEqual(agent.terminate_pid(123, "server", port=8090),
                             agent.TERMINATE_FAILED)
        with mock.patch.object(agent, "pid_alive", return_value=False), \
                mock.patch.object(agent, "port_in_use", return_value=False):
            self.assertEqual(agent.terminate_pid(123, "server", port=8090),
                             agent.TERMINATE_STOPPED)

    def test_busy_port_after_sigkill_is_failed(self):
        agent = self.agent
        ticks = iter(range(0, 100000, 1))
        with mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "pid_matches", return_value=True), \
                mock.patch.object(agent, "_leader_pgid", return_value=None), \
                mock.patch.object(agent, "_proc_group_alive", return_value=False), \
                mock.patch.object(agent, "port_in_use", return_value=True), \
                mock.patch.object(agent, "_signal_pid") as signal, \
                mock.patch.object(agent.time, "monotonic",
                                  side_effect=lambda: next(ticks, 100000.0)), \
                mock.patch.object(agent.time, "sleep"):
            result = agent.terminate_pid(123, "server", {"starttime": "1"},
                                         ("llama-server",), grace=1, port=8090)
        self.assertEqual(result, agent.TERMINATE_FAILED)
        signals = [call.args[1] for call in signal.call_args_list]
        self.assertEqual(signals[0], agent.signal.SIGTERM)
        self.assertEqual(signals[-1], agent.SIGKILL)

    def test_group_child_alive_after_leader_exit_is_not_stopped(self):
        agent = self.agent
        ticks = itertools.count(0.0, 0.1)
        # 1a llamada: pid vivo al entrar; luego el lider muere y quedan hijos en el grupo.
        alive = iter([True])
        group = iter([True, True, True, True, True, False])
        with mock.patch.object(agent, "pid_alive", side_effect=lambda *_: next(alive, False)), \
                mock.patch.object(agent, "pid_matches", return_value=True), \
                mock.patch.object(agent, "_leader_pgid", return_value=123), \
                mock.patch.object(agent, "_proc_group_alive",
                                  side_effect=lambda *_: next(group, False)), \
                mock.patch.object(agent, "_signal_pid") as signal, \
                mock.patch.object(agent.time, "monotonic",
                                  side_effect=lambda: next(ticks)), \
                mock.patch.object(agent.time, "sleep"):
            result = agent.terminate_pid(123, "server", {"starttime": "1"},
                                         ("llama-server",), grace=1)
        self.assertEqual(result, agent.TERMINATE_STOPPED)
        signals = [call.args[1] for call in signal.call_args_list]
        self.assertEqual(signals, [agent.signal.SIGTERM])

    def test_stop_server_passes_port_to_server_termination(self):
        agent = self.agent
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.STATE_PATH = tmp / "server.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        calls = []

        def fake_terminate(pid, label, identity=None, markers=(), grace=15, port=None):
            calls.append((pid, label, port))
            return agent.TERMINATE_STOPPED

        state = {"pid": 123, "config": {"port": 8090, "backend": "llamacpp"}}
        with mock.patch.object(agent, "terminate_pid", side_effect=fake_terminate):
            agent.stop_server(state)
        self.assertIn((123, "servidor del modelo", 8090), calls)

    def test_stop_server_keeps_state_when_pid_missing_and_port_busy(self):
        agent = self.agent
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.STATE_PATH = tmp / "server.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        agent.STATE_PATH.write_text("{}", encoding="utf-8")
        agent.API_KEY_FILE.write_text("k\n", encoding="utf-8")
        state = {"pid": None, "cloudflared_pid": None,
                 "config": {"port": 8090, "backend": "llamacpp"}}
        with mock.patch.object(agent, "port_in_use", return_value=True):
            with self.assertRaises(RuntimeError):
                agent.stop_server(state)
        self.assertTrue(agent.STATE_PATH.exists())
        self.assertTrue(agent.API_KEY_FILE.exists())

    def test_stop_server_keeps_state_when_cloudflared_not_ours(self):
        agent = self.agent
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.STATE_PATH = tmp / "server.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        agent.STATE_PATH.write_text("{}", encoding="utf-8")
        agent.API_KEY_FILE.write_text("k\n", encoding="utf-8")
        state = {"pid": 123, "pid_identity": {"starttime": "1"},
                 "cloudflared_pid": 456, "cloudflared_identity": {"starttime": "2"},
                 "config": {"port": 8090, "backend": "llamacpp"}}

        def fake_terminate(pid, label, identity=None, markers=(), grace=15, port=None):
            if label == "cloudflared":
                return agent.TERMINATE_NOT_OURS
            return agent.TERMINATE_STOPPED

        with mock.patch.object(agent, "terminate_pid", side_effect=fake_terminate):
            with self.assertRaisesRegex(RuntimeError, "identidad guardada|cloudflared"):
                agent.stop_server(state)
        self.assertTrue(agent.STATE_PATH.exists())
        self.assertTrue(agent.API_KEY_FILE.exists())


class DownRecoveryTests(unittest.TestCase):
    def _env(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(home)}))
        return home

    def _sessions_output(self, session):
        return f"[{session}] https://example.test | Hardware: A100 | Shape: Standard | Variant: GPU\n"

    def test_unconfirmed_stop_preserves_credential_provider_and_state(self):
        home = self._env()
        cfg = home / "opencode.jsonc"
        cfg.write_text(json.dumps({
            "providers": {"colab": {"settings": {"apiKey": "secret"}}}
        }), encoding="utf-8")
        backup = cfg.with_name(cfg.name + ".colab-t3.bak")
        backup.write_text("old backup", encoding="utf-8")
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        state_doc = {
            "session": "s", "secure": True, "credential": "s", "configured": True,
            "provider": "colab", "opencode_config": str(cfg), "active": True,
            "tunnel_url": "https://old.trycloudflare.com/v1", "tunnel_mode": "cloudflared",
            "alias": "m", "resolved_model_id": "m", "display_name": "M", "context": 4096,
            "output": 2048,
        }
        ct.state_path().write_text(json.dumps(state_doc), encoding="utf-8")
        vault = mock.Mock()
        vault.get_password.return_value = "secret"
        args = ct.build_parser().parse_args(["down", "--session", "s", "--remove-config"])
        with mock.patch.dict(sys.modules, keyring=vault), \
                mock.patch.object(ct, "colab_exe", return_value=Path(__file__)), \
                mock.patch.object(ct, "run_stream", side_effect=[
                    (124, "Tiempo de espera agotado; comando terminado."),
                    (0, self._sessions_output("s")),
                ]), \
                mock.patch.object(ct, "stop_local_tunnel") as stop, \
                mock.patch.object(ct, "reload_opencode_service"):
            with self.assertRaises(ct.ToolError) as error:
                ct.cmd_down(args)
        text = str(error.exception)
        self.assertIn("down", text)
        self.assertIn("reconnect", text)
        stop.assert_not_called()
        vault.delete_password.assert_not_called()
        vault.set_password.assert_not_called()
        self.assertIn("colab", json.loads(cfg.read_text(encoding="utf-8"))["providers"])
        self.assertTrue(backup.exists())
        disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
        self.assertTrue(disk["active"])
        self.assertEqual(disk["credential"], "s")
        self.assertEqual(disk["tunnel_url"], state_doc["tunnel_url"])
        self.assertNotIn("api_key", disk)

    def test_unknown_session_state_after_failed_stop_is_unconfirmed(self):
        self._env()
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "s", "active": True, "api_key": "secret",
            "tunnel_mode": "ssh", "tunnel_url": "http://127.0.0.1:18080/v1",
        }), encoding="utf-8")
        args = ct.build_parser().parse_args(["down", "--session", "s"])
        with mock.patch.object(ct, "colab_exe", return_value=Path(__file__)), \
                mock.patch.object(ct, "run_stream", side_effect=[
                    (1, "network error"),
                    (1, "sessions unavailable"),
                ]), \
                mock.patch.object(ct, "stop_local_tunnel") as stop:
            with self.assertRaises(ct.ToolError):
                ct.cmd_down(args)
        stop.assert_not_called()
        disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
        self.assertTrue(disk["active"])
        self.assertEqual(disk["api_key"], "secret")

    def test_already_gone_session_cleans_local_state(self):
        self._env()
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "s", "active": True, "api_key": "secret",
            "secure": False, "tunnel_mode": "ssh", "tunnel_url": "http://127.0.0.1:18080/v1",
        }), encoding="utf-8")
        vault = mock.Mock()
        args = ct.build_parser().parse_args(["down", "--session", "s"])
        with mock.patch.dict(sys.modules, keyring=vault), \
                mock.patch.object(ct, "colab_exe", return_value=Path(__file__)), \
                mock.patch.object(ct, "run_stream", side_effect=[
                    (1, "session not found"),
                    (0, "[colab] No active sessions found on server.\n"),
                ]), \
                mock.patch.object(ct, "stop_local_tunnel", return_value=True) as stop:
            rc = ct.cmd_down(args)
        self.assertEqual(rc, 0)
        stop.assert_called_once()
        disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
        self.assertFalse(disk["active"])
        self.assertIsNone(disk.get("tunnel_url"))
        self.assertIsNone(disk.get("tunnel_pid"))

    def test_missing_colab_client_preserves_recoverable_state(self):
        self._env()
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "s", "active": True, "api_key": "secret",
            "tunnel_mode": "cloudflared", "tunnel_url": "https://x.trycloudflare.com/v1",
        }), encoding="utf-8")
        args = ct.build_parser().parse_args(["down", "--session", "s"])
        missing = Path(tempfile.gettempdir()) / "no-existe-colab.exe"
        with mock.patch.object(ct, "colab_exe", return_value=missing), \
                mock.patch.object(ct, "stop_local_tunnel") as stop:
            with self.assertRaises(ct.ToolError):
                ct.cmd_down(args)
        stop.assert_not_called()
        disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
        self.assertTrue(disk["active"])
        self.assertEqual(disk["api_key"], "secret")


@unittest.skipUnless(find_spec("PySide6"), "PySide6 no instalado")
class StudioServerDownTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.dict(os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1"))
        self.state_return = {
            "active": True, "tunnel_mode": "ssh", "session": "test",
            "api_key": "fixture", "display_name": "Test model",
            "repo": "a/b", "model_file": "b.gguf", "context": 8192,
            "alias": "m", "resolved_model_id": "m",
            "tunnel_url": "http://127.0.0.1:18080/v1",
        }
        self.state = self.enterContext(mock.patch.object(
            studio.cli, "load_state", side_effect=lambda *a, **k: self.state_return))
        self.save_state = self.enterContext(mock.patch.object(studio.cli, "save_state"))
        self.stop_tunnel = self.enterContext(mock.patch.object(studio.cli, "stop_local_tunnel"))
        self.enterContext(mock.patch.object(studio.Studio, "poll"))
        self.enterContext(mock.patch.object(studio.Studio, "background"))
        self.enterContext(mock.patch.object(studio, "notification_sound"))

    def window(self):
        w = studio.Studio()
        w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        w.show()
        self.addCleanup(w.hide)
        self.addCleanup(w.timer.stop)
        return w

    def recovered(self):
        w = self.window()
        info = {"ok": True, "server_running": True, "gpu_name": "T4",
                "vram_gib": 15, "free_gib": 14, "temperature": 40,
                "utilization": 0, "model_ids": ["m"]}
        w.result("recover", (self.state_return, info, True))
        self.assertEqual(w.page, 2)
        return w

    def poll_data(self, w, **extra):
        data = {"generation": w.poll_generation, "page": 2, "status_ok": True,
                "online": False, "usage_raw": ""}
        data.update(extra)
        return data

    RETRY = ["up", "--existing", "--test-tools", "--secure", "--client", "T3 Code"]

    def test_persistent_server_down_offers_retry_up_and_keeps_vm_reserved(self):
        w = self.recovered()
        down = {"ok": True, "server_running": False, "gpu_name": "T4",
                "vram_gib": 15, "free_gib": 14, "temperature": 45,
                "utilization": 0, "model_ids": []}
        with mock.patch.object(w, "run") as run:
            for _ in range(2):
                w.metrics(self.poll_data(w, info=down))
            self.assertTrue(w.alert.isHidden())
            self.assertEqual(w.page, 2)
            w.metrics(self.poll_data(w, info=down))
            run.assert_not_called()
        self.assertEqual(w.page, 2)
        self.assertFalse(w.alert.isHidden())
        self.assertEqual(w._retry_args, self.RETRY)
        self.assertTrue(w.pending)
        self.assertTrue(w.has_gpu())
        self.assertEqual(w.info.get("gpu_name"), "T4")
        self.assertIn("stopped", w.server_label.text().lower())
        with mock.patch.object(w, "run") as run:
            w.retry_error()
        run.assert_called_once_with(self.RETRY)
        # Volver a modelos conserva la VM reservada.
        w.show_page(1)
        self.assertEqual(w.page, 1)
        self.assertTrue(w.pending)
        self.assertTrue(w.has_gpu())

    def test_server_down_clears_when_server_returns(self):
        w = self.recovered()
        down = {"ok": True, "server_running": False, "gpu_name": "T4",
                "vram_gib": 15, "free_gib": 14, "temperature": 45,
                "utilization": 0}
        for _ in range(3):
            w.metrics(self.poll_data(w, info=down))
        self.assertFalse(w.alert.isHidden())
        self.assertEqual(w._retry_args, self.RETRY)
        up = dict(down, server_running=True)
        w.metrics(self.poll_data(w, info=up, online=True))
        self.assertTrue(w.alert.isHidden())
        self.assertEqual(w.server_down_streak, 0)
        self.assertFalse(w._server_down_notified)
        self.assertIn("connected", w.server_label.text().lower())
        self.assertEqual(w.page, 2)

    def test_recover_with_dead_server_shows_recoverable_state(self):
        w = self.window()
        info = {"ok": True, "server_running": False, "gpu_name": "T4",
                "vram_gib": 15, "free_gib": 14, "temperature": 40,
                "utilization": 0, "model_ids": []}
        with mock.patch.object(w, "run") as run:
            w.result("recover", (self.state_return, info, False))
            run.assert_not_called()
        self.assertEqual(w.page, 2)
        self.assertFalse(w.alert.isHidden())
        self.assertEqual(w._retry_args, self.RETRY)
        self.assertTrue(w.pending)
        self.assertEqual(w.info.get("gpu_name"), "T4")

    def test_transient_status_failure_does_not_mark_vm_lost(self):
        w = self.recovered()
        for i in range(4):
            data = self.poll_data(w, status_ok=False, online=True, info={})
            if i >= 1:
                data["session_exists"] = True
            w.metrics(data)
        self.assertEqual(w.page, 2)
        self.assertEqual(w.info.get("gpu_name"), "T4")
        self.stop_tunnel.assert_not_called()
        self.save_state.assert_not_called()
        # Ausencia confirmada: solo entonces se limpia la VM.
        w.metrics(self.poll_data(w, status_ok=False, online=False, info={},
                                 session_exists=False))
        self.assertEqual(w.page, 0)
        self.assertIsNone(w.info)
        self.assertFalse(w.has_gpu())


class ReconnectAndCloudflaredTests(unittest.TestCase):
    def test_reconnect_new_cloudflared_url_rewrites_opencode(self):
        state = {
            "active": True, "api_key": "k", "session": "s", "alias": "m",
            "resolved_model_id": "m", "provider": "colab", "display_name": "M",
            "context": 4096, "output": 2048, "configured": True,
            "opencode_config": "C:/tmp/opencode.jsonc",
            "tunnel_mode": "cloudflared", "tunnel_url": "https://old.trycloudflare.com/v1",
        }
        args = type("Args", (), {})()
        with mock.patch.object(ct, "load_state", return_value=state), \
                mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab")), \
                mock.patch.object(ct, "get_sessions", return_value={"s": {"hardware": "A100"}}), \
                mock.patch.object(ct, "run_remote", return_value=(
                    0, "", {"ok": True, "tunnel_url": "https://new.trycloudflare.com"})), \
                mock.patch.object(ct, "wait_endpoint", return_value={"ok": True}), \
                mock.patch.object(ct, "save_state") as save, \
                mock.patch.object(ct, "_save_opencode") as save_opencode, \
                mock.patch.object(ct, "reload_opencode_service"):
            rc = ct.cmd_reconnect(args)
        self.assertEqual(rc, 0)
        self.assertEqual(state["tunnel_url"], "https://new.trycloudflare.com/v1")
        save.assert_called_once_with(state)
        save_opencode.assert_called_once_with(
            state, base_url="https://new.trycloudflare.com/v1",
            context=4096, output=2048, served_model_id="m")

    def test_reconnect_retry_after_opencode_failure_updates_same_new_url(self):
        old_url = "https://old.trycloudflare.com/v1"
        new_url = "https://new.trycloudflare.com"
        state = {
            "active": True, "api_key": "k", "session": "s", "alias": "m",
            "resolved_model_id": "m", "provider": "colab", "display_name": "M",
            "context": 4096, "output": 2048, "configured": True,
            "opencode_config": "C:/tmp/opencode.jsonc",
            "tunnel_mode": "cloudflared", "tunnel_url": old_url,
        }
        with mock.patch.object(ct, "load_state", return_value=state), \
                mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab")), \
                mock.patch.object(ct, "get_sessions", return_value={"s": {"hardware": "A100"}}), \
                mock.patch.object(ct, "run_remote", return_value=(
                    0, "", {"ok": True, "tunnel_url": new_url})), \
                mock.patch.object(ct, "wait_endpoint", return_value={"ok": True}), \
                mock.patch.object(ct, "save_state") as save, \
                mock.patch.object(ct, "_save_opencode",
                                  side_effect=[ct.ToolError("llavero bloqueado"), None]) as save_oc:
            with self.assertRaises(ct.ToolError) as error:
                ct.cmd_reconnect(type("Args", (), {})())
            self.assertIn("reconnect", str(error.exception))
            self.assertEqual(state["tunnel_url"], old_url)
            save.assert_not_called()
            rc = ct.cmd_reconnect(type("Args", (), {})())
        self.assertEqual(rc, 0)
        self.assertEqual(state["tunnel_url"], new_url + "/v1")
        self.assertEqual(save_oc.call_count, 2)
        self.assertEqual(save_oc.call_args.kwargs["base_url"], new_url + "/v1")
        save.assert_called_once_with(state)

    def test_reconnect_legacy_state_without_configured_flag_rewrites_opencode(self):
        state = {
            "active": True, "api_key": "k", "session": "s", "alias": "m",
            "resolved_model_id": "m", "provider": "colab", "display_name": "M",
            "context": 4096, "output": 2048,
            "opencode_config": "C:/tmp/opencode.jsonc",
            "tunnel_mode": "cloudflared", "tunnel_url": "https://old.trycloudflare.com/v1",
        }
        with mock.patch.object(ct, "load_state", return_value=state), \
                mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab")), \
                mock.patch.object(ct, "get_sessions", return_value={"s": {"hardware": "A100"}}), \
                mock.patch.object(ct, "run_remote", return_value=(
                    0, "", {"ok": True, "tunnel_url": "https://legacy.trycloudflare.com"})), \
                mock.patch.object(ct, "wait_endpoint", return_value={"ok": True}), \
                mock.patch.object(ct, "save_state"), \
                mock.patch.object(ct, "_save_opencode") as save_opencode:
            rc = ct.cmd_reconnect(type("Args", (), {})())
        self.assertEqual(rc, 0)
        save_opencode.assert_called_once()

    def test_reconnect_same_cloudflared_url_rewrites_opencode_again(self):
        state = {
            "active": True, "api_key": "k", "session": "s", "alias": "m",
            "resolved_model_id": "m", "provider": "colab", "display_name": "M",
            "context": 4096, "output": 2048, "configured": True,
            "opencode_config": "C:/tmp/opencode.jsonc",
            "tunnel_mode": "cloudflared", "tunnel_url": "https://same.trycloudflare.com/v1",
        }
        with mock.patch.object(ct, "load_state", return_value=state), \
                mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab")), \
                mock.patch.object(ct, "get_sessions", return_value={"s": {"hardware": "A100"}}), \
                mock.patch.object(ct, "run_remote", return_value=(
                    0, "", {"ok": True, "tunnel_url": "https://same.trycloudflare.com"})), \
                mock.patch.object(ct, "wait_endpoint", return_value={"ok": True}), \
                mock.patch.object(ct, "save_state"), \
                mock.patch.object(ct, "_save_opencode") as save_opencode:
            ct.cmd_reconnect(type("Args", (), {})())
        save_opencode.assert_called_once_with(
            state, base_url="https://same.trycloudflare.com/v1",
            context=4096, output=2048, served_model_id="m")

    def test_wait_url_works_bounds_total_time_to_deadline(self):
        agent = load_agent_module()
        clock = [0.0]
        seen = []

        def fake_url_works(url, key, timeout=12):
            seen.append(timeout)
            clock[0] += timeout
            return False

        with mock.patch.object(agent, "_url_works", side_effect=fake_url_works), \
                mock.patch.object(agent.time, "monotonic", side_effect=lambda: clock[0]), \
                mock.patch.object(agent.time, "sleep",
                                  side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds)):
            self.assertFalse(agent._wait_url_works(
                "https://x.trycloudflare.com", "k", timeout=5, interval=1.5))
        self.assertLessEqual(clock[0], 5.0001)
        self.assertTrue(seen)
        self.assertTrue(all(value <= 5 for value in seen))

    def test_cloudflared_rejects_dead_server_before_spawning(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.STATE_PATH = tmp / "server.json"
        agent.CLOUDFLARED_BIN = tmp / "cloudflared"
        agent.TUNNEL_LOG = tmp / "cloudflared.log"
        cfg = {"port": 8090, "api_key": "k", "alias": "m"}
        state = {"pid": 1, "config": cfg, "instance_id": "inst",
                 "config_hash": agent.config_hash(cfg)}
        agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
        with mock.patch.object(agent, "_local_server_ready", return_value=(False, "health=None")), \
                mock.patch.object(agent, "ensure_cloudflared_bin") as ensure, \
                mock.patch.object(agent.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "no esta sano|API key"):
                agent.action_cloudflared({})
        ensure.assert_not_called()
        popen.assert_not_called()

    def test_cloudflared_stops_new_tunnel_when_public_endpoint_invalid(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.TUNNEL_LOG = tmp / "cloudflared.log"
        agent.CLOUDFLARED_BIN = tmp / "cloudflared"
        agent.CLOUDFLARED_BIN.write_bytes(b"x")
        cfg = {"port": 8090, "api_key": "k", "alias": "m"}
        state = {"pid": 1, "config": cfg, "instance_id": "inst",
                 "config_hash": agent.config_hash(cfg),
                 "cloudflared_pid": None, "tunnel_url": None}
        agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
        proc = mock.Mock(pid=222)

        def fake_popen(*args, **kwargs):
            agent.TUNNEL_LOG.write_text(
                "INF |  https://bad.trycloudflare.com  |\n", encoding="utf-8")
            return proc

        with mock.patch.object(agent, "_local_server_ready", return_value=(True, "")), \
                mock.patch.object(agent, "ensure_cloudflared_bin",
                                  return_value=agent.CLOUDFLARED_BIN), \
                mock.patch.object(agent.subprocess, "Popen", side_effect=fake_popen), \
                mock.patch.object(agent, "start_log_pump"), \
                mock.patch.object(agent, "reap_async"), \
                mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "process_identity",
                                  return_value={"starttime": "1", "cmdline": "cloudflared"}), \
                mock.patch.object(agent, "_wait_url_works", return_value=False), \
                mock.patch.object(agent, "terminate_pid",
                                  return_value=agent.TERMINATE_STOPPED) as terminate:
            with self.assertRaisesRegex(RuntimeError, "no valido|detiene"):
                agent.action_cloudflared({})
        terminate.assert_called_once()
        self.assertEqual(terminate.call_args.args[:2], (222, "cloudflared"))
        disk = json.loads(agent.STATE_PATH.read_text(encoding="utf-8"))
        self.assertIsNone(disk["cloudflared_pid"])
        self.assertIsNone(disk["tunnel_url"])


class AgentValidationTests(unittest.TestCase):
    def _valid(self, **extra):
        params = {
            "format": "gguf", "backend": "llamacpp", "repo": "org/model",
            "model_file": "model.gguf", "mmproj_file": "", "alias": "model",
            "context": 4096, "output": 1024, "port": 8090, "llama_tag": "b13335",
        }
        params.update(extra)
        return params

    def test_parser_sampling_context_and_matrix_validation(self):
        agent = load_agent_module()
        agent.validate_bootstrap_params(self._valid(reasoning=True, reasoning_parser="qwen3"))
        agent.validate_bootstrap_params(self._valid(
            temperature=0, top_p=0, top_k=0, min_p=0))
        agent.validate_bootstrap_params(self._valid(context=agent.MAX_CONTEXT_TOKENS))
        bad = [
            self._valid(reasoning=True, reasoning_parser="inventado"),
            self._valid(reasoning=True, reasoning_parser="--trust-remote-code"),
            self._valid(temperature=1e308),
            self._valid(temperature=-0.1),
            self._valid(temperature=5.1),
            self._valid(temperature=float("nan")),
            self._valid(temperature=float("inf")),
            self._valid(top_p=1.5),
            self._valid(top_p=-0.1),
            self._valid(min_p=2.0),
            self._valid(top_k=-1),
            self._valid(top_k=1_000_001),
            self._valid(top_k=1.5),
            self._valid(temperature=True),
            self._valid(context=10**12),
            self._valid(context=agent.MAX_CONTEXT_TOKENS + 1),
            self._valid(context_limit=10**12),
            self._valid(output=agent.MAX_OUTPUT_TOKENS + 1),
            self._valid(backend="vllm"),
            self._valid(backend="vllm-mistral-fork"),
            self._valid(format="safetensors", backend="llamacpp",
                        model_file="a.safetensors", model_files=["a.safetensors"]),
        ]
        for case in bad:
            with self.subTest(case={k: v for k, v in case.items()
                                    if k in ("reasoning_parser", "temperature", "top_p",
                                             "min_p", "top_k", "context", "context_limit",
                                             "output", "format", "backend")}):
                with self.assertRaises(RuntimeError):
                    agent.validate_bootstrap_params(case)

    def test_bad_parser_is_rejected_before_any_download(self):
        agent = load_agent_module()
        params = self._valid(reasoning=True, reasoning_parser="inventado")
        with mock.patch.object(agent, "detect_gpu", side_effect=AssertionError("no gpu")), \
                mock.patch.object(agent, "ensure_model", side_effect=AssertionError("no descargar")):
            with self.assertRaisesRegex(RuntimeError, "Parser"):
                agent.action_bootstrap(params)

    def test_serve_command_rejects_unknown_parser_directly(self):
        agent = load_agent_module()
        with self.assertRaisesRegex(RuntimeError, "Parser"):
            agent.serve_command("vllm", "/m", "a", 8090, "k", 4096,
                                reasoning_parser="inventado")


if __name__ == "__main__":
    unittest.main()
