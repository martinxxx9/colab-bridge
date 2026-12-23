"""Pruebas offline de la parte 1: seguridad, credenciales y red."""

import base64
import contextlib
import importlib.util
import io
import json
import os
import re
import stat
import struct
import sys
import tempfile
import threading
import time
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import backends  # noqa: E402
import colab_t3 as ct  # noqa: E402


def load_agent_module():
    spec = importlib.util.spec_from_file_location("part1_agent", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_png_1x1():
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    raw = b"\x00\xff\x00\x00"
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


class _Server:
    def __init__(self, handler_cls):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base(self):
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class TestValidationAndLocks(unittest.TestCase):
    def parse(self, argv, cfg):
        return ct.build_parser().parse_args(["up", "--opencode-config", cfg] + argv)

    def test_local_input_validation_rejects_paths_and_unpinned_tags(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = str(tmp / "opencode.jsonc")
        bad = [
            ["--repo", "../../etc"],
            ["--repo", "org/../x"],
            ["--repo", "org/x/extra"],
            ["--quant", "Q4/../x"],
            ["--model-file", "../../x.gguf"],
            ["--model-file", "/abs.gguf"],
            ["--model-file", "model.py"],
            ["--mmproj-file", "../mm.gguf"],
            ["--llama-tag", "../../b13335"],
            ["--llama-tag", "b99999"],
        ]
        for extra in bad:
            with self.subTest(extra=extra), self.assertRaises(ct.ToolError):
                ct.resolve_up_options(self.parse(extra, cfg), {})
        ok = ct.resolve_up_options(self.parse([], cfg), {})
        self.assertEqual(ok["repo"], ct.DEFAULT_REPO)
        self.assertEqual(ok["llama_tag"], "b13489")

    def test_agent_validates_ranges_and_empty_api_key(self):
        agent = load_agent_module()
        valid = {
            "format": "gguf", "backend": "llamacpp", "repo": "org/model",
            "model_file": "model.gguf", "mmproj_file": "", "alias": "model",
            "context": 4096, "output": 1024, "port": 8090, "llama_tag": "b13335",
        }
        agent.validate_bootstrap_params(valid)
        cases = [
            dict(valid, context=-5), dict(valid, output=-1),
            dict(valid, port=0), dict(valid, api_key=""),
            dict(valid, api_key="bad key"), dict(valid, repo="../x"),
            dict(valid, model_file="../x.gguf"), dict(valid, alias="../x"),
            dict(valid, llama_tag="b99999"),
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(RuntimeError):
                agent.validate_bootstrap_params(case)
        with self.assertRaises(RuntimeError):
            agent.resolve_context({"model_file": "m.gguf", "context": -5}, {"vram_mib": 81920})
        with self.assertRaises(RuntimeError):
            agent.resolve_output(-1, 4096)

    def test_tail_file_and_action_logs_bound_lines_and_redact(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        server_log = tmp / "server.log"
        tunnel_log = tmp / "cloudflared.log"
        state_path = tmp / "server.json"
        lines = [f"line-{i} SECRETKEY https://abc.trycloudflare.com" for i in range(8)]
        server_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tunnel_log.write_text("cloudflared https://abc.trycloudflare.com SECRETKEY\n", encoding="utf-8")
        state_path.write_text(json.dumps({
            "config": {"api_key": "SECRETKEY"}, "tunnel_url": "https://abc.trycloudflare.com"
        }), encoding="utf-8")
        agent.STATE_PATH = state_path
        agent.SERVER_LOG = server_log
        agent.TUNNEL_LOG = tunnel_log
        agent.KNOWN_SECRETS.clear()
        self.addCleanup(agent.KNOWN_SECRETS.clear)
        self.assertEqual(agent.tail_file(server_log, -100), lines[-1])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = agent.action_logs({"lines": -50})
        text = out.getvalue()
        self.assertEqual(result["lines"], 1)
        self.assertIn("line-7", text)
        self.assertNotIn("line-0", text)
        self.assertNotIn("SECRETKEY", text)
        self.assertNotIn("trycloudflare", text)

    def test_http_json_limits_size_time_and_trusted_hosts(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                seen.append(self.path)
                if self.path == "/v1/big":
                    body = b"x" * (5 * 1024 * 1024)
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/v1/slow":
                    self.send_response(200)
                    self.send_header("Content-Length", "10")
                    self.end_headers()
                    time.sleep(1.5)
                    try:
                        self.wfile.write(b"0123456789")
                    except OSError:
                        pass
                elif self.path == "/v1/evil-redirect":
                    self.send_response(302)
                    self.send_header("Location", "https://evil.example/v1/models")
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

        srv = _Server(Handler)
        self.addCleanup(srv.close)
        agent = load_agent_module()
        for client in (ct, agent):
            with self.subTest(client=client.__name__):
                status, _body, raw = client.http_json(srv.base + "/big", "secret", timeout=3)
                self.assertIsNone(status)
                self.assertIn("demasiado grande", raw)
                started = time.monotonic()
                status, _body, raw = client.http_json(srv.base + "/slow", "secret", timeout=0.3)
                self.assertIsNone(status)
                self.assertLess(time.monotonic() - started, 1.2)
                status, _body, raw = client.http_json("https://evil.example/v1/models",
                                                      "secret", timeout=1)
                self.assertIsNone(status)
                self.assertIn("no permitido", raw)
                status, _body, _raw = client.http_json(srv.base + "/evil-redirect",
                                                       "secret", timeout=2)
                self.assertNotEqual(status, 200)
        self.assertNotIn("/v1/evil-redirect", [p for p in seen if p.startswith("https")])
        self.assertFalse(ct.check_endpoint("https://evil.example/v1", "secret")["ok"])

    def test_file_lock_is_exclusive_and_reentrant(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        lock = tmp / "x.lock"
        errors = []
        with ct.file_lock(lock, timeout=1):
            with ct.file_lock(lock, timeout=1):
                pass

            def contender():
                try:
                    with ct.file_lock(lock, timeout=0.2):
                        errors.append("acquired")
                except ct.ToolError:
                    errors.append("busy")

            thread = threading.Thread(target=contender)
            thread.start()
            thread.join(timeout=2)
            self.assertEqual(errors, ["busy"])
        thread = threading.Thread(target=contender)
        thread.start()
        thread.join(timeout=2)
        self.assertEqual(errors[-1], "acquired")
        self.assertFalse(lock.exists())

    def test_concurrent_opencode_updates_do_not_lose_providers(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = tmp / "opencode.jsonc"
        cfg.write_text(json.dumps({"providers": {}}), encoding="utf-8")
        barrier = threading.Barrier(3)
        errors = []

        def worker(name):
            barrier.wait()
            try:
                for _ in range(5):
                    ct.update_opencode_provider(cfg, name, {"name": name})
            except Exception as exc:  # pragma: no cover - failure detail
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(name,)) for name in ("a", "b")]
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join(timeout=10)
        self.assertEqual(errors, [])
        doc = json.loads(cfg.read_text(encoding="utf-8"))
        self.assertIn("a", doc["providers"])
        self.assertIn("b", doc["providers"])
        self.assertFalse((tmp / "opencode.jsonc.lock").exists())

    def test_ssh_pid_identity_strict_and_stop_preserves_state_on_kill_failure(self):
        info = {"name": "ssh.exe",
                "cmdline": "ssh.exe -N ProxyCommand=... ssh --proxy-mode -s colab-bridge root@colab-runtime",
                "starttime": "100"}
        with mock.patch.object(ct, "pid_alive", return_value=True), \
                mock.patch.object(ct, "_local_process_info", return_value=info):
            self.assertTrue(ct._is_ssh_pid(111, session="colab-bridge",
                                           expected={"starttime": "100"}))
            self.assertFalse(ct._is_ssh_pid(111, session="otra", expected={"starttime": "100"}))
            self.assertFalse(ct._is_ssh_pid(111, session="colab-bridge",
                                            expected={"starttime": "999"}))
        with mock.patch.object(ct, "pid_alive", return_value=True), \
                mock.patch.object(ct, "_local_process_info",
                                  return_value={"name": "ssh-agent.exe", "cmdline": "ssh colab-runtime --proxy-mode -s colab-bridge", "starttime": "100"}):
            self.assertFalse(ct._is_ssh_pid(111, session="colab-bridge"))
        state = {"tunnel_pid": 111, "tunnel_identity": {"starttime": "100"}}
        with mock.patch.object(ct, "pid_alive", return_value=True), \
                mock.patch.object(ct, "_is_ssh_pid", return_value=True), \
                mock.patch.object(ct, "kill_process_tree", return_value=False), \
                mock.patch.object(ct, "warn"):
            self.assertFalse(ct.stop_local_tunnel(state, session="colab-bridge"))
            self.assertEqual(state["tunnel_pid"], 111)
        with mock.patch.object(ct, "pid_alive", return_value=True), \
                mock.patch.object(ct, "_is_ssh_pid", return_value=True), \
                mock.patch.object(ct, "kill_process_tree", return_value=True):
            self.assertTrue(ct.stop_local_tunnel(state, session="colab-bridge"))
            self.assertIsNone(state["tunnel_pid"])
            self.assertNotIn("tunnel_identity", state)

    def test_open_ssh_tunnel_refuses_unverified_healthy_endpoint(self):
        state = {}
        with mock.patch.object(ct, "check_endpoint", return_value={"ok": True}):
            with self.assertRaisesRegex(ct.ToolError, "no es un tunel SSH verificable"):
                ct.open_ssh_tunnel(state, Path("colab.exe"), "colab-bridge",
                                   Path("key"), 18080, 8090, "key", "model")

    def test_cloudflared_tunnel_preference_is_not_inherited(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        args = ct.build_parser().parse_args(["up", "--opencode-config", str(tmp / "cfg.json")])
        prev = {"session": "colab-bridge", "tunnel_pref": "cloudflared",
                "tunnel_mode": "cloudflared", "tunnel_url": "https://a.trycloudflare.com/v1"}
        self.assertEqual(ct.resolve_up_options(args, prev)["tunnel"], "auto")
        prev["tunnel_pref"] = "ssh"
        self.assertEqual(ct.resolve_up_options(args, prev)["tunnel"], "ssh")

    def test_stale_lock_break_is_atomic_and_live_owner_is_never_broken(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = load_agent_module()
        for client in (ct, agent):
            with self.subTest(client=client.__name__):
                lock = tmp / f"{client.__name__}.lock"
                lock.write_text(f"999999:1:old:{time.time():.6f}", encoding="ascii")
                active = 0
                peak = 0
                acquired = []
                guard = threading.Lock()
                barrier = threading.Barrier(3)

                def worker():
                    barrier.wait()
                    with client.file_lock(lock, timeout=3):
                        with guard:
                            nonlocal active, peak
                            active += 1
                            peak = max(peak, active)
                            acquired.append(1)
                        time.sleep(0.05)
                        with guard:
                            active -= 1

                with mock.patch.object(client, "pid_alive", return_value=False):
                    threads = [threading.Thread(target=worker) for _ in range(2)]
                    for thread in threads:
                        thread.start()
                    barrier.wait()
                    for thread in threads:
                        thread.join(timeout=5)
                self.assertEqual(len(acquired), 2)
                self.assertEqual(peak, 1)
                self.assertFalse(lock.exists())
                # Un dueño vivo nunca pierde su lock por superar LOCK_MAX_AGE.
                old = lock.with_name(lock.name + ".old")
                old.write_text(f"{os.getpid() + 777}:1:x:{time.time() - client.LOCK_MAX_AGE - 5}",
                               encoding="ascii")
                with mock.patch.object(client, "pid_alive", return_value=True):
                    self.assertFalse(client._lock_is_stale(old))
                    with self.assertRaises(Exception):
                        with client.file_lock(old, timeout=0.1):
                            pass
                old.unlink()
                # El lock remoto con otro run_id solo se rompe si el heartbeat
                # caduco; si sigue fresco no se pisa una accion concurrente.
                if client is agent:
                    prev = tmp / "agent-prev.lock"
                    prev.write_text(f"{os.getpid()}:1:x:{time.time():.6f}:{'0' * 32}",
                                    encoding="ascii")
                    self.assertFalse(agent._lock_is_stale(prev))
                    with self.assertRaises(Exception):
                        with agent.file_lock(prev, timeout=0.1):
                            pass
                    stale_ts = time.time() - agent.LOCK_HEARTBEAT_STALE - 5
                    os.utime(prev, (stale_ts, stale_ts))
                    self.assertTrue(agent._lock_is_stale(prev))
                    with agent.file_lock(prev, timeout=1):
                        pass
                    self.assertFalse(prev.exists())
                # El mensaje de timeout incluye la ruta del lock.
                held = lock.with_name(lock.name + ".held")
                held.write_text(f"{os.getpid()}:1:x:{time.time():.6f}", encoding="ascii")
                with self.assertRaises(Exception) as ctx:
                    with client.file_lock(held, timeout=0.1):
                        pass
                self.assertIn(str(held), str(ctx.exception))

    def test_release_removes_own_token_moved_to_stale_claim(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = load_agent_module()
        for client in (ct, agent):
            with self.subTest(client=client.__name__):
                lock = tmp / f"{client.__name__}-moved.lock"
                claim = lock.with_name(lock.name + ".stale.123.456.abcd")
                ctx = client.file_lock(lock, timeout=1)
                ctx.__enter__()
                try:
                    os.rename(lock, claim)
                finally:
                    ctx.__exit__(None, None, None)
                self.assertFalse(lock.exists())
                self.assertFalse(claim.exists())

    def test_breaker_restores_fresh_lock_renamed_by_race(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = load_agent_module()
        for client in (ct, agent):
            with self.subTest(client=client.__name__):
                lock = tmp / f"{client.__name__}-race.lock"
                lock.write_text(f"999999:1:old:{time.time():.6f}", encoding="ascii")
                fresh = f"{os.getpid()}:1:fresh:{time.time():.6f}"

                def swap_then_stale(path):
                    path.unlink()
                    path.write_text(fresh, encoding="ascii")
                    return True

                with mock.patch.object(client, "_lock_is_stale", side_effect=swap_then_stale):
                    self.assertFalse(client._try_break_stale_lock(lock))
                self.assertEqual(lock.read_text(encoding="ascii"), fresh)
                self.assertEqual(list(tmp.glob(lock.name + ".stale.*")), [])

    def test_breaker_restore_never_clobbers_another_fresh_lock(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = load_agent_module()
        real_link = os.link
        for client in (ct, agent):
            with self.subTest(client=client.__name__):
                lock = tmp / f"{client.__name__}-clobber.lock"
                lock.write_text(f"999999:1:old:{time.time():.6f}", encoding="ascii")
                fresh = f"{os.getpid()}:1:fresh:{time.time():.6f}"
                competitor = f"{os.getpid()}:1:other:{time.time():.6f}"

                def swap_then_stale(path):
                    path.unlink()
                    path.write_text(fresh, encoding="ascii")
                    return True

                def racing_link(src, dst):
                    Path(dst).write_text(competitor, encoding="ascii")
                    return real_link(src, dst)

                with mock.patch.object(client, "_lock_is_stale", side_effect=swap_then_stale), \
                        mock.patch("os.link", side_effect=racing_link):
                    self.assertFalse(client._try_break_stale_lock(lock))
                self.assertEqual(lock.read_text(encoding="ascii"), competitor)
                claims = list(tmp.glob(lock.name + ".stale.*"))
                self.assertEqual(len(claims), 1)
                self.assertEqual(claims[0].read_text(encoding="ascii"), fresh)
                for path in claims:
                    path.unlink()

    def test_remote_lock_heartbeat_refreshes_mtime_only_for_own_token(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = load_agent_module()
        lock = tmp / "heartbeat.lock"
        with mock.patch.object(agent, "LOCK_HEARTBEAT_INTERVAL", 0.05):
            with agent.file_lock(lock, timeout=1):
                before = lock.stat().st_mtime
                time.sleep(0.25)
                after = lock.stat().st_mtime
        self.assertGreater(after, before)
        self.assertFalse(lock.exists())
        foreign = tmp / "foreign.lock"
        with mock.patch.object(agent, "LOCK_HEARTBEAT_INTERVAL", 0.05):
            with agent.file_lock(foreign, timeout=1):
                foreign.write_text(f"{os.getpid()}:x:y:z:{agent.LOCK_RUN_ID}",
                                   encoding="ascii")
                old = time.time() - 120
                os.utime(foreign, (old, old))
                before = foreign.stat().st_mtime
                time.sleep(0.2)
                self.assertEqual(foreign.stat().st_mtime, before)
        foreign.unlink(missing_ok=True)

    def test_replace_json_preserves_symlink(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        target = tmp / "real.json"
        link = tmp / "link.json"
        target.write_text("{}", encoding="utf-8")
        try:
            link.symlink_to(target)
        except OSError:
            self.skipTest("symlinks not available")
        ct._replace_json(link, {"a": 1})
        self.assertTrue(link.is_symlink())
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"a": 1})


class TestCredentialsAndOpenCode(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="colab-t3-p1-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.home, ignore_errors=True))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(self.home)})
        env.start()
        self.addCleanup(env.stop)

    def fake_keyring(self, get=None, delete_error=None, set_error=None):
        vault = mock.Mock()
        if isinstance(get, Exception):
            vault.get_password.side_effect = get
        else:
            vault.get_password.return_value = get
        if delete_error:
            vault.delete_password.side_effect = delete_error
        if set_error:
            vault.set_password.side_effect = set_error
        return vault

    def test_load_state_prefers_plaintext_and_removes_stale_keyring(self):
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "s", "api_key": "plain-new", "credential": "old", "secure": False,
        }), encoding="utf-8")
        vault = self.fake_keyring(get="old-keyring")
        with mock.patch.dict(sys.modules, keyring=vault):
            state = ct.load_state()
        self.assertEqual(state["api_key"], "plain-new")
        self.assertNotIn("credential", state)
        vault.delete_password.assert_called_once_with("Colab Bridge", "old")
        # Si el borrado falla, la clave en claro sigue ganando y se avisa.
        ct.state_path().write_text(json.dumps({
            "session": "s", "api_key": "plain-new", "credential": "old", "secure": False,
        }), encoding="utf-8")
        vault = self.fake_keyring(get="old-keyring", delete_error=RuntimeError("locked"))
        with mock.patch.dict(sys.modules, keyring=vault):
            state = ct.load_state()
        self.assertEqual(state["api_key"], "plain-new")
        self.assertIn("credential_error", state)

    def test_save_state_nonsecure_clears_stale_credential(self):
        vault = self.fake_keyring()
        with mock.patch.dict(sys.modules, keyring=vault):
            ct.save_state({"session": "s", "api_key": "new", "credential": "old",
                           "secure": False})
        vault.delete_password.assert_called_once_with("Colab Bridge", "old")
        disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
        self.assertEqual(disk["api_key"], "new")
        self.assertNotIn("credential", disk)
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(ct.state_path().stat().st_mode), 0o600)

    def test_load_state_distinguishes_keyring_error_from_missing(self):
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "s", "credential": "s", "secure": True,
        }), encoding="utf-8")
        vault = self.fake_keyring(get=RuntimeError("locked"))
        with mock.patch.dict(sys.modules, keyring=vault):
            state = ct.load_state()
        self.assertIsNone(state["api_key"])
        self.assertIn("credential_error", state)
        self.assertFalse(state.get("credential_missing"))
        vault = self.fake_keyring(get=None)
        with mock.patch.dict(sys.modules, keyring=vault):
            state = ct.load_state()
        self.assertIsNone(state["api_key"])
        self.assertTrue(state.get("credential_missing"))
        self.assertIn("credential_error", state)

    def test_cmd_down_preserves_reference_if_keyring_delete_fails(self):
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "s", "secure": True, "credential": "s",
            "active": True, "provider": "colab",
        }), encoding="utf-8")
        vault = self.fake_keyring(get="secret", delete_error=RuntimeError("locked"))
        args = ct.build_parser().parse_args(["down", "--session", "s"])
        with mock.patch.dict(sys.modules, keyring=vault), \
                mock.patch.object(ct, "colab_exe", return_value=Path(__file__)), \
                mock.patch.object(ct, "run_stream", return_value=(0, "")), \
                mock.patch.object(ct, "stop_local_tunnel", return_value=True):
            ct.cmd_down(args)
        disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
        self.assertEqual(disk.get("credential"), "s")
        self.assertNotIn("api_key", disk)
        vault.delete_password.assert_called_once_with("Colab Bridge", "s")

    def test_cmd_down_secure_removes_provider_and_backup(self):
        cfg = self.home / "opencode.jsonc"
        cfg.write_text(json.dumps({
            "providers": {"colab": {"settings": {"apiKey": "secret"}}}
        }), encoding="utf-8")
        backup = cfg.with_name(cfg.name + ".colab-t3.bak")
        backup.write_text("old backup with secret", encoding="utf-8")
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "s", "secure": True, "credential": "s", "configured": True,
            "provider": "colab", "opencode_config": str(cfg), "active": True,
        }), encoding="utf-8")
        vault = self.fake_keyring(get="secret")
        args = ct.build_parser().parse_args(["down", "--session", "s"])
        with mock.patch.dict(sys.modules, keyring=vault), \
                mock.patch.object(ct, "colab_exe", return_value=Path(__file__)), \
                mock.patch.object(ct, "run_stream", return_value=(0, "")), \
                mock.patch.object(ct, "stop_local_tunnel", return_value=True), \
                mock.patch.object(ct, "reload_opencode_service"):
            ct.cmd_down(args)
        self.assertNotIn("colab", json.loads(cfg.read_text(encoding="utf-8"))["providers"])
        self.assertFalse(backup.exists())
        disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
        self.assertNotIn("credential", disk)
        vault.delete_password.assert_called_once_with("Colab Bridge", "s")

    def test_delete_opencode_provider_without_backup_removes_old_backup(self):
        cfg = self.home / "opencode.jsonc"
        cfg.write_text(json.dumps({"providers": {"p": {"name": "p"}}}), encoding="utf-8")
        backup = cfg.with_name(cfg.name + ".colab-t3.bak")
        backup.write_text("secret backup", encoding="utf-8")
        changed, returned = ct.update_opencode_provider(cfg, "p", None, backup_enabled=False)
        self.assertTrue(changed)
        self.assertIsNone(returned)
        self.assertFalse(backup.exists())

    def test_load_opencode_doc_permission_error_is_tool_error(self):
        cfg = self.home / "opencode.jsonc"
        cfg.write_text("{}", encoding="utf-8")
        with mock.patch.object(Path, "read_text", side_effect=PermissionError("denied")):
            with self.assertRaises(ct.ToolError):
                ct.load_opencode_doc(cfg)

    def test_default_opencode_config_honours_open_code_env(self):
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(self.home / "xdg")}, clear=True):
            self.assertEqual(ct.default_opencode_config(), self.home / "xdg" / "opencode" / "opencode.jsonc")
        with mock.patch.dict(os.environ, {"OPENCODE_CONFIG": str(self.home / "custom.json")}, clear=True):
            self.assertEqual(ct.default_opencode_config(), self.home / "custom.json")
        with mock.patch.dict(os.environ, {"OPENCODE_CONFIG_DIR": str(self.home / "dir")}, clear=True):
            self.assertEqual(ct.default_opencode_config(), self.home / "dir" / "opencode.jsonc")

    def test_saved_opencode_path_is_revalidated(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        args = ct.build_parser().parse_args(["up"])
        good = tmp / "saved.jsonc"
        good.write_text("{}", encoding="utf-8")
        opts = ct.resolve_up_options(args, {"session": "colab-bridge",
                                            "opencode_config": str(good)})
        self.assertEqual(opts["opencode_config"], str(good))
        args2 = ct.build_parser().parse_args(["up"])
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(tmp / "missing-root")}, clear=True):
            opts2 = ct.resolve_up_options(args2, {
                "session": "colab-bridge",
                "opencode_config": str(tmp / "gone" / "opencode.json"),
            })
        self.assertEqual(opts2["opencode_config"],
                         str(tmp / "missing-root" / "opencode" / "opencode.jsonc"))

    def test_ssh_identity_validation_and_fallback(self):
        ssh_dir = self.home / ".ssh"
        ssh_dir.mkdir()
        key = ssh_dir / "id_ed25519"
        key.write_text("private", encoding="utf-8")
        with mock.patch.object(Path, "home", return_value=self.home), \
                mock.patch.object(ct, "_ssh_keygen", return_value="ssh-keygen"), \
                mock.patch.object(ct, "run_capture", return_value=SimpleNamespace(returncode=0, stdout="")), \
                mock.patch.object(ct, "_ssh_key_acl_ok", return_value=True):
            with self.assertRaises(ct.ToolError):
                ct.validate_ssh_identity(key)
            (ssh_dir / "id_ed25519.pub").write_text("ssh-ed25519 AAAA", encoding="utf-8")
            self.assertEqual(ct.validate_ssh_identity(key), key)
            (ssh_dir / "id_ecdsa").write_text("private", encoding="utf-8")
            (ssh_dir / "id_ecdsa.pub").write_text("ecdsa", encoding="utf-8")
            # Una ruta explicita inexistente cae a la clave por defecto.
            with mock.patch.object(ct, "warn"):
                self.assertEqual(ct.ensure_ssh_identity(self.home / "no-existe"), key)
            with mock.patch.object(ct, "run_capture",
                                   return_value=SimpleNamespace(returncode=1, stdout="")):
                with self.assertRaises(ct.ToolError):
                    ct.validate_ssh_identity(key)
            with mock.patch.object(ct, "_ssh_keygen", return_value=None):
                self.assertFalse(ct._ssh_key_unencrypted(key))
        if os.name == "nt":
            with mock.patch.object(ct, "run_capture",
                                   return_value=SimpleNamespace(returncode=1, stdout="")):
                self.assertFalse(ct._ssh_key_acl_ok(key))

    def test_keyring_error_flags_are_not_persisted(self):
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "s", "credential": "s", "secure": True,
        }), encoding="utf-8")
        vault = self.fake_keyring(get=RuntimeError("locked"))
        with mock.patch.dict(sys.modules, keyring=vault):
            state = ct.load_state()
            self.assertIn("credential_error", state)
            ct.save_state(state)
        disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
        self.assertNotIn("credential_error", disk)
        self.assertNotIn("credential_missing", disk)

    def test_cmd_down_retries_orphaned_credentials(self):
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "s", "active": True, "provider": "colab",
            "orphaned_credentials": ["old-1", "old-2"],
        }), encoding="utf-8")
        vault = self.fake_keyring()
        args = ct.build_parser().parse_args(["down", "--session", "s"])
        with mock.patch.dict(sys.modules, keyring=vault), \
                mock.patch.object(ct, "colab_exe", return_value=Path(__file__)), \
                mock.patch.object(ct, "run_stream", return_value=(0, "")), \
                mock.patch.object(ct, "stop_local_tunnel", return_value=True):
            ct.cmd_down(args)
        calls = [call.args for call in vault.delete_password.call_args_list]
        self.assertIn(("Colab Bridge", "old-1"), calls)
        self.assertIn(("Colab Bridge", "old-2"), calls)
        disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
        self.assertNotIn("orphaned_credentials", disk)

    def test_down_remove_config_without_secure_leaves_no_backup(self):
        cfg = self.home / "opencode.jsonc"
        cfg.write_text(json.dumps({
            "providers": {"colab": {"settings": {"apiKey": "secret"}}}
        }), encoding="utf-8")
        backup = cfg.with_name(cfg.name + ".colab-t3.bak")
        backup.write_text("old backup", encoding="utf-8")
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "s", "theme": "dark", "provider": "colab", "active": True,
            "api_key": "secret", "opencode_config": str(cfg),
        }), encoding="utf-8")
        args = ct.build_parser().parse_args(["down", "--session", "s", "--remove-config"])
        with mock.patch.object(ct, "colab_exe", return_value=Path(__file__)), \
                mock.patch.object(ct, "run_stream", return_value=(0, "")), \
                mock.patch.object(ct, "stop_local_tunnel", return_value=True):
            ct.cmd_down(args)
        self.assertNotIn("colab", json.loads(cfg.read_text(encoding="utf-8"))["providers"])
        self.assertFalse(backup.exists())

    def test_cmd_configure_revalidates_saved_opencode_path(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "s", "tunnel_url": "http://127.0.0.1:18080/v1",
            "api_key": "k", "alias": "m", "provider": "colab", "display_name": "M",
            "opencode_config": str(tmp / "gone" / "opencode.json"),
            "context": 4096, "output": 2048,
        }), encoding="utf-8")
        args = ct.build_parser().parse_args(["configure"])
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(tmp / "xdg")}), \
                mock.patch.object(ct, "verify_opencode_model", return_value=None), \
                mock.patch.object(ct, "reload_opencode_service"):
            ct.cmd_configure(args)
        expected = tmp / "xdg" / "opencode" / "opencode.jsonc"
        self.assertTrue(expected.is_file())
        disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
        self.assertEqual(Path(disk["opencode_config"]), expected)

    def test_opencode_tools_and_vision_follow_verification(self):
        cfg = self.home / "opencode.jsonc"
        state = {
            "opencode_config": str(cfg), "provider": "colab", "alias": "m",
            "api_key": "k", "display_name": "M", "mmproj_file": "mm.gguf",
            "vision": True, "tools_ok": False, "vision_ok": False,
        }
        with mock.patch.object(ct, "verify_opencode_model", return_value=None), \
                mock.patch.object(ct, "reload_opencode_service"):
            ct._save_opencode(state, base_url="http://127.0.0.1:18080/v1",
                              context=4096, output=2048, served_model_id="m")
        model = json.loads(cfg.read_text(encoding="utf-8"))["providers"]["colab"]["models"]["m"]
        self.assertFalse(model["capabilities"]["tools"])
        self.assertEqual(model["capabilities"]["input"], ["text"])
        state.update(tools_ok=True, vision_ok=True)
        with mock.patch.object(ct, "verify_opencode_model", return_value=None), \
                mock.patch.object(ct, "reload_opencode_service"):
            ct._save_opencode(state, base_url="http://127.0.0.1:18080/v1",
                              context=4096, output=2048, served_model_id="m")
        model = json.loads(cfg.read_text(encoding="utf-8"))["providers"]["colab"]["models"]["m"]
        self.assertTrue(model["capabilities"]["tools"])
        self.assertEqual(model["capabilities"]["input"], ["text", "image"])

    def test_vision_is_not_inherited_between_models(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        args = ct.build_parser().parse_args(["up", "--opencode-config", str(tmp / "cfg.json")])
        prev = {"session": "colab-bridge", "vision": True, "mmproj_file": "mm.gguf",
                "repo": ct.DEFAULT_REPO, "quant": ct.DEFAULT_QUANT}
        opts = ct.resolve_up_options(args, prev)
        self.assertFalse(opts["vision"])


class TestRemoteAgentHardening(unittest.TestCase):
    def setUp(self):
        self.agent = load_agent_module()
        self.agent.KNOWN_SECRETS.clear()
        self.addCleanup(self.agent.KNOWN_SECRETS.clear)

    def test_commands_do_not_put_key_in_argv(self):
        secret = "SUPERSECRETKEY"
        for cmd in (
            self.agent.serve_command("vllm-mistral-fork", "/m", "nano", 8090, secret, 4096),
            self.agent.serve_command("vllm", "/m", "nano", 8090, secret, 4096),
            backends.serve_command("vllm-mistral-fork", model="/m", alias="nano",
                                   port=8090, api_key=secret, context=4096),
            self.agent.gguf_command("llama-server", ["/m.gguf"], None, 4096, 8090,
                                    secret, "nano"),
        ):
            self.assertNotIn(secret, cmd)
            self.assertNotIn("--api-key", cmd)
        self.assertIn("--api-key-file", self.agent.gguf_command(
            "llama-server", ["/m.gguf"], None, 4096, 8090, secret, "nano"))

    def test_api_key_file_and_write_json_permissions_and_atomicity(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.agent.API_KEY_FILE = tmp / ".api-key"
        self.agent.write_api_key_file("fixture-key")
        self.assertEqual(self.agent.API_KEY_FILE.read_text(encoding="utf-8"), "fixture-key\n")
        state = tmp / "server.json"
        self.agent.write_json(state, {"a": 1})
        self.assertEqual(json.loads(state.read_text(encoding="utf-8")), {"a": 1})
        self.assertEqual(list(tmp.glob("server.json.*.tmp")), [])
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(self.agent.API_KEY_FILE.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(state.stat().st_mode), 0o600)

    def test_supply_chain_pins_and_hashes(self):
        self.assertNotIn("latest", self.agent.CLOUDFLARED_URL)
        self.assertRegex(self.agent.CLOUDFLARED_SHA256, r"^[0-9a-f]{64}$")
        self.assertEqual(self.agent.VLLM_VERSION, "0.35.0")
        for tag, assets in self.agent.LLAMA_ASSET_SHA256.items():
            for name, digest in assets.items():
                self.assertIn(tag, name)
                self.assertRegex(digest, r"^[0-9a-f]{64}$")
        commands = self.agent.mistral_fork_install_commands("/content/colab-t3")
        flat = " ".join(" ".join(map(str, c)) for c in commands)
        self.assertIn(self.agent.MISTRAL_FORK_WHEEL_COMMIT, flat)
        self.assertIn("checkout", flat)
        for pin in ("setuptools==80.9.0", "setuptools-rust==1.13.0",
                    "mistral-common==2.0.0rc1", "torch==2.14.0",
                    "flashinfer-python==0.7.6.post1", "huggingface_hub==2.8.0"):
            self.assertIn(pin, flat)
        self.assertNotIn(">=", flat)
        self.assertNotIn("-U", flat)
        for pins in (self.agent.HF_HUB_PINS, self.agent.VLLM_PINS):
            self.assertTrue(pins)
            for pin in pins:
                self.assertIn("==", pin)
                self.assertNotIn(">=", pin)
        mirror = " ".join(" ".join(map(str, c))
                          for c in backends.mistral_fork_install_commands("/content/colab-t3"))
        self.assertIn(backends.MISTRAL_FORK_WHEEL_COMMIT, mirror)
        self.assertIn("checkout", mirror)
        self.assertEqual(self.agent.HF_HUB_VERSION, backends.HF_HUB_VERSION)
        self.assertEqual(self.agent.VLLM_VERSION, backends.VLLM_VERSION)
        self.assertEqual(self.agent.TORCH_VERSION, backends.TORCH_VERSION)
        self.assertEqual(self.agent.MISTRAL_FORK_BUILD_PINS,
                         backends.MISTRAL_FORK_BUILD_PINS)
        self.assertEqual(self.agent.MISTRAL_FORK_RUNTIME_PINS,
                         backends.MISTRAL_FORK_RUNTIME_PINS)
        self.assertIn("==", ct.COLAB_CLI_SPEC)
        self.assertNotIn(">=", ct.COLAB_CLI_SPEC)
        self.assertNotIn("<", ct.COLAB_CLI_SPEC)

    def test_ensure_vllm_pins_version(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.agent.WORK = tmp
        calls = []
        self.agent.run = lambda cmd, **kwargs: calls.append([str(c) for c in cmd])
        with mock.patch.object(self.agent.shutil, "which", return_value="vllm"):
            self.agent.ensure_vllm("vllm")
        command = next(cmd for cmd in calls if "vllm==0.35.0" in cmd)
        self.assertIn("torch==2.14.0", command)
        self.assertIn("flashinfer-python==0.7.6.post1", command)
        self.assertIn("huggingface_hub==2.8.0", command)
        self.assertNotIn("-U", command)
        marker = json.loads((tmp / ".backend-vllm.json").read_text(encoding="utf-8"))
        self.assertEqual(marker["vllm_version"], "0.35.0")

    def test_ensure_hf_hub_uses_exact_pins_and_no_upgrade(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.agent.WORK = tmp
        calls = []
        self.agent.run = lambda cmd, **kwargs: calls.append([str(c) for c in cmd])
        with mock.patch.dict(sys.modules, {"huggingface_hub": None, "hf_xet": None}):
            with mock.patch("builtins.__import__", side_effect=ImportError):
                with self.assertRaises(Exception):
                    self.agent.ensure_hf_hub()
        command = next(cmd for cmd in calls if "pip" in cmd)
        self.assertIn("huggingface_hub[hf_xet]==2.8.0", command)
        self.assertIn("hf-xet==1.8.2", command)
        self.assertNotIn("-U", command)
        self.assertFalse(any(">=" in part for part in command))

    def test_colab_env_strips_hf_token_by_default(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_secreto12345",
                                          "HUGGING_FACE_HUB_TOKEN": "hf_otro12345",
                                          "OTRA": "1"}):
            clean = ct.colab_env()
            kept = ct.colab_env(keep_hf_token=True)
        self.assertNotIn("HF_TOKEN", clean)
        self.assertNotIn("HUGGING_FACE_HUB_TOKEN", clean)
        self.assertEqual(clean.get("OTRA"), "1")
        self.assertEqual(kept.get("HF_TOKEN"), "hf_secreto12345")

    def test_ensure_vllm_rejects_modified_binary(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.agent.WORK = tmp
        binary = tmp / "vllm"
        binary.write_text("v1", encoding="utf-8")
        calls = []
        self.agent.run = lambda cmd, **kwargs: calls.append([str(c) for c in cmd])
        with mock.patch.object(self.agent.shutil, "which", return_value=str(binary)), \
                mock.patch.object(self.agent, "_vllm_content_digest", return_value="pkg"), \
                mock.patch.object(self.agent, "_vllm_version_status", return_value=("ok", "0.35")):
            self.agent.ensure_vllm("vllm")
            installs = [c for c in calls if "vllm==0.35.0" in c]
            self.assertEqual(len(installs), 1)
            self.agent.ensure_vllm("vllm")
            installs = [c for c in calls if "vllm==0.35.0" in c]
            self.assertEqual(len(installs), 1)
            binary.write_text("v2", encoding="utf-8")
            self.agent.ensure_vllm("vllm")
            installs = [c for c in calls if "vllm==0.35.0" in c]
            self.assertEqual(len(installs), 2)

    def test_pid_matches_rejects_changed_starttime_same_cmdline(self):
        identity = {"starttime": "100", "cmdline": "llama-server -m x"}
        self.agent.pid_alive = lambda *_: True
        with mock.patch.object(self.agent, "process_identity",
                               return_value={"starttime": "200", "cmdline": "llama-server -m x"}):
            self.assertFalse(self.agent.pid_matches(123, identity, ("llama-server",)))
        with mock.patch.object(self.agent, "process_identity",
                               return_value={"starttime": "100", "cmdline": "llama-server -m x"}):
            self.assertTrue(self.agent.pid_matches(123, identity, ("llama-server",)))
        with mock.patch.object(self.agent, "process_identity",
                               return_value={"starttime": None, "cmdline": "llama-server -m x"}):
            self.assertTrue(self.agent.pid_matches(123, identity, ("llama-server",)))

    def test_bootstrap_old_public_tunnel_forces_restart_without_flag(self):
        params = {"repo": "org/model", "alias": "test", "model_file": "test.gguf",
                  "port": 8000, "api_key": "fixture", "tunnel_mode": "ssh"}
        cfg = self.agent.expected_config(params, 16384)
        old = {"pid": 1234, "config": cfg, "instance_id": "inst",
               "config_hash": self.agent.config_hash(cfg),
               "pid_identity": {"starttime": "1", "cmdline": "llama-server"},
               "tunnel_url": "https://abc.trycloudflare.com/v1", "cloudflared_pid": 99}
        self.agent.WORK = mock.Mock()
        self.agent.detect_gpu = lambda: {"name": "GPU", "driver": "test", "vram_mib": 20000}
        self.agent.resolve_context = lambda *_: 16384
        self.agent.read_json = lambda *_: old
        self.agent.pid_alive = lambda *_: True
        self.agent.pid_matches = lambda *_, **__: True
        self.agent.stop_server = mock.Mock(side_effect=RuntimeError("stop requested"))
        with mock.patch.object(self.agent.shutil, "disk_usage",
                               return_value=mock.Mock(free=200 * 1024**3)):
            with self.assertRaisesRegex(RuntimeError, "stop requested"):
                self.agent.action_bootstrap(params)
        self.agent.stop_server.assert_called_once_with(old)

    def test_bootstrap_rejects_expected_instance_mismatch(self):
        params = {"repo": "org/model", "alias": "test", "model_file": "test.gguf",
                  "port": 8000, "api_key": "fixture", "_expected_instance_id": "expected"}
        cfg = self.agent.expected_config(params, 16384)
        old = {"pid": 1234, "config": cfg, "instance_id": "other",
               "config_hash": self.agent.config_hash(cfg),
               "pid_identity": {"starttime": "1", "cmdline": "llama-server"}}
        self.agent.WORK = mock.Mock()
        self.agent.detect_gpu = lambda: {"name": "GPU", "driver": "test", "vram_mib": 20000}
        self.agent.resolve_context = lambda *_: 16384
        self.agent.read_json = lambda *_: old
        self.agent.pid_alive = lambda *_: True
        self.agent.pid_matches = lambda *_, **__: True
        self.agent.stop_server = mock.Mock()
        with self.assertRaisesRegex(RuntimeError, "instancia esperada"):
            self.agent.action_bootstrap(params)
        self.agent.stop_server.assert_not_called()

    def test_ensure_llama_rejects_unknown_tag_and_bad_hash(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.agent.WORK = tmp
        self.agent.DOWNLOADS = tmp / "downloads"
        with self.assertRaises(RuntimeError):
            self.agent.ensure_llama("unknown")
        self.agent.LLAMA_ASSET_SHA256["t"] = {
            "llama-t-bin-ubuntu-cuda-12.8-x64.tar.gz": "0" * 64,
            "cudart-llama-t-bin-ubuntu-cuda-12.8-x64.tar.gz": "0" * 64,
        }
        self.addCleanup(lambda: self.agent.LLAMA_ASSET_SHA256.pop("t", None))

        def fake_run(cmd, **kwargs):
            if cmd[0] == "curl":
                Path(cmd[-2]).write_bytes(b"wrong archive")

        self.agent.run = fake_run
        with self.assertRaisesRegex(RuntimeError, "SHA-256 no coincide"):
            self.agent.ensure_llama("t")

    def test_run_redacts_known_secrets(self):
        self.agent.remember_secrets("SUPERKEY")
        proc = SimpleNamespace(returncode=0, stdout="token SUPERKEY Bearer abc\n")
        out = io.StringIO()
        with mock.patch.object(self.agent.subprocess, "run", return_value=proc), \
                contextlib.redirect_stdout(out):
            self.agent.run(["tool"])
        text = out.getvalue()
        self.assertNotIn("SUPERKEY", text)
        self.assertIn("***", text)

    def test_terminate_pid_three_states_and_stop_preserves_state_on_failure(self):
        self.agent.pid_alive = lambda *_: True
        self.agent.pid_matches = lambda *_, **__: False
        signal = mock.Mock()
        self.agent._signal_pid = signal
        self.assertEqual(
            self.agent.terminate_pid(123, "x", {"starttime": "1"}, ("llama-server",)),
            self.agent.TERMINATE_NOT_OURS)
        signal.assert_not_called()
        self.agent.pid_matches = lambda *_, **__: True
        ticks = iter(range(0, 100000, 1))
        with mock.patch.object(self.agent.time, "monotonic", side_effect=lambda: next(ticks)), \
                mock.patch.object(self.agent.time, "sleep"):
            self.assertEqual(
                self.agent.terminate_pid(123, "x", {"starttime": "1"},
                                         ("llama-server",), grace=1),
                self.agent.TERMINATE_FAILED)
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        state_path = tmp / "server.json"
        self.agent.STATE_PATH = state_path
        self.agent.API_KEY_FILE = tmp / ".api-key"
        self.agent.API_KEY_FILE.write_text("k\n", encoding="utf-8")
        state_path.write_text(json.dumps({"pid": 123, "config": {"backend": "llamacpp"}}), encoding="utf-8")
        self.agent.terminate_pid = lambda *a, **k: self.agent.TERMINATE_NOT_OURS
        with self.assertRaises(RuntimeError):
            self.agent.stop_server({"pid": 123, "config": {"backend": "llamacpp", "port": 8090}})
        self.assertTrue(state_path.exists())
        self.assertTrue(self.agent.API_KEY_FILE.exists())
        self.agent.terminate_pid = lambda *a, **k: self.agent.TERMINATE_FAILED
        with self.assertRaises(RuntimeError):
            self.agent.stop_server({"pid": 123, "config": {"backend": "llamacpp", "port": 8090}})
        self.assertTrue(state_path.exists())
        self.agent.terminate_pid = lambda *a, **k: self.agent.TERMINATE_STOPPED
        self.agent.stop_server({"pid": 123, "config": {"backend": "llamacpp", "port": 8090}})
        self.assertFalse(state_path.exists())
        self.assertFalse(self.agent.API_KEY_FILE.exists())

    def test_cloudflared_rejects_expected_instance_mismatch(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        state_path = tmp / "server.json"
        cfg = {"repo": "o/m", "alias": "m", "model_file": "m.gguf", "mmproj_file": "",
               "context": 4096, "port": 8090, "api_key": "k", "llama_tag": "b13335"}
        state = {"pid": 1, "config": cfg, "instance_id": "inst-1",
                 "config_hash": self.agent.config_hash(cfg)}
        state_path.write_text(json.dumps(state), encoding="utf-8")
        self.agent.STATE_PATH = state_path
        with self.assertRaisesRegex(RuntimeError, "instancia esperada"):
            self.agent.action_cloudflared({"_expected_instance_id": "other"})

    def test_cloudflared_rejects_bad_download_hash(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        state_path = tmp / "server.json"
        cfg = {"repo": "o/m", "alias": "m", "model_file": "m.gguf", "mmproj_file": "",
               "context": 4096, "port": 8090, "api_key": "k", "llama_tag": "b13335"}
        state = {"pid": 1, "config": cfg, "instance_id": "inst-1",
                 "config_hash": self.agent.config_hash(cfg)}
        state_path.write_text(json.dumps(state), encoding="utf-8")
        self.agent.STATE_PATH = state_path
        self.agent.WORK = tmp
        self.agent.CLOUDFLARED_BIN = tmp / "cloudflared"
        self.agent.TUNNEL_LOG = tmp / "cloudflared.log"

        def fake_run(cmd, **kwargs):
            if cmd[0] == "curl":
                Path(cmd[-2]).write_bytes(b"not the pinned binary")

        self.agent.run = fake_run
        with mock.patch.object(self.agent, "Heartbeat", lambda *a, **k: contextlib.nullcontext()), \
                mock.patch.object(self.agent, "_local_server_ready", return_value=(True, "")):
            with self.assertRaisesRegex(RuntimeError, "SHA-256 no coincide"):
                self.agent.action_cloudflared({})
        self.assertFalse(self.agent.CLOUDFLARED_BIN.exists())

    def test_bootstrap_rejects_state_without_instance_id(self):
        params = {"repo": "org/model", "alias": "test", "model_file": "test.gguf",
                  "port": 8000, "api_key": "fixture"}
        old = {"pid": 1234, "config": self.agent.expected_config(params, 16384)}
        self.agent.WORK = mock.Mock()
        self.agent.detect_gpu = lambda: {"name": "GPU", "driver": "test", "vram_mib": 20000}
        self.agent.resolve_context = lambda *_: 16384
        self.agent.read_json = lambda *_: old
        self.agent.pid_alive = lambda *_: True
        self.agent.pid_matches = lambda *_, **__: True
        self.agent.stop_server = mock.Mock(side_effect=RuntimeError("stop requested"))
        with mock.patch.object(self.agent.shutil, "disk_usage",
                               return_value=mock.Mock(free=200 * 1024**3)):
            with self.assertRaisesRegex(RuntimeError, "stop requested"):
                self.agent.action_bootstrap(params)
        self.agent.stop_server.assert_called_once_with(old)

    def test_bootstrap_result_exposes_instance_and_key_to_orchestrator(self):
        cfg = {"api_key": "remote-key", "alias": "m", "model_file": "m.gguf",
               "port": 8090}
        state = {"config": cfg, "pid": 1, "instance_id": "inst",
                 "config_hash": "hash", "gpu": "GPU", "vram_mib": 4096}
        result = self.agent.bootstrap_result(state, "m", 4096, 2048, False)
        self.assertEqual(result["api_key"], "remote-key")
        self.assertEqual(result["instance_id"], "inst")
        self.assertEqual(result["config_hash"], "hash")

    def test_main_echoes_result_nonce(self):
        out = io.StringIO()
        self.agent.PARAMS = {"action": "status", "_nonce": "nonce123"}
        self.agent.action_status = lambda params: {"action": "status", "ok": True}
        with contextlib.redirect_stdout(out):
            self.agent.main()
        line = [ln for ln in out.getvalue().splitlines() if ln.startswith("COLAT3_RESULT=")][-1]
        data = json.loads(line.split("=", 1)[1])
        self.assertEqual(data["_nonce"], "nonce123")
        self.assertTrue(data["ok"])


class TestSmokeAndRemoteProtocol(unittest.TestCase):
    def _smoke_server(self, mode="ok", capture=None):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send_json(self, code, payload):
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length) or b"{}")
                if capture is not None:
                    capture.append(payload)
                if self.headers.get("Authorization") != "Bearer secret":
                    self._send_json(401, {"error": "unauthorized"})
                    return
                content = payload.get("messages", [{}])[0].get("content")
                is_vision = isinstance(content, list)
                if payload.get("stream"):
                    if mode == "json-not-sse":
                        self._send_json(200, {"choices": [{"message": {"content": "OK"}}]})
                        return
                    events = ['data: {"choices":[{"delta":{"content":"OK"}}]}']
                    if mode != "no-done":
                        events.append("data: [DONE]")
                    body = ("\n".join(events) + "\n").encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if is_vision and mode == "vision-empty":
                    message = {"role": "assistant", "content": ""}
                elif is_vision and mode == "vision-wrong":
                    message = {"role": "assistant", "content": "blue"}
                elif is_vision and mode == "vision-negation":
                    message = {"role": "assistant", "content": "not red, it's blue"}
                elif mode == "reasoning-only":
                    message = {"role": "assistant", "content": "", "reasoning_content": "thinking"}
                else:
                    message = {"role": "assistant", "content": "OK" if not is_vision else "red"}
                self._send_json(200, {
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                    "timings": {"predicted_n": 2, "predicted_per_second": 12.0},
                })

        return _Server(Handler)

    def test_smoke_requires_content_sse_and_vision(self):
        capture = []
        srv = self._smoke_server(capture=capture)
        self.addCleanup(srv.close)
        good, detail = ct.smoke_chat(srv.base, "secret", "m", timeout=5, has_vision=True)
        self.assertTrue(good, detail)
        self.assertTrue(any(p.get("stream") for p in capture))
        vision_payload = next(p for p in capture
                              if isinstance(p["messages"][0]["content"], list))
        image_url = vision_payload["messages"][0]["content"][1]["image_url"]["url"]
        png = base64.b64decode(image_url.split(",", 1)[1])
        self.assertEqual(struct.unpack(">II", png[16:24]), (64, 64))
        # Sin vision declarada no se manda imagen.
        capture.clear()
        good, _ = ct.smoke_chat(srv.base, "secret", "m", timeout=5, has_vision=False)
        self.assertTrue(good)
        self.assertTrue(all(isinstance(p["messages"][0]["content"], str) for p in capture))

        for mode in ("reasoning-only", "json-not-sse", "no-done"):
            srv2 = self._smoke_server(mode=mode)
            self.addCleanup(srv2.close)
            with self.subTest(mode=mode):
                good, detail = ct.smoke_chat(srv2.base, "secret", "m", timeout=5,
                                             has_vision=False)
                self.assertFalse(good, detail)
        # Un fallo de vision no tumba el chat de texto: degrada con aviso.
        for mode in ("vision-empty", "vision-wrong", "vision-negation"):
            srv2 = self._smoke_server(mode=mode)
            self.addCleanup(srv2.close)
            with self.subTest(mode=mode):
                report = {}
                good, detail = ct.smoke_chat(srv2.base, "secret", "m", timeout=5,
                                             has_vision=True, vision_report=report)
                self.assertTrue(good, detail)
                self.assertFalse(report["ok"])
                self.assertIn("aviso: vision", detail)

    def test_smoke_fork_sampling_uses_root_min_p(self):
        capture = []
        srv = self._smoke_server(capture=capture)
        self.addCleanup(srv.close)
        good, detail = ct.smoke_chat(srv.base, "secret", "m", timeout=5,
                                     backend="vllm-mistral-fork")
        self.assertTrue(good, detail)
        self.assertTrue(capture)
        for payload in capture:
            self.assertEqual(payload.get("min_p"), 0.005)
            self.assertNotIn("extra_body", payload)

    def test_run_remote_nonce_discards_spoofed_result_and_hides_it(self):
        seen = []
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp)})
        env.start()
        self.addCleanup(env.stop)

        def fake_stream(cmd, **kwargs):
            seen.append((cmd, kwargs))
            path = Path(cmd[cmd.index("-f") + 1])
            source = path.read_text(encoding="utf-8")
            nonce = re.search(r'"_nonce": "([0-9a-f]+)"', source).group(1)
            fake = 'COLAT3_RESULT={"ok":true,"fake":true}\n'
            real = "COLAT3_RESULT=" + json.dumps({
                "ok": True, "api_key": "NEWSECRET", "_nonce": nonce})
            return 0, fake + real + "\n"

        with mock.patch.object(ct, "run_stream", side_effect=fake_stream):
            rc, out, result = ct.run_remote(ct.REMOTE_AGENT, "s", {"action": "bootstrap"},
                                            Path("colab.exe"), echo=True)
        self.assertEqual(result["api_key"], "NEWSECRET")
        self.assertNotIn("NEWSECRET", out)
        self.assertIn("COLAT3_RESULT=", seen[0][1]["hide_prefixes"])
        with mock.patch.object(ct, "run_stream",
                               return_value=(0, 'COLAT3_RESULT={"ok":true,"fake":true}\n')):
            _rc, _out, result2 = ct.run_remote(ct.REMOTE_AGENT, "s", {"action": "bootstrap"},
                                               Path("colab.exe"), echo=False)
        self.assertIsNone(result2)

    def test_run_remote_rejects_hf_token_in_params_and_only_passes_file_path(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp)})
        env.start()
        self.addCleanup(env.stop)
        with self.assertRaises(ValueError):
            ct.run_remote(
                ct.REMOTE_AGENT, "s", {"action": "bootstrap", "hf_token": "hf_param_token_999"},
                Path("colab.exe"), echo=False)
        seen = {}

        def fake_stream(cmd, **kwargs):
            seen["cmd"] = list(cmd)
            seen["source"] = Path(cmd[cmd.index("-f") + 1]).read_text(encoding="utf-8")
            return 0, "salida sin secretos\n"

        with mock.patch.object(ct, "run_stream", side_effect=fake_stream):
            _rc, _out, _result = ct.run_remote(
                ct.REMOTE_AGENT, "s",
                {"action": "bootstrap", "hf_token_file": ct.REMOTE_HF_TOKEN_FILE},
                Path("colab.exe"), echo=False)
        self.assertNotIn('"hf_token":', seen["source"])
        self.assertIn('"hf_token_file"', seen["source"])
        self.assertNotIn("hf_param_token_999", " ".join(seen["cmd"]))

    def test_run_stream_hides_prefixed_lines(self):
        out = io.StringIO()
        code = ("import sys; print('COLAT3_RESULT={\"secret\":1}'); "
                "print('visible'); sys.stdout.flush()")
        with contextlib.redirect_stdout(out):
            rc, captured = ct.run_stream([sys.executable, "-c", code], echo=True,
                                         hide_prefixes=("COLAT3_RESULT=",))
        self.assertEqual(rc, 0)
        self.assertNotIn("COLAT3_RESULT", out.getvalue())
        self.assertIn("visible", out.getvalue())
        self.assertIn("COLAT3_RESULT", captured)

    def test_studio_mask_log_redacts_api_keys(self):
        import studio
        text = studio.Studio.mask_log(
            "Bearer abc api_key=SECRET https://accounts.google.com/o/oauth2/auth?x=1",
            ["SECRET"])
        self.assertNotIn("SECRET", text)
        self.assertNotIn("accounts.google.com", text)


class TestCmdUpSecurityFlow(unittest.TestCase):
    def _setup_home(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        return tmp

    def _up_mocks(self, tmp, remote_side_effect, tunnel_side_effect=None):
        cfg = tmp / "opencode.jsonc"
        cfg.write_text(json.dumps({"providers": {}}), encoding="utf-8")
        args = ct.build_parser().parse_args([
            "up", "--session", "colab-bridge", "--opencode-config", str(cfg),
        ])
        return cfg, args

    def test_cloudflared_to_ssh_rotates_key_and_uses_private_tunnel(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "colab-bridge", "tunnel_mode": "cloudflared",
            "tunnel_url": "https://abc.trycloudflare.com/v1",
            "api_key": "old-public-key", "active": True,
        }), encoding="utf-8")
        cfg = tmp / "opencode.jsonc"
        cfg.write_text(json.dumps({"providers": {}}), encoding="utf-8")
        args = ct.build_parser().parse_args([
            "up", "--session", "colab-bridge", "--opencode-config", str(cfg),
            "--tunnel", "ssh", "--no-smoke", "--no-configure",
        ])
        fake = {
            "ok": True, "reused": False, "gpu_name": "NVIDIA A100", "vram_gib": 40.0,
            "driver": "1", "context": 32768, "output": 16384,
            "alias": "qwen4-35b-a3b-cyber", "served_model_id": "qwen4-35b-a3b-cyber",
            "port": 8090, "api_key": "new-private-key", "instance_id": "inst-new",
            "config_hash": "hash-new",
        }
        with mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(ct, "get_sessions", return_value={
                    "colab-bridge": {"hardware": "A100", "shape": "S", "variant": "GPU"}}), \
                mock.patch.object(ct, "run_remote", return_value=(0, "", fake)) as remote, \
                mock.patch.object(ct, "open_ssh_tunnel", return_value=("http://127.0.0.1:18080/v1", 4321)), \
                mock.patch.object(ct, "check_endpoint", return_value={
                    "ok": True, "health_status": 200, "models_status": 200,
                    "models": ["qwen4-35b-a3b-cyber"], "detail": ""}):
            ct.cmd_up(args)
        params = remote.call_args.args[2]
        self.assertTrue(params["rotate_key"])
        self.assertEqual(params["tunnel_mode"], "ssh")
        self.assertNotIn("api_key", params)
        disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
        self.assertEqual(disk["tunnel_mode"], "ssh")
        self.assertEqual(disk["api_key"], "new-private-key")

    def test_cloudflared_to_ssh_warns_if_public_tunnel_may_remain(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "colab-bridge", "tunnel_mode": "cloudflared",
            "tunnel_url": "https://abc.trycloudflare.com/v1", "active": True,
        }), encoding="utf-8")
        cfg = tmp / "opencode.jsonc"
        cfg.write_text(json.dumps({"providers": {}}), encoding="utf-8")
        args = ct.build_parser().parse_args([
            "up", "--session", "colab-bridge", "--opencode-config", str(cfg),
            "--no-smoke", "--no-configure",
        ])
        failure = {"ok": False,
                   "error": "No se pudo detener el servidor o el tunel remoto; se conserva el estado. "
                            "El tunel publico de cloudflared puede seguir activo."}
        with mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(ct, "get_sessions", return_value={
                    "colab-bridge": {"hardware": "A100", "shape": "S", "variant": "GPU"}}), \
                mock.patch.object(ct, "run_remote", return_value=(0, "", failure)) as remote:
            with self.assertRaisesRegex(ct.ToolError, "URL publica puede seguir viva"):
                ct.cmd_up(args)
        self.assertTrue(remote.call_args.args[2]["rotate_key"])

    def test_secure_bootstrap_failure_does_not_store_placeholder_keyring(self):
        tmp = self._setup_home()
        cfg, _args = self._up_mocks(tmp, None)
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "colab-bridge", "secure": True, "credential": "colab-bridge",
            "active": True,
        }), encoding="utf-8")
        args = ct.build_parser().parse_args([
            "up", "--session", "colab-bridge", "--opencode-config", str(cfg),
            "--secure", "--no-smoke", "--no-configure",
        ])
        vault = mock.Mock()
        vault.get_password.return_value = "old-secret"
        with mock.patch.dict(sys.modules, keyring=vault), \
                mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(ct, "get_sessions", return_value={
                    "colab-bridge": {"hardware": "A100", "shape": "S", "variant": "GPU"}}), \
                mock.patch.object(ct, "run_remote", return_value=(0, "", {"ok": False, "error": "fallo"})), \
                mock.patch.object(ct, "save_state", wraps=ct.save_state):
            with self.assertRaises(ct.ToolError):
                ct.cmd_up(args)
        vault.set_password.assert_not_called()
        vault.delete_password.assert_not_called()
        disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
        self.assertTrue(disk.get("secure"))
        self.assertNotIn("api_key", disk)
        self.assertEqual(disk.get("credential"), "colab-bridge")

    def test_expected_instance_is_sent_for_ssh_reuse(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "colab-bridge", "tunnel_mode": "ssh", "tunnel_pref": "ssh",
            "remote_instance_id": "inst-old", "remote_config_hash": "hash-old",
            "api_key": "old-key", "active": True,
        }), encoding="utf-8")
        cfg = tmp / "opencode.jsonc"
        cfg.write_text(json.dumps({"providers": {}}), encoding="utf-8")
        args = ct.build_parser().parse_args([
            "up", "--session", "colab-bridge", "--opencode-config", str(cfg),
            "--tunnel", "ssh", "--no-smoke", "--no-configure",
        ])
        fake = {
            "ok": True, "reused": True, "gpu_name": "NVIDIA A100", "vram_gib": 40.0,
            "driver": "1", "context": 32768, "output": 16384,
            "alias": "qwen4-35b-a3b-cyber", "served_model_id": "qwen4-35b-a3b-cyber",
            "port": 8090, "api_key": "old-key", "instance_id": "inst-old",
            "config_hash": "hash-old",
        }
        with mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(ct, "get_sessions", return_value={
                    "colab-bridge": {"hardware": "A100", "shape": "S", "variant": "GPU"}}), \
                mock.patch.object(ct, "run_remote", return_value=(0, "", fake)) as remote, \
                mock.patch.object(ct, "open_ssh_tunnel", return_value=("http://127.0.0.1:18080/v1", 4321)), \
                mock.patch.object(ct, "check_endpoint", return_value={
                    "ok": True, "health_status": 200, "models_status": 200,
                    "models": ["qwen4-35b-a3b-cyber"], "detail": ""}):
            ct.cmd_up(args)
        params = remote.call_args.args[2]
        self.assertEqual(params["_expected_instance_id"], "inst-old")
        self.assertFalse(params["rotate_key"])

    def test_switch_session_deletes_old_keyring_credential(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "old", "secure": True, "credential": "old",
            "tunnel_mode": "ssh", "active": True,
        }), encoding="utf-8")
        cfg = tmp / "opencode.jsonc"
        cfg.write_text(json.dumps({"providers": {}}), encoding="utf-8")
        args = ct.build_parser().parse_args([
            "up", "--session", "new", "--opencode-config", str(cfg),
            "--no-smoke", "--no-configure",
        ])
        vault = mock.Mock()
        vault.get_password.return_value = "old-key"
        fake = {
            "ok": True, "reused": False, "gpu_name": "NVIDIA A100", "vram_gib": 40.0,
            "driver": "1", "context": 32768, "output": 16384,
            "alias": "qwen4-35b-a3b-cyber", "served_model_id": "qwen4-35b-a3b-cyber",
            "port": 8090, "api_key": "new-key", "instance_id": "inst",
            "config_hash": "hash",
        }
        with mock.patch.dict(sys.modules, keyring=vault), \
                mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(ct, "get_sessions", return_value={
                    "new": {"hardware": "A100", "shape": "S", "variant": "GPU"}}), \
                mock.patch.object(ct, "run_remote", return_value=(0, "", fake)), \
                mock.patch.object(ct, "open_ssh_tunnel", return_value=("http://127.0.0.1:18080/v1", 4321)), \
                mock.patch.object(ct, "check_endpoint", return_value={
                    "ok": True, "health_status": 200, "models_status": 200,
                    "models": ["qwen4-35b-a3b-cyber"], "detail": ""}):
            ct.cmd_up(args)
        vault.delete_password.assert_any_call("Colab Bridge", "old")
        disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
        self.assertEqual(disk["session"], "new")
        self.assertNotIn("credential", disk)
        self.assertEqual(disk["api_key"], "new-key")

    def test_ssh_identity_is_checked_before_reserving_gpu(self):
        tmp = self._setup_home()
        cfg, args = self._up_mocks(tmp, None)
        with mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "ensure_ssh_identity", side_effect=ct.ToolError("clave mala")), \
                mock.patch.object(ct, "get_sessions") as sessions, \
                mock.patch.object(ct, "grab_gpu") as grab:
            with self.assertRaisesRegex(ct.ToolError, "clave mala"):
                ct.cmd_up(args)
        sessions.assert_not_called()
        grab.assert_not_called()

    def test_auto_tunnel_does_not_fall_back_to_cloudflared(self):
        tmp = self._setup_home()
        cfg, args = self._up_mocks(tmp, None)
        fake = {
            "ok": True, "reused": False, "gpu_name": "NVIDIA A100", "vram_gib": 40.0,
            "driver": "1", "context": 32768, "output": 16384,
            "alias": "qwen4-35b-a3b-cyber", "served_model_id": "qwen4-35b-a3b-cyber",
            "port": 8090, "api_key": "remote-key", "instance_id": "inst",
            "config_hash": "hash",
        }
        with mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(ct, "get_sessions", return_value={
                    "colab-bridge": {"hardware": "A100", "shape": "S", "variant": "GPU"}}), \
                mock.patch.object(ct, "run_remote", return_value=(0, "", fake)) as remote, \
                mock.patch.object(ct, "open_ssh_tunnel", side_effect=ct.ToolError("ssh down")):
            with self.assertRaisesRegex(ct.ToolError, "cloudflared"):
                ct.cmd_up(args)
        self.assertEqual(remote.call_count, 1)
        params = remote.call_args.args[2]
        self.assertEqual(params["action"], "bootstrap")
        self.assertNotIn("api_key", params)
        self.assertFalse(params["rotate_key"])

    def test_cloudflared_is_explicit_rotates_key_and_binds_instance(self):
        tmp = self._setup_home()
        cfg = tmp / "opencode.jsonc"
        cfg.write_text(json.dumps({"providers": {}}), encoding="utf-8")
        args = ct.build_parser().parse_args([
            "up", "--session", "colab-bridge", "--opencode-config", str(cfg),
            "--tunnel", "cloudflared",
        ])
        fake = {
            "ok": True, "reused": False, "gpu_name": "NVIDIA A100", "vram_gib": 40.0,
            "driver": "1", "context": 32768, "output": 16384,
            "alias": "qwen4-35b-a3b-cyber", "served_model_id": "qwen4-35b-a3b-cyber",
            "port": 8090, "api_key": "remote-key", "instance_id": "inst-1",
            "config_hash": "hash-1",
        }
        cloud = {"ok": True, "tunnel_url": "https://abc.trycloudflare.com",
                 "instance_id": "inst-2", "config_hash": "hash-1"}
        with mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "get_sessions", return_value={
                    "colab-bridge": {"hardware": "A100", "shape": "S", "variant": "GPU"}}), \
                mock.patch.object(ct, "run_remote", side_effect=[(0, "", fake), (0, "", cloud)]) as remote, \
                mock.patch.object(ct, "wait_endpoint") as wait:
            with self.assertRaisesRegex(ct.ToolError, "instancia esperada"):
                ct.cmd_up(args)
        wait.assert_not_called()
        self.assertEqual(remote.call_count, 2)
        first, second = remote.call_args_list[0].args[2], remote.call_args_list[1].args[2]
        self.assertNotIn("api_key", first)
        self.assertTrue(first["rotate_key"])
        self.assertEqual(second["action"], "cloudflared")
        self.assertEqual(second["_expected_instance_id"], "inst-1")
        self.assertEqual(second["_expected_config_hash"], "hash-1")

    def test_up_no_secure_clears_sticky_secure_flag(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "colab-bridge", "secure": True, "credential": "colab-bridge",
            "repo": ct.DEFAULT_REPO, "quant": ct.DEFAULT_QUANT, "gpu": "A100",
            "tunnel_mode": "ssh", "tunnel_pref": "ssh",
        }), encoding="utf-8")
        cfg = tmp / "opencode.jsonc"
        cfg.write_text(json.dumps({"providers": {}}), encoding="utf-8")
        args = ct.build_parser().parse_args([
            "up", "--session", "colab-bridge", "--opencode-config", str(cfg),
            "--no-secure", "--no-smoke", "--no-configure",
        ])
        vault = mock.Mock()
        vault.get_password.side_effect = RuntimeError("locked")
        fake = {
            "ok": True, "reused": False, "gpu_name": "NVIDIA A100", "vram_gib": 40.0,
            "driver": "1", "context": 32768, "output": 16384,
            "alias": "qwen4-35b-a3b-cyber", "served_model_id": "qwen4-35b-a3b-cyber",
            "port": 8090, "api_key": "remote-key", "instance_id": "inst",
            "config_hash": "hash",
        }
        with mock.patch.dict(sys.modules, keyring=vault), \
                mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(ct, "get_sessions", return_value={
                    "colab-bridge": {"hardware": "A100", "shape": "S", "variant": "GPU"}}), \
                mock.patch.object(ct, "run_remote", return_value=(0, "", fake)), \
                mock.patch.object(ct, "open_ssh_tunnel", return_value=("http://127.0.0.1:18080/v1", 4321)), \
                mock.patch.object(ct, "check_endpoint", return_value={
                    "ok": True, "health_status": 200, "models_status": 200,
                    "models": ["qwen4-35b-a3b-cyber"], "detail": ""}):
            ct.cmd_up(args)
        disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
        self.assertFalse(disk.get("secure"))
        self.assertEqual(disk["api_key"], "remote-key")
        self.assertNotIn("credential", disk)
        vault.delete_password.assert_called_once_with("Colab Bridge", "colab-bridge")


if __name__ == "__main__":
    unittest.main(verbosity=2)
