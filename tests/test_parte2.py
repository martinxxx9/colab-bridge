"""Pruebas offline de la parte 2: sesion, GPU, descargas y runtime."""

import importlib.util
import hashlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import colab_t3 as ct  # noqa: E402

HAS_QT = find_spec("PySide6") is not None
if HAS_QT:
    import studio  # noqa: E402
    REAL_STUDIO_BACKGROUND = studio.Studio.background


def load_agent_module():
    spec = importlib.util.spec_from_file_location("colab_t3_agent_parte2", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestCatalog(unittest.TestCase):
    def test_404_rows_are_fixed_with_shards(self):
        rows = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8-sig"))
        by_repo = {row[1]: row for row in rows}
        for repo in ("ggml-org/Qwen4-35B-A3B-GGUF", "ggml-org/Qwen3.8-Flash-Next-GGUF"):
            self.assertIn(repo, by_repo)
            shards = by_repo[repo][8]
            self.assertIn(",", shards)
            for shard in shards.split(","):
                self.assertTrue(shard.strip().endswith(".gguf"))
        self.assertEqual(len(rows), 11)

    @unittest.skipUnless(HAS_QT, "PySide6 no instalado")
    def test_head_check_reports_missing_rows(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rows = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8-sig"))
        path = tmp / "catalog.json"
        path.write_text(json.dumps(rows), encoding="utf-8")
        seen = []
        def head(url):
            seen.append(url)
            if "Qwen4-35B-A3B-uncensored-IQ4_XS" in url:
                return 404
            return 200
        missing = studio.catalog_missing_files(path, head=head)
        self.assertEqual(len(missing), 1)
        self.assertIn("Qwen4-35B-A3B-uncensored-IQ4_XS", missing[0][1])
        self.assertTrue(any("ggml-org" not in url for url in seen))

    @unittest.skipUnless(HAS_QT, "PySide6 no instalado")
    def test_head_splits_shard_lists_by_comma(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        row = ["Sharded", "org/sharded-GGUF", "General", 1.0, 2.0, 48, 4096,
               "mm1.gguf, mm2.gguf", "shard1.gguf, shard2.gguf", "Q4_K_M"]
        path = tmp / "catalog.json"
        path.write_text(json.dumps([row]), encoding="utf-8")
        seen = []
        def all_ok(url):
            seen.append(url)
            return 200
        report = studio.catalog_head_check(path, head=all_ok)
        self.assertEqual(report["missing"], [])
        self.assertEqual(report["unverified"], [])
        self.assertEqual(len(seen), 4)
        self.assertTrue(all("," not in url.rsplit("/", 1)[-1] for url in seen))
        self.assertTrue(any(url.endswith("/shard1.gguf") for url in seen))
        self.assertTrue(any(url.endswith("/shard2.gguf") for url in seen))
        def one_missing(url):
            return 404 if url.endswith("/shard2.gguf") else 200
        report = studio.catalog_head_check(path, head=one_missing)
        self.assertEqual(len(report["missing"]), 1)
        self.assertEqual(report["missing"][0][1], "shard2.gguf")
        self.assertEqual(report["unverified"], [])

    @unittest.skipUnless(HAS_QT, "PySide6 no instalado")
    def test_head_auth_or_network_errors_are_unverified_not_missing(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rows = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8-sig"))
        path = tmp / "catalog.json"
        path.write_text(json.dumps(rows), encoding="utf-8")
        def head(url):
            if "Llama" in url:
                return 403
            return None
        report = studio.catalog_head_check(path, head=head)
        self.assertEqual(report["missing"], [])
        self.assertTrue(report["unverified"])
        self.assertTrue(report["checked"])
        # Si la copia sincronizada no existe, se comprueba la incluida en la app.
        fallback = studio.catalog_head_check(tmp / "missing.json", head=lambda url: 200)
        self.assertTrue(fallback["checked"])
        self.assertTrue(fallback["source"].endswith("catalog.json"))
        self.assertEqual(fallback["missing"], [])


class TestWatchdogsLocal(unittest.TestCase):
    def test_run_stream_wall_timeout(self):
        started = time.monotonic()
        rc, out = ct.run_stream(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            echo=False, timeout=0.4)
        self.assertEqual(rc, 124)
        self.assertLess(time.monotonic() - started, 5)

    @unittest.skipUnless(HAS_QT, "PySide6 no instalado")
    def test_catalog_head_follows_redirect_and_quotes_utf8_path(self):
        import socket
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(4)
        server.settimeout(0.5)
        port = server.getsockname()[1]
        stop = threading.Event()
        seen = []

        def serve():
            while not stop.is_set():
                try:
                    conn, _ = server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                try:
                    data = conn.recv(4096)
                    line = data.split(b"\r\n", 1)[0].decode("latin-1", "replace")
                    seen.append(line)
                    path = line.split()[1] if len(line.split()) > 1 else ""
                    if path.startswith("/start/"):
                        conn.sendall(b"HTTP/1.1 302 Found\r\nLocation: /final/caf%C3%A9.gguf\r\n"
                                     b"Connection: close\r\n\r\n")
                    else:
                        conn.sendall(b"HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n")
                except OSError:
                    pass
                finally:
                    conn.close()

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        try:
            status = studio._catalog_head_status(
                f"http://127.0.0.1:{port}/start/archivo ñ.gguf", timeout=2)
        finally:
            stop.set()
            server.close()
        self.assertEqual(status, 404)
        self.assertTrue(any("/start/archivo%20%C3%B1.gguf" in line for line in seen), seen)
        self.assertTrue(any("/final/caf%C3%A9.gguf" in line for line in seen), seen)
        self.assertFalse(studio._head_redirect_allowed(
            "https://huggingface.co/x", "http://cdn-lfs.huggingface.co/x"))
        self.assertTrue(studio._head_redirect_allowed(
            "https://huggingface.co/x", "https://cdn-lfs.huggingface.co/x"))

    @unittest.skipUnless(HAS_QT, "PySide6 no instalado")
    def test_catalog_head_total_deadline_stops_slowloris(self):
        import socket
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        stop = threading.Event()

        def slow():
            try:
                conn, _ = server.accept()
            except OSError:
                return
            try:
                conn.recv(4096)
                conn.sendall(b"HTTP/1.1 200 OK\r\n")
                while not stop.is_set():
                    conn.sendall(b"X-Slow: 1\r\n")
                    time.sleep(0.05)
            except OSError:
                pass
            finally:
                conn.close()

        thread = threading.Thread(target=slow, daemon=True)
        thread.start()
        started = time.monotonic()
        try:
            status = studio._catalog_head_status(
                f"http://127.0.0.1:{port}/catalog.json", timeout=0.3)
        finally:
            stop.set()
            server.close()
        elapsed = time.monotonic() - started
        self.assertIsNone(status)
        self.assertLess(elapsed, 2.0)

    def test_run_stream_idle_timeout(self):
        started = time.monotonic()
        rc, _ = ct.run_stream(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            echo=False, timeout=None, idle_timeout=0.4)
        self.assertEqual(rc, 124)
        self.assertLess(time.monotonic() - started, 5)

    def test_run_stream_allows_interactive_oauth_past_timeout(self):
        code = ("import time; print('Enter the authorization code:', flush=True); time.sleep(1.0)")
        started = time.monotonic()
        rc, _ = ct.run_stream([sys.executable, "-c", code], echo=False, timeout=0.3)
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(time.monotonic() - started, 0.8)

    def test_run_stream_interactive_window_is_finite(self):
        code = ("import time; print('Enter the authorization code:', flush=True); time.sleep(10)")
        started = time.monotonic()
        with mock.patch.object(ct, "OAUTH_WINDOW", 0.4):
            rc, _ = ct.run_stream([sys.executable, "-c", code], echo=False, timeout=0.2)
        self.assertEqual(rc, 124)
        self.assertLess(time.monotonic() - started, 3)

    def test_pid_alive_posix_treats_zombie_as_dead(self):
        with mock.patch.object(ct.os, "name", "posix"), \
                mock.patch.object(ct.os, "kill", return_value=None, create=True), \
                mock.patch.object(ct.Path, "exists", return_value=True), \
                mock.patch.object(ct.Path, "read_text", return_value="123 (cmd) Z 1 2 3"):
            self.assertFalse(ct.pid_alive(123))

    def test_run_capture_kills_descendants_on_timeout(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        marker = tmp / "grandchild.txt"
        child_code = ("import time, pathlib; time.sleep(2.0); "
                      f"pathlib.Path({str(marker)!r}).write_text('alive')")
        parent_code = ("import subprocess, sys, time; "
                       f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); time.sleep(10)")
        with self.assertRaises(subprocess.TimeoutExpired):
            ct.run_capture([sys.executable, "-c", parent_code], timeout=0.8)
        time.sleep(2.6)
        self.assertFalse(marker.exists())

    def test_run_remote_uses_idle_watchdog_for_bootstrap(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp)})
        env.start(); self.addCleanup(env.stop)
        agent_path = tmp / "agent.py"
        agent_path.write_text("print('ok')\n", encoding="utf-8")
        with mock.patch.object(ct, "run_stream", return_value=(0, "")) as run:
            ct.run_remote(agent_path, "s", {"action": "bootstrap"}, Path("colab"), timeout=0)
        self.assertEqual(run.call_args.kwargs["idle_timeout"], ct.BOOTSTRAP_IDLE_TIMEOUT)
        self.assertIsNone(run.call_args.kwargs["timeout"])
        with mock.patch.object(ct, "run_stream", return_value=(0, "")) as run:
            ct.run_remote(agent_path, "s", {"action": "status"}, Path("colab"), timeout=120)
        self.assertEqual(run.call_args.kwargs["timeout"], 120 + ct.LOCAL_TIMEOUT_GRACE)

    def test_sessions_stop_and_drive_are_bounded(self):
        with mock.patch.object(ct, "run_stream", return_value=(0, "")) as run:
            ct.get_sessions(Path("colab"))
        self.assertEqual(run.call_args.kwargs["timeout"], ct.SESSION_TIMEOUT)

    def test_run_stream_output_is_bounded(self):
        with mock.patch.object(ct, "STREAM_OUTPUT_LIMIT", 200):
            rc, out = ct.run_stream(
                [sys.executable, "-c", "print('a' * 1000 + 'END')"],
                echo=False)
        self.assertEqual(rc, 0)
        self.assertLessEqual(len(out), 200)
        self.assertTrue(out.rstrip().endswith("END"))

    def test_kill_tree_posix_non_leader_kills_descendants(self):
        calls = []
        with mock.patch.object(ct.os, "name", "posix"), \
                mock.patch.object(ct.os, "getpgid", return_value=99999, create=True), \
                mock.patch.object(ct, "_descendant_pids", return_value={456}), \
                mock.patch.object(ct, "pid_alive", return_value=False), \
                mock.patch.object(ct.os, "kill", side_effect=lambda p, s: calls.append((p, s)), create=True), \
                mock.patch.object(ct.os, "killpg", side_effect=AssertionError("grupo ajeno"), create=True):
            ct.kill_process_tree(123)
        self.assertIn((456, ct.signal.SIGTERM), calls)
        self.assertIn((123, ct.signal.SIGTERM), calls)


class TestDownloadWatchdog(unittest.TestCase):
    def test_stall_kills_download_subprocess_for_real(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pid_file = tmp / "worker.pid"
        marker = tmp / "finished.txt"
        worker = (
            "import os, time, pathlib\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
            "time.sleep(1.5)\n"
            f"pathlib.Path({str(marker)!r}).write_text('still-running')\n"
        )
        with mock.patch.object(agent, "HF_STALL_TIMEOUT", 0.3), \
                mock.patch.object(agent, "HF_DOWNLOAD_DEADLINE", 10.0):
            started = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "estancada"):
                agent._run_hf_download_worker(
                    "modelo", {"mode": "snapshot"}, lambda: 100,
                    interval=0.05, worker_code=worker)
            self.assertLess(time.monotonic() - started, 3)
        self.assertTrue(pid_file.exists())
        time.sleep(1.7)
        self.assertFalse(marker.exists(), "el subproceso de descarga siguio vivo tras el stall")

    def test_deadline_kills_even_with_progress(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        progress_file = tmp / "progress.bin"
        marker = tmp / "finished.txt"
        worker = (
            "import time, pathlib\n"
            f"p = pathlib.Path({str(progress_file)!r})\n"
            "for _ in range(200):\n"
            "    with p.open('ab') as f: f.write(b'x' * 1024)\n"
            "    time.sleep(0.05)\n"
            f"pathlib.Path({str(marker)!r}).write_text('still-running')\n"
        )
        def bytes_fn():
            return progress_file.stat().st_size if progress_file.exists() else 0
        with mock.patch.object(agent, "HF_STALL_TIMEOUT", 10.0), \
                mock.patch.object(agent, "HF_DOWNLOAD_DEADLINE", 0.35):
            started = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "plazo maximo"):
                agent._run_hf_download_worker(
                    "modelo", {"mode": "snapshot"}, bytes_fn,
                    interval=0.05, worker_code=worker)
            self.assertLess(time.monotonic() - started, 3)
        size_after = progress_file.stat().st_size
        time.sleep(0.4)
        self.assertEqual(progress_file.stat().st_size, size_after)
        self.assertFalse(marker.exists())

    def test_worker_stdout_is_drained_without_blocking(self):
        agent = load_agent_module()
        worker = "import sys; sys.stdout.write('x' * 200000); sys.stdout.flush()\n"
        with mock.patch.object(agent, "HF_STALL_TIMEOUT", 2.0), \
                mock.patch.object(agent, "HF_DOWNLOAD_DEADLINE", 5.0):
            started = time.monotonic()
            out = agent._run_hf_download_worker(
                "modelo", {"mode": "snapshot"}, lambda: 100,
                interval=0.05, worker_code=worker)
            self.assertLess(time.monotonic() - started, 2.0)
        self.assertLessEqual(len(out), 32768)
        self.assertTrue(out.endswith("x"))

    def test_safetensors_stall_propagates_to_ensure_safetensors(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.MODELS = tmp
        agent.WORK = tmp / "work"
        hub = types.ModuleType("huggingface_hub")
        agent.ensure_hf_hub = lambda: hub
        worker = "import time; time.sleep(1.0)\n"
        with mock.patch.object(agent, "HF_DOWNLOAD_WORKER", worker), \
                mock.patch.object(agent, "HF_STALL_TIMEOUT", 0.25), \
                mock.patch.object(agent, "HF_DOWNLOAD_DEADLINE", 10.0):
            with self.assertRaisesRegex(RuntimeError, "estancada"):
                agent.ensure_safetensors("org/model", ["a.safetensors"], 0)


class TestSecureRotation(unittest.TestCase):
    def _run_up(self, args, previous, sessions, run_remote, save_state=None):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = tmp / "opencode.jsonc"
        cfg.write_text("{}", encoding="utf-8")
        argv = ["up", "--opencode-config", str(cfg), "--no-configure", "--tunnel", "ssh"] + args
        parsed = ct.build_parser().parse_args(argv)
        patches = [
            mock.patch.object(ct, "load_state", return_value=previous),
            mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")),
            mock.patch.object(ct, "get_sessions", side_effect=sessions),
            mock.patch.object(ct, "grab_gpu", return_value="A100"),
            mock.patch.object(ct, "ensure_ssh_identity", return_value=Path("key")),
            mock.patch.object(ct, "check_keyring"),
            mock.patch.object(ct, "port_in_use", return_value=False),
            mock.patch.object(ct, "run_remote", side_effect=run_remote),
            mock.patch.object(ct, "open_ssh_tunnel", return_value=("http://127.0.0.1:18080/v1", 4321)),
            mock.patch.object(ct, "check_endpoint", return_value={"ok": True, "health_status": 200, "models_status": 200, "models": ["alias"], "detail": ""}),
            mock.patch.object(ct, "smoke_chat", return_value=(True, "0.2s")),
            mock.patch.object(ct, "reload_opencode_service"),
            mock.patch.object(ct, "verify_opencode_model", return_value=True),
        ]
        if save_state is not None:
            patches.append(mock.patch.object(ct, "save_state", save_state))
        else:
            env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
            env.start(); self.addCleanup(env.stop)
        self.last_tmp = tmp
        for p in patches:
            p.start(); self.addCleanup(p.stop)
        return parsed

    def _ok_result(self, api_key="alias-key"):
        return (0, "", {"ok": True, "reused": False, "gpu_name": "A100", "vram_gib": 40.0,
                        "driver": "1", "context": 32768, "output": 16384,
                        "alias": "alias", "served_model_id": "alias",
                        "api_key": api_key, "instance_id": "inst-1",
                        "config_hash": "hash-1"})

    def test_existing_vm_secure_reuses_key(self):
        prev = {"session": ct.DEFAULT_SESSION, "api_key": "old-key", "active": True,
                "secure": True, "tunnel_mode": "ssh", "tunnel_pref": "ssh"}
        args = self._run_up(["--secure"], prev, [{ct.DEFAULT_SESSION: {"hardware": "A100"}}],
                            [self._ok_result("old-key")], save_state=mock.Mock())
        remote = ct.run_remote
        rc = ct.cmd_up(args)
        self.assertEqual(rc, 0)
        params = remote.call_args.args[2]
        self.assertFalse(params["rotate_key"])
        self.assertNotIn("api_key", params)
        save = ct.save_state
        provisional_calls = [call for call in save.call_args_list
                             if call.args[0].get("secure")
                             and call.kwargs.get("persist_secret") is not False]
        self.assertTrue(provisional_calls)
        self.assertNotIn("api_key", provisional_calls[0].args[0])
        self.assertEqual(save.call_args_list[-1].args[0]["api_key"], "old-key")

    def test_new_vm_secure_rotates_key_after_bootstrap(self):
        prev = {"session": ct.DEFAULT_SESSION, "api_key": "old-key", "active": False,
                "secure": True, "tunnel_mode": "ssh", "tunnel_pref": "ssh"}
        args = self._run_up(
            ["--secure", "--needs-hf-token"], prev,
            [{}, {ct.DEFAULT_SESSION: {"hardware": "A100"}}],
            [self._ok_result("new-key")], save_state=mock.Mock())
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_pc_token_123"}), \
                mock.patch.object(ct, "_upload_hf_token") as upload:
            ct.cmd_up(args)
        upload.assert_called_once_with(Path("colab.exe"), ct.DEFAULT_SESSION,
                                       "hf_pc_token_123")
        params = ct.run_remote.call_args.args[2]
        self.assertTrue(params["rotate_key"])
        self.assertNotIn("api_key", params)
        self.assertNotIn("hf_token", params)
        self.assertEqual(params["hf_token_file"], ct.REMOTE_HF_TOKEN_FILE)
        save = ct.save_state
        self.assertNotIn("api_key", save.call_args_list[0].args[0])
        self.assertEqual(save.call_args_list[-1].args[0]["api_key"], "new-key")
        self.assertNotIn("hf_pc_token_123", json.dumps([c.args[0] for c in save.call_args_list]))

    def test_needs_hf_token_without_token_blocks_before_reserving(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {
            "COLAB_T3_HOME": str(tmp / "state"),
            "HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""})
        env.start()
        self.addCleanup(env.stop)
        cfg = tmp / "opencode.jsonc"
        cfg.write_text("{}", encoding="utf-8")
        args = ct.build_parser().parse_args([
            "up", "--needs-hf-token", "--opencode-config", str(cfg), "--no-configure"])
        with mock.patch.object(ct, "load_state", return_value={}), \
                mock.patch.object(ct, "ensure_colab_cli",
                                  side_effect=AssertionError("no debe reservar")), \
                mock.patch.object(ct, "grab_gpu") as grab:
            with self.assertRaises(ct.ToolError) as caught:
                ct.cmd_up(args)
        self.assertIn("HF_TOKEN", str(caught.exception))
        grab.assert_not_called()

    def test_upload_hf_token_uses_private_temp_file_and_cleans_it(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state"),
                                           "HF_TOKEN": "hf_env_should_not_pass"})
        env.start()
        self.addCleanup(env.stop)
        captured = {}

        def fake_capture(cmd, **kwargs):
            captured["cmd"] = [str(c) for c in cmd]
            local = Path(captured["cmd"][captured["cmd"].index("upload") + 3])
            captured["local"] = local
            captured["content"] = local.read_text(encoding="utf-8")
            captured["env"] = kwargs.get("env") or {}
            return mock.Mock(returncode=0)

        with mock.patch.object(ct, "run_capture", side_effect=fake_capture), \
                mock.patch.object(ct, "_secure_remote_hf_token", return_value=True):
            remote_path = ct._upload_hf_token(
                Path("colab.exe"), "sess", "hf_upload_secret_123")
        self.assertEqual(captured["content"], "hf_upload_secret_123\n")
        self.assertRegex(remote_path,
                         r"^/content/\.colab-t3-hf-token\.[0-9a-f]{32}$")
        self.assertEqual(captured["cmd"][-1], remote_path)
        self.assertNotEqual(remote_path, ct.REMOTE_HF_TOKEN_UPLOAD)
        self.assertNotIn("hf_upload_secret_123", " ".join(captured["cmd"]))
        self.assertNotIn("HF_TOKEN", captured["env"])
        self.assertFalse(captured["local"].exists())

    def test_failed_bootstrap_does_not_overwrite_keyring(self):
        vault = mock.Mock()
        vault.get_password.return_value = None
        with mock.patch.dict(sys.modules, {"keyring": vault}):
            args = self._run_up(
                ["--secure"], {},
                [{}, {ct.DEFAULT_SESSION: {"hardware": "A100"}}],
                [(1, "", {"ok": False, "error": "bootstrap fallo"})])
            with self.assertRaises(ct.ToolError):
                ct.cmd_up(args)
        vault.set_password.assert_not_called()
        state_file = self.last_tmp / "state" / "state.json"
        disk = json.loads(state_file.read_text(encoding="utf-8"))
        self.assertFalse(disk["active"])
        self.assertIsNone(disk.get("tunnel_url"))
        self.assertNotIn("api_key", disk)


class TestRemoteCaches(unittest.TestCase):
    def test_cloudflared_download_is_temporary_validated_and_atomic(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.CLOUDFLARED_BIN = tmp / "cloudflared"
        payload = b"\x7fELF" + b"x" * (1024 * 1024)
        expected_sha = hashlib.sha256(payload).hexdigest()
        def fake_run(cmd, **kwargs):
            if cmd[0] == "curl":
                out = Path(cmd[cmd.index("-o") + 1])
                out.write_bytes(payload)
                return subprocess.CompletedProcess(cmd, 0, "", None)
            return subprocess.CompletedProcess(cmd, 0, "cloudflared version test\n", None)
        with mock.patch.object(agent, "CLOUDFLARED_SHA256", expected_sha), \
                mock.patch.object(agent, "run", side_effect=fake_run):
            agent.ensure_cloudflared_bin()
            self.assertTrue(agent._cloudflared_valid(agent.CLOUDFLARED_BIN))
        self.assertEqual(list(p.name for p in tmp.iterdir()), ["cloudflared"])

    def test_cloudflared_truncated_binary_is_rejected(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.CLOUDFLARED_BIN = tmp / "cloudflared"
        payload = b"\x7fELF" + b"y" * (1024 * 1024)
        expected_sha = hashlib.sha256(payload).hexdigest()
        def failing_version(cmd, **kwargs):
            if cmd[0] == "curl":
                out = Path(cmd[cmd.index("-o") + 1])
                out.write_bytes(payload)
                return subprocess.CompletedProcess(cmd, 0, "", None)
            return subprocess.CompletedProcess(cmd, 126, "Exec format error", None)
        with mock.patch.object(agent, "CLOUDFLARED_SHA256", expected_sha), \
                mock.patch.object(agent, "run", side_effect=failing_version):
            with self.assertRaisesRegex(RuntimeError, "binario valido"):
                agent.ensure_cloudflared_bin()
        self.assertFalse(agent.CLOUDFLARED_BIN.exists())

    def test_cloudflared_interrupted_download_leaves_no_final(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.CLOUDFLARED_BIN = tmp / "cloudflared"
        def fake_run(cmd, **kwargs):
            out = Path(cmd[cmd.index("-o") + 1])
            out.write_bytes(b"partial")
            raise RuntimeError("curl cortado")
        with mock.patch.object(agent, "run", side_effect=fake_run):
            with self.assertRaises(RuntimeError):
                agent.ensure_cloudflared_bin()
        self.assertFalse(agent.CLOUDFLARED_BIN.exists())
        self.assertEqual(list(tmp.iterdir()), [])

    def _fake_vllm_bin(self, tmp):
        bin_file = tmp / "vllm"
        bin_file.write_bytes(b"fake-bin")
        return bin_file

    def test_vllm_reuse_requires_version_check(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        bin_file = self._fake_vllm_bin(tmp)
        marker = tmp / ".backend-vllm.json"
        marker.write_text(json.dumps({
            "backend": "vllm", "version_output": "0.9", "vllm_version": agent.VLLM_VERSION,
            "vllm_bin_sha256": "hash", "vllm_package_sha256": "pkg-hash",
            "wheel_commit": ""}), encoding="utf-8")
        def fake_run(cmd, **kwargs):
            raise AssertionError("no debe reinstalar")
        with mock.patch.object(agent.shutil, "which", return_value=str(bin_file)), \
                mock.patch.object(agent, "sha256_file", return_value="hash"), \
                mock.patch.object(agent, "_vllm_content_digest", return_value="pkg-hash"), \
                mock.patch.object(agent, "run", side_effect=fake_run), \
                mock.patch.object(agent, "_vllm_version_status", return_value=("ok", "0.9")) as version:
            agent.ensure_vllm("vllm")
        version.assert_called_once_with(timeout=30)
        with mock.patch.object(agent.shutil, "which", return_value=str(bin_file)), \
                mock.patch.object(agent, "_vllm_version_status", return_value=("error", "")):
            self.assertFalse(agent._vllm_works())

    def test_vllm_package_tamper_forces_reinstall(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        bin_file = self._fake_vllm_bin(tmp)
        package_dir = tmp / "site" / "vllm"
        package_dir.mkdir(parents=True)
        (package_dir / "__init__.py").write_text("v1", encoding="utf-8")
        marker = tmp / ".backend-vllm.json"
        marker.write_text(json.dumps({
            "backend": "vllm", "version_output": "0.9", "vllm_version": agent.VLLM_VERSION,
            "vllm_bin_sha256": "hash",
            "vllm_package_sha256": agent.VLLM_VERSION, "wheel_commit": ""}), encoding="utf-8")
        calls = []
        def fake_run(cmd, **kwargs):
            calls.append([str(c) for c in cmd])
            return subprocess.CompletedProcess(cmd, 0, "", None)
        with mock.patch.object(agent, "_vllm_package_roots", return_value=[package_dir]), \
                mock.patch.object(agent.shutil, "which", return_value=str(bin_file)), \
                mock.patch.object(agent, "sha256_file", return_value="hash"), \
                mock.patch.object(agent, "run", side_effect=fake_run), \
                mock.patch.object(agent, "_vllm_version_status",
                                  side_effect=[("ok", "0.9"), ("ok", "0.9")]):
            # Contenido correcto y version ok: reutiliza sin reinstalar.
            marker.write_text(json.dumps({
                "backend": "vllm", "version_output": "0.9", "vllm_version": agent.VLLM_VERSION,
                "vllm_bin_sha256": "hash",
                "vllm_package_sha256": agent._vllm_content_digest(), "wheel_commit": ""}),
                encoding="utf-8")
            agent.ensure_vllm("vllm")
            self.assertEqual(calls, [])
            # Manipular el paquete invalida el marker y reinstala.
            (package_dir / "__init__.py").write_text("tampered", encoding="utf-8")
            agent.ensure_vllm("vllm")
        self.assertTrue(any("vllm==0.35.0" in cmd for cmd in calls), calls)

    def test_vllm_version_timeout_repairs_installation(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        bin_file = self._fake_vllm_bin(tmp)
        (tmp / ".backend-vllm.json").write_text(json.dumps({
            "backend": "vllm", "vllm_version": agent.VLLM_VERSION,
            "vllm_bin_sha256": "hash", "vllm_package_sha256": "pkg-hash"}),
            encoding="utf-8")
        calls = []
        def fake_run(cmd, **kwargs):
            calls.append([str(c) for c in cmd])
            return subprocess.CompletedProcess(cmd, 0, "", None)
        with mock.patch.object(agent.shutil, "which", return_value=str(bin_file)), \
                mock.patch.object(agent, "sha256_file", return_value="hash"), \
                mock.patch.object(agent, "_vllm_content_digest", return_value="pkg-hash"), \
                mock.patch.object(agent, "run", side_effect=fake_run), \
                mock.patch.object(agent, "_vllm_version_status",
                                  side_effect=[("timeout", ""), ("ok", "0.35")]):
            agent.ensure_vllm("vllm")
        self.assertTrue(any("vllm==0.35.0" in cmd for cmd in calls), calls)

    def test_vllm_other_backend_marker_cleared(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        bin_file = self._fake_vllm_bin(tmp)
        fork_marker = tmp / ".backend-vllm-mistral-fork.json"
        fork_marker.write_text(json.dumps({"backend": "vllm-mistral-fork", "version_output": "fork"}), encoding="utf-8")
        vanilla_marker = tmp / ".backend-vllm.json"
        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, "", None)
        with mock.patch.object(agent.shutil, "which", return_value=str(bin_file)), \
                mock.patch.object(agent, "sha256_file", return_value="hash"), \
                mock.patch.object(agent, "run", side_effect=fake_run), \
                mock.patch.object(agent, "_vllm_version_status", return_value=("ok", "vanilla 1.0")):
            agent.ensure_vllm("vllm")
        # Cada backend tiene su propio venv aislado: el marker del otro se conserva.
        self.assertTrue(fork_marker.exists())
        written = json.loads(vanilla_marker.read_text(encoding="utf-8"))
        self.assertEqual(written["backend"], "vllm")
        self.assertEqual(written["version_output"], "vanilla 1.0")

    def test_vllm_version_error_repairs_installation(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        bin_file = self._fake_vllm_bin(tmp)
        marker = tmp / ".backend-vllm.json"
        marker.write_text(json.dumps({
            "backend": "vllm", "vllm_version": agent.VLLM_VERSION,
            "vllm_bin_sha256": "hash", "vllm_package_sha256": "pkg-hash"}),
            encoding="utf-8")
        calls = []
        def fake_run(cmd, **kwargs):
            calls.append([str(c) for c in cmd])
            return subprocess.CompletedProcess(cmd, 0, "", None)
        with mock.patch.object(agent.shutil, "which", return_value=str(bin_file)), \
                mock.patch.object(agent, "sha256_file", return_value="hash"), \
                mock.patch.object(agent, "_vllm_content_digest", return_value="pkg-hash"), \
                mock.patch.object(agent, "run", side_effect=fake_run), \
                mock.patch.object(agent, "_vllm_version_status",
                                  side_effect=[("error", ""), ("ok", "0.35")]):
            agent.ensure_vllm("vllm")
        self.assertTrue(any("vllm==0.35.0" in cmd for cmd in calls), calls)

    def test_progress_bytes_only_destination_and_known_incomplete(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        models = tmp / "models"
        models.mkdir()
        home = tmp / "home"
        home.mkdir()
        cache_root = home / ".cache" / "huggingface"
        cache = cache_root / "hub"
        cache.mkdir(parents=True)
        child = cache / "staging"
        child.mkdir()
        env = mock.patch.dict(os.environ, {"HF_HOME": str(cache_root),
                                           "HF_HUB_CACHE": str(cache)}, clear=False)
        env.start(); self.addCleanup(env.stop)
        with mock.patch.object(agent.Path, "home", return_value=home):
            baseline = agent._download_progress_bytes(models, ["model.gguf"])
            (models / "model.gguf").write_bytes(b"x" * 100)
            (models / "unrelated.bin").write_bytes(b"u" * 1000)
            incomplete = models / ".cache" / "huggingface" / "download" / "model.gguf.incomplete"
            incomplete.parent.mkdir(parents=True)
            incomplete.write_bytes(b"y" * 200)
            (cache / "old.bin").write_bytes(b"z" * 500)
            (child / "stage.bin").write_bytes(b"w" * 300)
            total = agent._download_progress_bytes(models, ["model.gguf"])
        self.assertEqual(baseline, 0)
        self.assertEqual(total, 200)

    def test_ensure_model_progress_subtracts_baseline(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        home = tmp / "home"
        home.mkdir()
        env = mock.patch.dict(os.environ, {"HF_HOME": str(tmp / "cache"),
                                           "HF_HUB_CACHE": str(tmp / "cache" / "hub"),
                                           "HF_XET_CACHE": str(tmp / "cache" / "xet")}, clear=False)
        env.start(); self.addCleanup(env.stop)
        agent.MODELS = tmp / "models"
        folder = agent.MODELS / "org/model"
        folder.mkdir(parents=True)
        (folder / "old.bin").write_bytes(b"a" * (5 * 1024 * 1024))
        hub = types.ModuleType("huggingface_hub")
        agent.ensure_hf_hub = lambda: hub
        seen = {}
        def fake_worker(label, payload, bytes_fn, progress=None, interval=5.0, worker_code=None):
            seen["before"] = bytes_fn()
            target = Path(payload["local_dir"]) / payload["filename"]
            target.write_bytes(b"GGUF" + b"b" * (1024 * 1024))
            seen["after"] = bytes_fn()
            return ""
        with mock.patch.object(agent.Path, "home", return_value=home), \
                mock.patch.object(agent, "_run_hf_download_worker", side_effect=fake_worker):
            path = agent.ensure_model("org/model", "model.gguf")
        self.assertTrue(path.is_file())
        self.assertEqual(seen["before"], 0)
        self.assertGreaterEqual(seen["after"], 1024 * 1024)
        self.assertLess(seen["after"], 5 * 1024 * 1024)

    def test_git_clone_validation(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.assertFalse(agent._git_clone_valid(tmp))
        (tmp / ".git").mkdir()
        def ok_run(cmd, **kwargs):
            if "remote" in cmd:
                return subprocess.CompletedProcess(cmd, 0, agent.MISTRAL_FORK_REPO + "\n", None)
            if "rev-parse" in cmd:
                return subprocess.CompletedProcess(cmd, 0, agent.MISTRAL_FORK_WHEEL_COMMIT + "\n", None)
            if "ls-files" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "setup.py\n", None)
            return subprocess.CompletedProcess(cmd, 0, "", None)
        with mock.patch.object(agent, "run", side_effect=ok_run):
            self.assertTrue(agent._git_clone_valid(tmp))
        def bad_run(cmd, **kwargs):
            if "remote" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "https://example.test/other.git\n", None)
            if "rev-parse" in cmd:
                return subprocess.CompletedProcess(cmd, 0, agent.MISTRAL_FORK_WHEEL_COMMIT + "\n", None)
            return subprocess.CompletedProcess(cmd, 0, "setup.py\n", None)
        with mock.patch.object(agent, "run", side_effect=bad_run):
            self.assertFalse(agent._git_clone_valid(tmp))
        def wrong_commit(cmd, **kwargs):
            if "remote" in cmd:
                return subprocess.CompletedProcess(cmd, 0, agent.MISTRAL_FORK_REPO + "\n", None)
            if "rev-parse" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "deadbeef\n", None)
            return subprocess.CompletedProcess(cmd, 0, "setup.py\n", None)
        with mock.patch.object(agent, "run", side_effect=wrong_commit):
            self.assertFalse(agent._git_clone_valid(tmp))
        def with_untracked(text):
            def fake(cmd, **kwargs):
                if "status" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, text, None)
                return ok_run(cmd, **kwargs)
            return fake
        with mock.patch.object(agent, "run", side_effect=with_untracked("?? evil.py\n")):
            self.assertFalse(agent._git_clone_valid(tmp))
            self.assertFalse(agent._git_clone_valid(tmp, allow_build_artifacts=True))
        with mock.patch.object(agent, "run",
                               side_effect=with_untracked("?? pkg.egg-info/PKG-INFO\n")):
            self.assertFalse(agent._git_clone_valid(tmp))
            self.assertTrue(agent._git_clone_valid(tmp, allow_build_artifacts=True))


class TestReservationAndOrder(unittest.TestCase):
    def test_zero_wait_launches_no_candidate(self):
        with mock.patch.object(ct, "colab_exe", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "colab_command", return_value=["colab"]), \
                mock.patch.object(ct, "run_stream") as run:
            with self.assertRaises(ct.ToolError):
                ct.portable_grab("s", "A100", 60, "0s", False)
        run.assert_not_called()

    def test_ambiguous_timeout_adopts_existing_session(self):
        with mock.patch.object(ct, "colab_exe", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "colab_command", return_value=["colab"]), \
                mock.patch.object(ct, "run_stream", return_value=(1, "ReadTimeout: timed out")), \
                mock.patch.object(ct, "get_sessions", return_value={"s": {"hardware": "A100"}}) as sessions:
            self.assertEqual(ct.portable_grab("s", "A100", 60, "1h", False), "A100")
        sessions.assert_called_once()

    def test_local_watchdog_timeout_is_ambiguous_and_adopts(self):
        # Timeout real del watchdog local (rc=124, sin salida de error remota).
        with mock.patch.object(ct, "GRAB_COMMAND_TIMEOUT", 0.3), \
                mock.patch.object(ct, "colab_exe", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "colab_command", return_value=(
                    [sys.executable, "-c", "import time; time.sleep(5)"])), \
                mock.patch.object(ct, "get_sessions", return_value={"s": {"hardware": "A100"}}) as sessions:
            started = time.monotonic()
            self.assertEqual(ct.portable_grab("s", "A100", 60, "1h", False), "A100")
            self.assertLess(time.monotonic() - started, 3)
        sessions.assert_called_once()
        self.assertEqual(ct._gpu_failure_kind("Tiempo de espera agotado; comando terminado."), "capacity")

    def test_auto_busy_local_port_fails_before_gpu_without_public_fallback(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = tmp / "opencode.jsonc"
        cfg.write_text("{}", encoding="utf-8")
        args = ct.build_parser().parse_args([
            "up", "--opencode-config", str(cfg), "--no-configure", "--no-smoke",
            "--tunnel", "auto", "--session", "s",
        ])
        with mock.patch.object(ct, "load_state", return_value={}), \
                mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "port_in_use", return_value=True), \
                mock.patch.object(ct, "_owned_local_tunnel", return_value=False), \
                mock.patch.object(ct, "ensure_ssh_identity") as ssh, \
                mock.patch.object(ct, "get_sessions") as sessions, \
                mock.patch.object(ct, "grab_gpu") as grab:
            with self.assertRaisesRegex(ct.ToolError, "cloudflared"):
                ct.cmd_up(args)
        ssh.assert_not_called()
        sessions.assert_not_called()
        grab.assert_not_called()

    def test_preflight_identity_failure_does_not_capture_gpu(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = tmp / "opencode.jsonc"
        cfg.write_text("{}", encoding="utf-8")
        args = ct.build_parser().parse_args(["up", "--opencode-config", str(cfg), "--tunnel", "ssh"])
        with mock.patch.object(ct, "load_state", return_value={}), \
                mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "get_sessions", return_value={}), \
                mock.patch.object(ct, "ensure_ssh_identity", side_effect=ct.ToolError("sin clave")), \
                mock.patch.object(ct, "grab_gpu") as grab:
            with self.assertRaises(ct.ToolError):
                ct.cmd_up(args)
        grab.assert_not_called()

    def test_failed_grab_invalidates_previous_active_state(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = tmp / "opencode.jsonc"
        cfg.write_text("{}", encoding="utf-8")
        args = ct.build_parser().parse_args(["up", "--opencode-config", str(cfg), "--tunnel", "ssh"])
        prev = {"session": ct.DEFAULT_SESSION, "active": True,
                "tunnel_url": "http://127.0.0.1:18080/v1", "api_key": "k",
                "tunnel_pref": "ssh", "tunnel_mode": "ssh"}
        with mock.patch.object(ct, "load_state", return_value=prev), \
                mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "get_sessions", return_value={}), \
                mock.patch.object(ct, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(ct, "port_in_use", return_value=False), \
                mock.patch.object(ct, "check_keyring"), \
                mock.patch.object(ct, "grab_gpu", side_effect=ct.ToolError("sin gpu")), \
                mock.patch.object(ct, "save_state") as save:
            with self.assertRaises(ct.ToolError):
                ct.cmd_up(args)
        saved = save.call_args.args[0]
        self.assertFalse(saved["active"])
        self.assertIsNone(saved["tunnel_url"])

    def test_preflight_local_port_busy_does_not_capture_gpu(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = tmp / "opencode.jsonc"
        cfg.write_text("{}", encoding="utf-8")
        args = ct.build_parser().parse_args(["up", "--opencode-config", str(cfg), "--tunnel", "ssh"])
        with mock.patch.object(ct, "load_state", return_value={}), \
                mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "get_sessions", return_value={}), \
                mock.patch.object(ct, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(ct, "port_in_use", return_value=True), \
                mock.patch.object(ct, "_owned_local_tunnel", return_value=False), \
                mock.patch.object(ct, "grab_gpu") as grab, \
                mock.patch.object(ct, "check_keyring"):
            with self.assertRaises(ct.ToolError):
                ct.cmd_up(args)
        grab.assert_not_called()

    def test_remote_port_checked_before_stop_and_download(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        params = {"repo": "o/m", "alias": "alias", "model_file": "f.gguf", "mmproj_file": "",
                  "port": 8090, "api_key": "k", "llama_tag": "b13335", "context": 0, "output": 16384}
        gpu = {"name": "A100", "vram_mib": 81920, "vram_free_mib": 80000, "driver": "1",
               "compute_capability": "8.0"}
        with mock.patch.object(agent, "detect_gpu", return_value=gpu), \
                mock.patch.object(agent, "resolve_context", return_value=16384), \
                mock.patch.object(agent, "port_in_use", return_value=True), \
                mock.patch.object(agent, "find_listener_pid", return_value=None), \
                mock.patch.object(agent, "stop_server") as stop, \
                mock.patch.object(agent, "ensure_llama") as ensure_llama, \
                mock.patch.object(agent, "ensure_model") as ensure_model:
            with self.assertRaisesRegex(RuntimeError, "puerto remoto"):
                agent.action_bootstrap(params)
        stop.assert_not_called()
        ensure_llama.assert_not_called()
        ensure_model.assert_not_called()


class TestAgentBootstrap(unittest.TestCase):
    def _gpu(self):
        return {"name": "A100", "vram_mib": 81920, "vram_free_mib": 80000, "driver": "1",
                "compute_capability": "8.0"}

    def test_adopts_healthy_server_without_state_file(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        params = {"repo": "o/m", "alias": "alias", "model_file": "f.gguf", "mmproj_file": "",
                  "port": 8090, "api_key": "k", "llama_tag": "b13335", "context": 0, "output": 16384}
        with mock.patch.object(agent, "detect_gpu", return_value=self._gpu()), \
                mock.patch.object(agent, "resolve_context", return_value=16384), \
                mock.patch.object(agent, "port_in_use", return_value=True), \
                mock.patch.object(agent, "server_health", return_value=(True, 200, {})), \
                mock.patch.object(agent, "served_model_ids", return_value=["alias"]), \
                mock.patch.object(agent, "served_context", return_value=16384), \
                mock.patch.object(agent, "_served_context_value", return_value=16384), \
                mock.patch.object(agent, "find_listener_pid", return_value=4321), \
                mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "process_identity",
                                  return_value={"pid": 4321, "starttime": "1",
                                                "cmdline": "llama-server -m f.gguf --alias alias"}), \
                mock.patch.object(agent, "_looks_like_expected_server", return_value=True), \
                mock.patch.object(agent, "stop_orphan_cloudflared"), \
                mock.patch.object(agent, "ensure_llama", side_effect=AssertionError("no descargar")), \
                mock.patch.object(agent, "ensure_model", side_effect=AssertionError("no descargar")):
            result = agent.action_bootstrap(params)
        self.assertTrue(result["reused"])
        self.assertEqual(result["server_pid"], 4321)
        disk = json.loads(agent.STATE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(disk["pid"], 4321)
        self.assertTrue(disk["ready"])
        self.assertEqual(agent.API_KEY_FILE.read_text(encoding="utf-8"), "k\n")

    def test_adoption_requires_context_probe(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        params = {"repo": "o/m", "alias": "alias", "model_file": "f.gguf", "mmproj_file": "",
                  "port": 8090, "api_key": "k", "llama_tag": "b13335", "context": 0, "output": 16384}
        with mock.patch.object(agent, "detect_gpu", return_value=self._gpu()), \
                mock.patch.object(agent, "resolve_context", return_value=16384), \
                mock.patch.object(agent, "port_in_use", return_value=True), \
                mock.patch.object(agent, "server_health", return_value=(True, 200, {})), \
                mock.patch.object(agent, "served_model_ids", return_value=["alias"]), \
                mock.patch.object(agent, "_served_context_value", return_value=None), \
                mock.patch.object(agent, "_model_context_value", return_value=None), \
                mock.patch.object(agent, "find_listener_pid", return_value=4321), \
                mock.patch.object(agent, "ensure_llama", side_effect=AssertionError("no descargar")), \
                mock.patch.object(agent, "ensure_model", side_effect=AssertionError("no descargar")):
            with self.assertRaisesRegex(RuntimeError, "puerto remoto"):
                agent.action_bootstrap(params)

    def test_adopts_vllm_context_from_max_model_len(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        params = {"repo": "o/m", "alias": "alias", "model_file": "a.safetensors", "mmproj_file": "",
                  "port": 8090, "api_key": "k", "llama_tag": "b13335", "context": 0,
                  "output": 16384, "format": "safetensors", "backend": "vllm",
                  "model_files": ["a.safetensors"]}
        with mock.patch.object(agent, "detect_gpu", return_value=self._gpu()), \
                mock.patch.object(agent, "resolve_context", return_value=16384), \
                mock.patch.object(agent, "check_backend_env"), \
                mock.patch.object(agent, "port_in_use", return_value=True), \
                mock.patch.object(agent, "server_health", return_value=(True, 200, {})), \
                mock.patch.object(agent, "served_model_ids", return_value=["alias"]), \
                mock.patch.object(agent, "_served_context_value", return_value=None), \
                mock.patch.object(agent, "_model_context_value", return_value=16384) as model_ctx, \
                mock.patch.object(agent, "find_listener_pid", return_value=4321), \
                mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "process_identity",
                                  return_value={"pid": 4321, "starttime": "1",
                                                "cmdline": "vllm serve /content/models/o/m"}), \
                mock.patch.object(agent, "_looks_like_expected_server", return_value=True), \
                mock.patch.object(agent, "stop_orphan_cloudflared"), \
                mock.patch.object(agent, "ensure_vllm", side_effect=AssertionError("no instalar")), \
                mock.patch.object(agent, "ensure_safetensors", side_effect=AssertionError("no descargar")):
            result = agent.action_bootstrap(params)
        self.assertTrue(result["reused"])
        model_ctx.assert_called_once()
        self.assertEqual(result["server_pid"], 4321)
        self.assertEqual(agent.API_KEY_FILE.read_text(encoding="utf-8"), "k\n")

    def test_other_port_bridge_server_is_stopped_before_download(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        params = {"repo": "o/m", "alias": "alias", "model_file": "f.gguf", "mmproj_file": "",
                  "port": 8090, "api_key": "k", "llama_tag": "b13335", "context": 0, "output": 16384}
        with mock.patch.object(agent, "detect_gpu", return_value=self._gpu()), \
                mock.patch.object(agent, "vm_resources", return_value={}), \
                mock.patch.object(agent, "resolve_context", return_value=16384), \
                mock.patch.object(agent, "port_in_use", return_value=False), \
                mock.patch.object(agent, "find_other_bridge_server_pids", return_value=[555]), \
                mock.patch.object(agent, "terminate_pid", return_value=agent.TERMINATE_STOPPED) as terminate, \
                mock.patch.object(agent.shutil, "disk_usage",
                                  return_value=mock.Mock(free=200 * 1024**3)), \
                mock.patch.object(agent, "ensure_llama", side_effect=RuntimeError("fin descarga")):
            with self.assertRaisesRegex(RuntimeError, "fin descarga"):
                agent.action_bootstrap(params)
        terminate.assert_called_once()
        self.assertEqual(terminate.call_args.args[:2], (555, "servidor del modelo anterior"))

    def test_reuse_wait_has_short_budget_when_ready(self):
        agent = load_agent_module()
        params = {"repo": "org/model", "alias": "test", "model_file": "test.gguf",
                  "port": 8000, "api_key": "fixture"}
        old = {"pid": 1234, "ready": True,
               "config": agent.expected_config(params, 16384), "gpu": "GPU",
               "instance_id": "inst", "pid_identity": {"starttime": "1"}}
        old["config_hash"] = agent.config_hash(old["config"])
        agent.WORK = mock.Mock()
        agent.detect_gpu = lambda: self._gpu()
        agent.resolve_context = lambda *_: 16384
        agent.read_json = lambda *_: old
        agent.pid_alive = lambda *_: True
        agent.pid_matches = lambda *a, **k: True
        agent.wait_ready = mock.Mock(return_value="test")
        agent.served_context = mock.Mock(return_value=16384)
        agent.bootstrap_result = mock.Mock(return_value={"action": "bootstrap"})
        result = agent.action_bootstrap(params)
        self.assertTrue(result["action"] == "bootstrap")
        self.assertEqual(agent.wait_ready.call_args.kwargs["timeout"], agent.REUSE_READY_TIMEOUT)
        self.assertLess(agent.REUSE_READY_TIMEOUT, 60)

    def test_reuse_wait_keeps_long_budget_while_loading(self):
        agent = load_agent_module()
        params = {"repo": "org/model", "alias": "test", "model_file": "test.gguf",
                  "port": 8000, "api_key": "fixture"}
        old = {"pid": 1234, "ready": False,
               "config": agent.expected_config(params, 16384), "gpu": "GPU",
               "instance_id": "inst", "pid_identity": {"starttime": "1"}}
        old["config_hash"] = agent.config_hash(old["config"])
        agent.WORK = mock.Mock()
        agent.detect_gpu = lambda: self._gpu()
        agent.resolve_context = lambda *_: 16384
        agent.read_json = lambda *_: old
        agent.pid_alive = lambda *_: True
        agent.pid_matches = lambda *a, **k: True
        agent.wait_ready = mock.Mock(return_value="test")
        agent.served_context = mock.Mock(return_value=16384)
        agent.bootstrap_result = mock.Mock(return_value={"action": "bootstrap"})
        agent.action_bootstrap(params)
        self.assertEqual(agent.wait_ready.call_args.kwargs["timeout"], 900)

    def test_server_identity_requires_exact_token(self):
        agent = load_agent_module()
        cfg = {"port": 8090, "alias": "m", "model_file": "f.gguf", "repo": "org/model"}
        tokens = ["/opt/llama-server", "-m", "/content/models/other/model/f.gguf",
                  "--port", "8090", "--alias", "m2"]
        with mock.patch.object(agent, "_server_cmdline_tokens", return_value=tokens):
            self.assertFalse(agent._looks_like_expected_server(123, cfg))
        # Mismo alias pero otro modelo: tampoco coincide.
        tokens[-1] = "m"
        with mock.patch.object(agent, "_server_cmdline_tokens", return_value=tokens):
            self.assertFalse(agent._looks_like_expected_server(123, cfg))
        tokens[2] = "/content/models/org/model/f.gguf"
        with mock.patch.object(agent, "_server_cmdline_tokens", return_value=tokens):
            self.assertTrue(agent._looks_like_expected_server(123, cfg))
        no_repo = dict(cfg)
        no_repo.pop("repo")
        with mock.patch.object(agent, "_server_cmdline_tokens", return_value=tokens):
            self.assertFalse(agent._looks_like_expected_server(123, no_repo))
        vllm_cfg = {"port": 8090, "alias": "m", "repo": "o/m", "backend": "vllm"}
        vllm_tokens = ["vllm", "serve", "/content/models/o/m", "--port", "8090",
                       "--served-model-name", "m"]
        with mock.patch.object(agent, "_server_cmdline_tokens", return_value=vllm_tokens):
            self.assertTrue(agent._looks_like_expected_server(123, vllm_cfg))
        other_tokens = list(vllm_tokens)
        other_tokens[2] = "/content/models/o/other"
        with mock.patch.object(agent, "_server_cmdline_tokens", return_value=other_tokens):
            self.assertFalse(agent._looks_like_expected_server(123, vllm_cfg))
        vllm_no_repo = {"port": 8090, "alias": "m", "backend": "vllm"}
        with mock.patch.object(agent, "_server_cmdline_tokens", return_value=vllm_tokens):
            self.assertFalse(agent._looks_like_expected_server(123, vllm_no_repo))

    def test_status_subtimeouts_fit_caller_budget(self):
        agent = load_agent_module()
        seen = {}
        def gpu(timeout=30):
            seen["gpu"] = timeout; raise RuntimeError("sin gpu")
        def health(port, timeout=4):
            seen["health"] = timeout; return True, 200, {}
        def models(port, key, timeout=8):
            seen["models"] = timeout; return ["m"]
        def props(port, key, fallback, timeout=8):
            seen["props"] = timeout; return fallback
        with mock.patch.object(agent, "detect_gpu", side_effect=gpu), \
                mock.patch.object(agent, "server_health", side_effect=health), \
                mock.patch.object(agent, "served_model_ids", side_effect=models), \
                mock.patch.object(agent, "served_context", side_effect=props), \
                mock.patch.object(agent, "read_json", return_value={}), \
                mock.patch.object(agent, "vm_resources", return_value={}), \
                mock.patch.object(agent, "pid_alive", return_value=False):
            result = agent.action_status({})
        self.assertEqual(result["action"], "status")
        self.assertLess(sum(seen.values()), 45)

    def test_popen_without_state_terminates_server(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        model = tmp / "f.gguf"
        model.write_bytes(b"\x00" * 2048)
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.SERVER_LOG = tmp / "server.log"
        params = {"repo": "o/m", "alias": "alias", "model_file": "f.gguf", "mmproj_file": "",
                  "port": 8090, "api_key": "k", "llama_tag": "b13335", "context": 0, "output": 16384}
        fake_proc = mock.Mock(pid=777)
        usage = mock.Mock(free=100 * 1024**3)
        with mock.patch.object(agent, "detect_gpu", return_value=self._gpu()), \
                mock.patch.object(agent, "resolve_context", return_value=16384), \
                mock.patch.object(agent, "read_json", return_value=None), \
                mock.patch.object(agent, "port_in_use", return_value=False), \
                mock.patch.object(agent.shutil, "disk_usage", return_value=usage), \
                mock.patch.object(agent, "ensure_llama", return_value=("server", tmp, {})), \
                mock.patch.object(agent, "ensure_model", return_value=model), \
                mock.patch.object(agent, "gguf_command", return_value=["dummy"]), \
                mock.patch.object(agent, "prepare_log"), \
                mock.patch.object(agent.subprocess, "Popen", return_value=fake_proc), \
                mock.patch.object(agent, "start_log_pump"), \
                mock.patch.object(agent, "reap_async"), \
                mock.patch.object(agent, "write_json", side_effect=RuntimeError("disk full")), \
                mock.patch.object(agent, "terminate_pid", return_value=agent.TERMINATE_STOPPED) as terminate:
            with self.assertRaises(RuntimeError):
                agent.action_bootstrap(params)
        terminate.assert_called_once()
        self.assertEqual(terminate.call_args.args[:2], (777, "servidor del modelo"))

    def test_cloudflared_failure_terminates_child_and_clears_state(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.TUNNEL_LOG = tmp / "cloudflared.log"
        agent.CLOUDFLARED_BIN = tmp / "cloudflared"
        agent.CLOUDFLARED_BIN.write_bytes(b"\x7fELF" + b"x" * (1024 * 1024))
        state = {"pid": 1, "config": {"port": 8090, "api_key": "k"}, "cloudflared_pid": None, "tunnel_url": None}
        agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
        fake_proc = mock.Mock(pid=888)
        with mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "_local_server_ready", return_value=(True, "")), \
                mock.patch.object(agent, "_cloudflared_url", side_effect=RuntimeError("boom")), \
                mock.patch.object(agent, "ensure_cloudflared_bin", return_value=agent.CLOUDFLARED_BIN), \
                mock.patch.object(agent, "prepare_log"), \
                mock.patch.object(agent.subprocess, "Popen", return_value=fake_proc), \
                mock.patch.object(agent, "start_log_pump"), \
                mock.patch.object(agent, "reap_async"), \
                mock.patch.object(agent, "terminate_pid", return_value=agent.TERMINATE_STOPPED) as terminate:
            with self.assertRaises(RuntimeError):
                agent.action_cloudflared({})
        terminate.assert_called_once()
        self.assertEqual(terminate.call_args.args[:2], (888, "cloudflared"))
        disk = json.loads(agent.STATE_PATH.read_text(encoding="utf-8"))
        self.assertIsNone(disk["cloudflared_pid"])
        self.assertIsNone(disk["tunnel_url"])

    def test_log_pump_flushes_short_line_while_child_alive(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = tmp / "cloudflared.log"
        proc = subprocess.Popen(
            [sys.executable, "-u", "-c",
             "import time; print('https://short.trycloudflare.com', flush=True); time.sleep(5)"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        self.addCleanup(lambda: proc.poll() is None and agent._terminate_process_tree(proc, grace=1.0))
        agent.start_log_pump(proc, path)
        deadline = time.monotonic() + 2.0
        text = ""
        while time.monotonic() < deadline:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
            if "short.trycloudflare.com" in text:
                break
            time.sleep(0.02)
        self.assertIn("short.trycloudflare.com", text)
        self.assertIsNone(proc.poll(), "la linea debio aparecer antes de cerrar el hijo")
        agent._terminate_process_tree(proc, grace=1.0)

    def test_log_pump_rotates_bounded_file(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = tmp / "server.log"
        class Stream:
            def __init__(self, chunks):
                self.chunks = list(chunks)
            def read(self, size):
                return self.chunks.pop(0) if self.chunks else b""
            def close(self):
                pass
        proc = mock.Mock(stdout=Stream([b"A" * 60, b"B" * 60, b"TAIL"]))
        agent.start_log_pump(proc, path, max_bytes=100)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not (tmp / "server.log.1").exists():
            time.sleep(0.02)
        time.sleep(0.1)
        self.assertTrue(path.exists())
        self.assertLessEqual(path.stat().st_size, 100)
        self.assertTrue(path.read_bytes().endswith(b"TAIL"))
        self.assertTrue((tmp / "server.log.1").exists())

    def test_reap_async_reaps_process(self):
        agent = load_agent_module()
        called = threading.Event()
        proc = mock.Mock()
        proc.wait.side_effect = lambda: called.set()
        agent.reap_async(proc)
        self.assertTrue(called.wait(2))


class TestCloudflaredAndTunnelResilience(unittest.TestCase):
    def test_cloudflared_url_retries_before_killing(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.STATE_PATH = tmp / "server.json"
        cfg = {"port": 8090, "api_key": "k", "alias": "alias", "model_file": "f.gguf"}
        state = {"pid": 1, "config": cfg,
                 "cloudflared_pid": 555, "cloudflared_identity": {"starttime": "1"},
                 "tunnel_url": "https://old.trycloudflare.com",
                 "instance_id": "inst", "config_hash": agent.config_hash(cfg)}
        with mock.patch.object(agent, "read_json", return_value=state), \
                mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "pid_matches", return_value=True), \
                mock.patch.object(agent, "_local_server_ready", return_value=(True, "")), \
                mock.patch.object(agent, "_trusted_url", return_value=True), \
                mock.patch.object(agent, "_url_works", side_effect=[False, True]), \
                mock.patch.object(agent, "terminate_pid") as terminate, \
                mock.patch.object(agent.time, "sleep"):
            result = agent.action_cloudflared({})
        self.assertTrue(result["reused"])
        terminate.assert_not_called()

    def test_ssh_tunnel_retries_transient_failure_keeps_pid(self):
        state = {"tunnel_pid": 123}
        with mock.patch.object(ct, "check_endpoint", side_effect=[{"ok": False}, {"ok": False}, {"ok": True}]), \
                mock.patch.object(ct, "pid_alive", return_value=True), \
                mock.patch.object(ct, "_ssh_tunnel_matches", return_value=True), \
                mock.patch.object(ct, "kill_process_tree") as kill, \
                mock.patch.object(ct.time, "sleep"):
            url, pid = ct.open_ssh_tunnel(state, Path("colab"), "s", Path("key"), 18080, 8090, "k", "m")
        self.assertEqual(pid, 123)
        kill.assert_not_called()

    def test_ssh_tunnel_kills_after_all_retries_fail(self):
        state = {"tunnel_pid": 123, "local_port": 18080}
        with mock.patch.object(ct, "check_endpoint", return_value={"ok": False}), \
                mock.patch.object(ct, "pid_alive", return_value=True), \
                mock.patch.object(ct, "_ssh_tunnel_matches", return_value=True), \
                mock.patch.object(ct, "kill_process_tree") as kill, \
                mock.patch.object(ct, "port_in_use", return_value=False), \
                mock.patch.object(ct, "_ssh_exe", return_value=None), \
                mock.patch.object(ct, "_orphan_proxy_pids", return_value=[]), \
                mock.patch.object(ct.time, "sleep"):
            with self.assertRaises(ct.ToolError):
                ct.open_ssh_tunnel(state, Path("colab"), "s", Path("key"), 18080, 8090, "k", "m")
        kill.assert_called_once_with(123)

    def test_stop_local_tunnel_finds_pidless_ssh_listener(self):
        state = {"tunnel_pid": None, "local_port": 18080}
        with mock.patch.object(ct, "port_in_use", return_value=True), \
                mock.patch.object(ct, "_local_listener_pid", return_value=999), \
                mock.patch.object(ct, "_ssh_tunnel_matches", return_value=True), \
                mock.patch.object(ct, "kill_process_tree") as kill:
            ct.stop_local_tunnel(state)
        kill.assert_called_once_with(999)
        self.assertIsNone(state["tunnel_pid"])

    def test_stop_local_tunnel_does_not_kill_foreign_ssh(self):
        state = {"tunnel_pid": None, "local_port": 18080, "session": "s"}
        with mock.patch.object(ct, "port_in_use", return_value=True), \
                mock.patch.object(ct, "_local_listener_pid", return_value=999), \
                mock.patch.object(ct, "_ssh_tunnel_matches", return_value=False), \
                mock.patch.object(ct, "_orphan_proxy_pids", return_value=[]), \
                mock.patch.object(ct, "kill_process_tree") as kill:
            ct.stop_local_tunnel(state)
        kill.assert_not_called()
        self.assertIsNone(state["tunnel_pid"])

    def test_orphan_proxy_is_cleaned_on_tunnel_stop(self):
        state = {"tunnel_pid": None, "session": "s"}
        with mock.patch.object(ct, "_orphan_proxy_pids", return_value=[321]), \
                mock.patch.object(ct, "_ssh_tunnel_matches", return_value=False), \
                mock.patch.object(ct, "kill_process_tree") as kill:
            ct.stop_local_tunnel(state)
        kill.assert_called_once_with(321, grace=1.0)

    def test_reconnect_branches_to_cloudflared(self):
        state = {"active": True, "api_key": "k", "tunnel_mode": "cloudflared", "session": "s",
                 "alias": "m", "resolved_model_id": "m"}
        with mock.patch.object(ct, "load_state", return_value=state), \
                mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab")), \
                mock.patch.object(ct, "get_sessions", return_value={"s": {"hardware": "A100"}}), \
                mock.patch.object(ct, "run_remote", return_value=(0, "", {"ok": True, "tunnel_url": "https://x.trycloudflare.com"})) as remote, \
                mock.patch.object(ct, "wait_endpoint", return_value={"ok": True}), \
                mock.patch.object(ct, "save_state") as save:
            rc = ct.cmd_reconnect(mock.Mock())
        self.assertEqual(rc, 0)
        self.assertEqual(remote.call_args.args[2]["action"], "cloudflared")
        self.assertEqual(state["tunnel_url"], "https://x.trycloudflare.com/v1")
        self.assertEqual(state["tunnel_mode"], "cloudflared")
        save.assert_called_once_with(state)


@unittest.skipUnless(HAS_QT, "PySide6 no instalado")
class TestStudioPart2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.dict(os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1"))
        self.state = self.enterContext(mock.patch.object(studio.cli, "load_state", return_value={}))
        self.save_state = self.enterContext(mock.patch.object(studio.cli, "save_state"))
        self.stop_tunnel = self.enterContext(mock.patch.object(studio.cli, "stop_local_tunnel"))
        self.enterContext(mock.patch.object(studio.Studio, "poll"))
        self.enterContext(mock.patch.object(studio.Studio, "background"))
        self.enterContext(mock.patch.object(studio, "notification_sound"))

    def window(self, active=False, mode="ssh"):
        if active:
            self.state.return_value = {"active": True, "tunnel_mode": mode, "session": "test",
                                       "api_key": "fixture", "display_name": "Test model",
                                       "repo": "a/b", "model_file": "b.gguf", "context": 8192,
                                       "alias": "m", "resolved_model_id": "m", "tunnel_url": "http://127.0.0.1/v1"}
        w = studio.Studio()
        w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        w.show()
        self.addCleanup(w.hide)
        self.addCleanup(w.timer.stop)
        return w

    def test_startup_recovers_cloudflared(self):
        w = self.window(active=True, mode="cloudflared")
        w.startup()
        w.result("state", self.state.return_value)
        self.assertEqual(w.background.call_args.args[0], "recover")

    def test_dead_vm_probe_clears_stale_info_on_page_two(self):
        w = self.window(active=True)
        w.result("recover", (self.state.return_value, {"gpu_name": "T4"}, True))
        self.assertEqual(w.page, 2)
        w.handle_probe({})
        self.assertEqual(w.page, 0)
        self.assertIsNone(w.info)
        self.assertFalse(w.has_gpu())
        self.assertIn("no longer active", w.hint.text())

    def test_status_failures_with_unknown_session_keep_vm_until_absence_confirmed(self):
        w = self.window(active=True)
        w.result("recover", (self.state.return_value, {"gpu_name": "T4"}, True))
        self.assertEqual(w.page, 2)
        for _ in range(3):
            w.metrics({"generation": w.poll_generation, "page": 2, "status_ok": False,
                       "info": {}, "online": False})
        self.assertEqual(w.page, 2)
        self.assertEqual(w.info.get("gpu_name"), "T4")
        self.assertTrue(w.has_gpu())
        # Solo una ausencia confirmada por colab sessions marca la VM perdida.
        w.metrics({"generation": w.poll_generation, "page": 2, "status_ok": False,
                   "session_exists": False, "info": {}, "online": False})
        self.assertEqual(w.page, 0)
        self.assertIsNone(w.info)
        self.assertFalse(w.has_gpu())

    def test_offline_streak_requires_repeated_failures(self):
        w = self.window(active=True)
        w.result("recover", (self.state.return_value, {"gpu_name": "T4"}, True))
        with mock.patch.object(w, "run") as run:
            for _ in range(2):
                w.metrics({"generation": w.poll_generation, "page": 2,
                           "info": {"server_running": True}, "online": False})
            run.assert_not_called()
            w.metrics({"generation": w.poll_generation, "page": 2,
                       "info": {"server_running": True}, "online": False})
            run.assert_called_once_with(["reconnect"])

    def test_poll_deadline_recovers_and_tasks_expire(self):
        w = self.window()
        w.page = 2
        w.polling = True
        w.poll_started = time.monotonic() - studio.POLL_DEADLINE - 1
        w.next_poll = time.monotonic() + 100
        w.tasks = {"catalog"}
        w.task_started = {"catalog": time.monotonic() - studio.TASK_DEADLINE - 1}
        w.task_finished = {"catalog": True}
        with mock.patch.object(w, "poll") as poll:
            w.tick()
        self.assertFalse(w.polling)
        self.assertNotIn("catalog", w.tasks)
        self.assertLessEqual(w.next_poll, time.monotonic() + 6)
        poll.assert_not_called()

    def test_hanging_task_expires_and_stale_result_is_ignored(self):
        w = self.window()
        w.tasks = {"download"}
        w.task_generations = {"download": 1}
        w.task_started = {"download": time.monotonic() - studio.task_deadline("download") - 1}
        w.task_finished = {}
        w.tick()
        self.assertNotIn("download", w.tasks)
        self.assertEqual(w.task_generations["download"], 2)
        with mock.patch.object(studio.Studio, "background", REAL_STUDIO_BACKGROUND), \
                mock.patch.object(studio.threading.Thread, "start"):
            self.assertTrue(w.background("download", lambda: None))
            current = w.task_generations["download"]
            self.assertIn("download", w.tasks)
            w._task_completed("download", 1, RuntimeError("viejo"))
            self.assertIn("download", w.tasks)
            w._expire_task("download")
            self.assertNotIn("download", w.tasks)
            self.assertGreater(w.task_generations["download"], current)

    def test_stale_poll_serial_does_not_clobber_new_poll_or_info(self):
        w = self.window(active=True)
        w.result("recover", (self.state.return_value, {"gpu_name": "T4"}, True))
        w.polling = True
        w.poll_serial = 5
        old = {"generation": w.poll_generation, "page": 2, "poll_serial": 4,
               "status_ok": True, "online": True, "usage_raw": "",
               "info": {"gpu_name": "OLD", "vram_gib": 15, "free_gib": 1,
                        "temperature": 90, "utilization": 99}}
        w.metrics(old)
        self.assertTrue(w.polling)
        self.assertEqual(w.info.get("gpu_name"), "T4")
        fresh = dict(old, poll_serial=5)
        w.metrics(fresh)
        self.assertFalse(w.polling)

    def test_manual_catalog_and_version_errors_are_shown(self):
        w = self.window()
        w._catalog_manual = True
        w.result("catalog", RuntimeError("fallo catalogo"))
        self.assertFalse(w.alert.isHidden())
        self.assertIn("fallo catalogo", w.alert.text())
        w._version_manual = True
        w.result("version", RuntimeError("fallo version"))
        self.assertIn("fallo version", w.alert.text())

    def test_catalog_health_result_reports_missing_and_unverified(self):
        w = self.window()
        w.page = 1
        w.result("catalog-health", {"missing": [], "unverified": [("o/r", "f.gguf", 503)],
                                    "checked": True, "source": "x"})
        self.assertEqual(len(w.catalog_health["unverified"]), 1)
        self.assertIn("Could not verify", w.hint.text())

    def test_returning_to_gpu_page_clears_state_on_disk(self):
        w = self.window(active=True)
        w.startup()
        w.result("state", self.state.return_value)
        w.result("recover", (self.state.return_value, {"gpu_name": "T4"}, True))
        w.handle_probe({})
        self.save_state.assert_called_once()
        saved = self.save_state.call_args.args[0]
        self.assertFalse(saved["active"])
        self.assertIsNone(saved["tunnel_url"])
        self.stop_tunnel.assert_called_once()

    def test_reserve_uses_vm_uptime_when_no_timestamp(self):
        w = self.window()
        w.install_auto = False
        w.job = "reserve"
        w.buffer = 'GPU_INFO={"gpu_name":"A100","vram_gib":40,"free_gib":39,"uptime_seconds":3700}\n'
        w.done(0)
        self.assertGreater(time.monotonic() - w.started, 3600)

    def test_silent_and_manual_jobs_share_kind(self):
        w = self.window()
        with mock.patch.object(studio.Studio, "background", REAL_STUDIO_BACKGROUND), \
                mock.patch.object(studio.threading.Thread, "start"):
            w.sync(True)
            self.assertEqual(w.tasks, {"catalog"})
            w.sync(False)
            self.assertEqual(w.tasks, {"catalog"})
        w.result("catalog", 3)
        self.assertNotIn("catalog", w.tasks)

    def test_english_stage_markers_are_recognized(self):
        w = self.window()
        w.job = "reserve"
        w.controls()
        w.consume("[..] Requesting A100...\n")
        self.assertIn("A100", w.hint.text())
        w.consume("[..] Preparing the Colab VM (llama.cpp)...\n")
        self.assertIn("Preparing", w.stage)
        w.consume("[..] Starting llama-server...\n")
        self.assertEqual(w.progress.maximum(), 0)

    def test_session_age_is_not_reset_on_recovery(self):
        w = self.window(active=True)
        st = dict(self.state.return_value)
        st["session_started_at"] = time.time() - 3700
        w.result("recover", (st, {"gpu_name": "T4"}, True))
        self.assertGreater(time.monotonic() - w.started, 3600)
        w.tick()
        self.assertRegex(w.elapsed.text(), r"01:0[12]:")

    def test_catalog_health_background(self):
        w = self.window()
        w.check_catalog_health()
        w.background.assert_not_called()  # BRIDGE_OFFLINE=1 en pruebas
        with mock.patch.dict(os.environ, {"BRIDGE_OFFLINE": ""}):
            w.check_catalog_health()
        self.assertEqual(w.background.call_args.args[0], "catalog-health")


class TestMonotonicDeadlines(unittest.TestCase):
    def test_no_wall_clock_in_deadlines(self):
        agent = load_agent_module()
        for func in (ct.wait_endpoint, ct.kill_process_tree, ct.open_ssh_tunnel,
                     agent.terminate_pid, agent.wait_ready, agent.action_cloudflared):
            source = inspect.getsource(func)
            self.assertNotIn("time.time(", source, func.__qualname__)


if __name__ == "__main__":
    unittest.main(verbosity=2)
