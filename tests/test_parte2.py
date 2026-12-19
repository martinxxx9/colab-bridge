"""Pruebas offline de la parte 2: sesion, GPU, descargas y runtime."""

import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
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
    def test_404_rows_removed_from_catalog(self):
        rows = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8-sig"))
        repos = [row[1] for row in rows]
        self.assertNotIn("ggml-org/Qwen4-35B-A3B-GGUF", repos)
        self.assertNotIn("ggml-org/Qwen3.8-Flash-Next-GGUF", repos)
        self.assertEqual(len(rows), 12)

    @unittest.skipUnless(HAS_QT, "PySide6 no instalado")
    def test_head_check_reports_missing_rows(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rows = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8-sig"))
        path = tmp / "catalog.json"
        path.write_text(json.dumps(rows), encoding="utf-8")
        seen = []
        def head(url):
            seen.append(url)
            if "Llama-3.3-70B" in url:
                return 404
            return 200
        missing = studio.catalog_missing_files(path, head=head)
        self.assertEqual(len(missing), 1)
        self.assertIn("Llama-3.3-70B", missing[0][1])
        self.assertTrue(any("ggml-org" not in url for url in seen))


class TestWatchdogsLocal(unittest.TestCase):
    def test_run_stream_wall_timeout(self):
        started = time.monotonic()
        rc, out = ct.run_stream(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            echo=False, timeout=0.4)
        self.assertNotEqual(rc, 0)
        self.assertLess(time.monotonic() - started, 5)

    def test_run_stream_idle_timeout(self):
        started = time.monotonic()
        rc, _ = ct.run_stream(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            echo=False, timeout=None, idle_timeout=0.4)
        self.assertNotEqual(rc, 0)
        self.assertLess(time.monotonic() - started, 5)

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


class TestDownloadWatchdog(unittest.TestCase):
    def test_safetensors_stall_raises(self):
        agent = load_agent_module()
        release = threading.Event()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.MODELS = tmp
        agent.WORK = tmp / "work"
        hub = mock.Mock()
        hub.snapshot_download.side_effect = lambda **kw: release.wait(10)
        agent.ensure_hf_hub = lambda: hub
        with mock.patch.object(agent, "HF_STALL_TIMEOUT", 0.25), \
                mock.patch.object(agent, "HF_DOWNLOAD_DEADLINE", 10.0):
            started = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "estancada"):
                agent.ensure_safetensors("org/model", ["a.safetensors"], 0)
            self.assertLess(time.monotonic() - started, 3)
        release.set()

    def test_deadline_raises_even_with_progress(self):
        agent = load_agent_module()
        release = threading.Event()
        counter = [0]
        def bytes_fn():
            counter[0] += 1
            return counter[0]
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "plazo maximo"):
            agent._run_download_watchdog(
                "modelo", lambda: release.wait(10), bytes_fn,
                stall_timeout=10, deadline_seconds=0.2, interval=0.05)
        self.assertLess(time.monotonic() - started, 3)
        release.set()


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

    def _ok_result(self):
        return (0, "", {"ok": True, "reused": False, "gpu_name": "A100", "vram_gib": 40.0,
                        "driver": "1", "context": 32768, "output": 16384,
                        "alias": "alias", "served_model_id": "alias"})

    def test_existing_vm_secure_reuses_key(self):
        prev = {"session": ct.DEFAULT_SESSION, "api_key": "old-key", "active": True,
                "secure": True, "tunnel_mode": "ssh", "tunnel_pref": "ssh"}
        args = self._run_up(["--secure"], prev, [{ct.DEFAULT_SESSION: {"hardware": "A100"}}],
                            [self._ok_result()], save_state=mock.Mock())
        remote = ct.run_remote
        rc = ct.cmd_up(args)
        self.assertEqual(rc, 0)
        self.assertEqual(remote.call_args.args[2]["api_key"], "old-key")
        save = ct.save_state
        self.assertFalse(save.call_args_list[0].kwargs.get("persist_secret", True))

    def test_new_vm_secure_rotates_key_after_bootstrap(self):
        prev = {"session": ct.DEFAULT_SESSION, "api_key": "old-key", "active": False,
                "tunnel_mode": "ssh", "tunnel_pref": "ssh"}
        args = self._run_up(
            ["--secure"], prev,
            [{}, {ct.DEFAULT_SESSION: {"hardware": "A100"}}],
            [self._ok_result()], save_state=mock.Mock())
        ct.cmd_up(args)
        params = ct.run_remote.call_args.args[2]
        self.assertNotEqual(params["api_key"], "old-key")
        save = ct.save_state
        self.assertFalse(save.call_args_list[0].kwargs.get("persist_secret", True))
        self.assertTrue(any(call.kwargs.get("persist_secret", True) for call in save.call_args_list))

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
        def fake_run(cmd, **kwargs):
            out = Path(cmd[cmd.index("-o") + 1])
            out.write_bytes(b"\x7fELF" + b"x" * (1024 * 1024))
        with mock.patch.object(agent, "run", side_effect=fake_run):
            agent.ensure_cloudflared_bin()
        self.assertTrue(agent._cloudflared_valid(agent.CLOUDFLARED_BIN))
        self.assertEqual(list(p.name for p in tmp.iterdir()), ["cloudflared"])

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

    def test_vllm_reuse_requires_version_check(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        marker = tmp / ".backend-vllm.json"
        marker.write_text(json.dumps({"backend": "vllm"}), encoding="utf-8")
        calls = []
        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", None)
        with mock.patch.object(agent.shutil, "which", return_value="/usr/bin/vllm"), \
                mock.patch.object(agent, "run", side_effect=fake_run):
            agent.ensure_vllm("vllm")
        self.assertEqual(calls, [["/usr/bin/vllm", "--version"]])
        with mock.patch.object(agent.shutil, "which", return_value="/usr/bin/vllm"), \
                mock.patch.object(agent, "run", return_value=subprocess.CompletedProcess(["vllm"], 1, "", None)):
            self.assertFalse(agent._vllm_works())

    def test_git_clone_validation(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.assertFalse(agent._git_clone_valid(tmp))
        (tmp / ".git").mkdir()
        def ok_run(cmd, **kwargs):
            if "remote" in cmd:
                return subprocess.CompletedProcess(cmd, 0, agent.MISTRAL_FORK_REPO + "\n", None)
            return subprocess.CompletedProcess(cmd, 0, "abc\n", None)
        with mock.patch.object(agent, "run", side_effect=ok_run):
            self.assertTrue(agent._git_clone_valid(tmp))
        def bad_run(cmd, **kwargs):
            if "remote" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "https://example.test/other.git\n", None)
            return subprocess.CompletedProcess(cmd, 0, "abc\n", None)
        with mock.patch.object(agent, "run", side_effect=bad_run):
            self.assertFalse(agent._git_clone_valid(tmp))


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
        params = {"repo": "o/m", "alias": "alias", "model_file": "f.gguf", "mmproj_file": "",
                  "port": 8090, "api_key": "k", "llama_tag": "b13335", "context": 0, "output": 16384}
        with mock.patch.object(agent, "detect_gpu", return_value=self._gpu()), \
                mock.patch.object(agent, "resolve_context", return_value=16384), \
                mock.patch.object(agent, "port_in_use", return_value=True), \
                mock.patch.object(agent, "server_health", return_value=(True, 200, {})), \
                mock.patch.object(agent, "served_model_ids", return_value=["alias"]), \
                mock.patch.object(agent, "served_context", return_value=16384), \
                mock.patch.object(agent, "find_listener_pid", return_value=4321), \
                mock.patch.object(agent, "ensure_llama", side_effect=AssertionError("no descargar")), \
                mock.patch.object(agent, "ensure_model", side_effect=AssertionError("no descargar")):
            result = agent.action_bootstrap(params)
        self.assertTrue(result["reused"])
        self.assertEqual(result["server_pid"], 4321)
        disk = json.loads(agent.STATE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(disk["pid"], 4321)

    def test_reuse_wait_has_short_budget(self):
        agent = load_agent_module()
        params = {"alias": "test", "model_file": "test.gguf", "port": 8000, "api_key": "fixture"}
        old = {"pid": 1234, "config": agent.expected_config(params, 16384), "gpu": "GPU"}
        agent.WORK = mock.Mock()
        agent.detect_gpu = lambda: self._gpu()
        agent.resolve_context = lambda *_: 16384
        agent.read_json = lambda *_: old
        agent.pid_alive = lambda *_: True
        agent.wait_ready = mock.Mock(return_value="test")
        agent.served_context = mock.Mock(return_value=16384)
        agent.bootstrap_result = mock.Mock(return_value={"action": "bootstrap"})
        result = agent.action_bootstrap(params)
        self.assertTrue(result["action"] == "bootstrap")
        self.assertEqual(agent.wait_ready.call_args.kwargs["timeout"], agent.REUSE_READY_TIMEOUT)
        self.assertLess(agent.REUSE_READY_TIMEOUT, 60)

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
                mock.patch.object(agent, "reap_async"), \
                mock.patch.object(agent, "ensure_log_rotator"), \
                mock.patch.object(agent, "write_json", side_effect=RuntimeError("disk full")), \
                mock.patch.object(agent, "terminate_pid") as terminate:
            with self.assertRaises(RuntimeError):
                agent.action_bootstrap(params)
        terminate.assert_called_once_with(777, "servidor del modelo")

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
                mock.patch.object(agent, "_cloudflared_url", side_effect=RuntimeError("boom")), \
                mock.patch.object(agent, "prepare_log"), \
                mock.patch.object(agent.subprocess, "Popen", return_value=fake_proc), \
                mock.patch.object(agent, "reap_async"), \
                mock.patch.object(agent, "ensure_log_rotator"), \
                mock.patch.object(agent, "terminate_pid") as terminate:
            with self.assertRaises(RuntimeError):
                agent.action_cloudflared({})
        terminate.assert_called_once_with(888, "cloudflared")
        disk = json.loads(agent.STATE_PATH.read_text(encoding="utf-8"))
        self.assertIsNone(disk["cloudflared_pid"])
        self.assertIsNone(disk["tunnel_url"])

    def test_trim_log_file_keeps_tail(self):
        agent = load_agent_module()
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "server.log"
        path.write_bytes(b"old-" * 100 + b"TAIL")
        self.assertTrue(agent.trim_log_file(path, max_bytes=40))
        data = path.read_bytes()
        self.assertLessEqual(len(data), 20)
        self.assertTrue(data.endswith(b"TAIL"))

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
        state = {"pid": 1, "config": {"port": 8090, "api_key": "k"},
                 "cloudflared_pid": 555, "tunnel_url": "https://old.trycloudflare.com"}
        with mock.patch.object(agent, "read_json", return_value=state), \
                mock.patch.object(agent, "pid_alive", return_value=True), \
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
                mock.patch.object(ct, "_is_ssh_pid", return_value=True), \
                mock.patch.object(ct, "kill_process_tree") as kill, \
                mock.patch.object(ct.time, "sleep"):
            url, pid = ct.open_ssh_tunnel(state, Path("colab"), "s", Path("key"), 18080, 8090, "k", "m")
        self.assertEqual(pid, 123)
        kill.assert_not_called()

    def test_ssh_tunnel_kills_after_all_retries_fail(self):
        state = {"tunnel_pid": 123, "local_port": 18080}
        with mock.patch.object(ct, "check_endpoint", return_value={"ok": False}), \
                mock.patch.object(ct, "pid_alive", return_value=True), \
                mock.patch.object(ct, "_is_ssh_pid", return_value=True), \
                mock.patch.object(ct, "kill_process_tree") as kill, \
                mock.patch.object(ct, "port_in_use", return_value=False), \
                mock.patch.object(ct, "_ssh_exe", return_value=None), \
                mock.patch.object(ct.time, "sleep"):
            with self.assertRaises(ct.ToolError):
                ct.open_ssh_tunnel(state, Path("colab"), "s", Path("key"), 18080, 8090, "k", "m")
        kill.assert_called_once_with(123)

    def test_stop_local_tunnel_finds_pidless_ssh_listener(self):
        state = {"tunnel_pid": None, "local_port": 18080}
        with mock.patch.object(ct, "port_in_use", return_value=True), \
                mock.patch.object(ct, "_local_listener_pid", return_value=999), \
                mock.patch.object(ct, "_is_ssh_pid", return_value=True), \
                mock.patch.object(ct, "kill_process_tree") as kill:
            ct.stop_local_tunnel(state)
        kill.assert_called_once_with(999)
        self.assertIsNone(state["tunnel_pid"])

    def test_orphan_proxy_is_cleaned_on_tunnel_stop(self):
        state = {"tunnel_pid": None, "session": "s"}
        with mock.patch.object(ct, "_orphan_proxy_pids", return_value=[321]), \
                mock.patch.object(ct, "_is_ssh_pid", return_value=False), \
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
        self.assertEqual(remote.call_args.args[2], {"action": "cloudflared"})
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

    def test_status_failures_clear_after_threshold(self):
        w = self.window(active=True)
        w.result("recover", (self.state.return_value, {"gpu_name": "T4"}, True))
        self.assertEqual(w.page, 2)
        for _ in range(2):
            w.metrics({"generation": w.poll_generation, "page": 2, "status_ok": False,
                       "info": {}, "online": False})
        self.assertEqual(w.page, 2)
        self.assertEqual(w.info.get("gpu_name"), "T4")
        w.metrics({"generation": w.poll_generation, "page": 2, "status_ok": False,
                   "info": {}, "online": False})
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
        with mock.patch.object(w, "poll") as poll:
            w.tick()
        self.assertFalse(w.polling)
        self.assertNotIn("catalog", w.tasks)
        self.assertLessEqual(w.next_poll, time.monotonic() + 6)
        poll.assert_not_called()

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
