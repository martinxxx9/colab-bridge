"""Pruebas offline de la auditoria 1.5.5, parte 1."""

import contextlib
import importlib.util
import json
import os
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
    spec = importlib.util.spec_from_file_location(
        "audit155_agent_parte1", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AdoptionIdentityTests(unittest.TestCase):
    def _cfg(self, **extra):
        cfg = {"port": 8090, "alias": "alias", "model_file": "f.gguf",
               "repo": "org/model", "mmproj_file": "", "backend": "llamacpp"}
        cfg.update(extra)
        return cfg

    def _matches(self, cfg, tokens):
        agent = load_agent_module()
        with mock.patch.object(agent, "_server_cmdline_tokens", return_value=tokens):
            return agent._looks_like_expected_server(4321, cfg)

    def test_gguf_identity_requires_repo_path_and_mmproj(self):
        cfg = self._cfg(mmproj_file="mmproj.gguf")
        good = ["/opt/llama-server", "-m", "/content/models/org/model/f.gguf",
                "--mmproj", "/content/models/org/model/mmproj.gguf",
                "--port", "8090", "--alias", "alias"]
        self.assertTrue(self._matches(cfg, good))
        other_repo = list(good)
        other_repo[2] = "/content/models/other/model/f.gguf"
        self.assertFalse(self._matches(cfg, other_repo))
        wrong_mmproj = list(good)
        wrong_mmproj[4] = "/content/models/other/model/mmproj.gguf"
        self.assertFalse(self._matches(cfg, wrong_mmproj))
        missing_mmproj = [tok for tok in good if tok not in (
            "--mmproj", "/content/models/org/model/mmproj.gguf")]
        self.assertFalse(self._matches(cfg, missing_mmproj))
        no_mmproj_cfg = self._cfg()
        self.assertTrue(self._matches(no_mmproj_cfg, [
            "/opt/llama-server", "-m", "/content/models/org/model/f.gguf",
            "--port", "8090", "--alias", "alias"]))
        self.assertFalse(self._matches(no_mmproj_cfg, good))

    def test_gguf_identity_fails_closed_without_repo(self):
        agent = load_agent_module()
        no_repo = self._cfg()
        no_repo.pop("repo")
        tokens = ["/opt/llama-server", "-m", "/content/models/org/model/f.gguf",
                  "--port", "8090", "--alias", "alias"]
        with mock.patch.object(agent, "_server_cmdline_tokens", return_value=tokens):
            self.assertFalse(agent._looks_like_expected_server(4321, no_repo))
        for repo in (None, "", "   "):
            with self.subTest(repo=repo):
                self.assertFalse(agent._model_token_matches(
                    "/content/models/org/model/f.gguf", repo, "f.gguf"))
        vllm_cfg = {"port": 8090, "alias": "alias", "backend": "vllm"}
        vllm_tokens = ["vllm", "serve", "/content/models/o/m", "--port", "8090",
                       "--served-model-name", "alias"]
        with mock.patch.object(agent, "_server_cmdline_tokens", return_value=vllm_tokens):
            self.assertFalse(agent._looks_like_expected_server(4321, vllm_cfg))

    def test_validate_bootstrap_params_requires_repo(self):
        agent = load_agent_module()
        gguf = {"format": "gguf", "backend": "llamacpp", "model_file": "f.gguf",
                "mmproj_file": "", "alias": "a", "context": 4096, "output": 1024,
                "port": 8090, "llama_tag": "b13335"}
        missing = dict(gguf)
        for repo in (None, "", "   ", "sin-organizacion"):
            bad = dict(gguf, repo=repo)
            with self.subTest(fmt="gguf", repo=repo), self.assertRaises(RuntimeError):
                agent.validate_bootstrap_params(bad)
        with self.assertRaises(RuntimeError):
            agent.validate_bootstrap_params(missing)
        safetensors = {"format": "safetensors", "backend": "vllm",
                       "model_file": "a.safetensors", "model_files": ["a.safetensors"],
                       "alias": "a", "context": 4096, "output": 1024, "port": 8090,
                       "llama_tag": "b13335", "repo": "org/model"}
        agent.validate_bootstrap_params(safetensors)
        for repo in (None, "", "sin-organizacion"):
            bad = dict(safetensors, repo=repo)
            with self.subTest(fmt="safetensors", repo=repo), self.assertRaises(RuntimeError):
                agent.validate_bootstrap_params(bad)
        no_safetensors_repo = dict(safetensors)
        no_safetensors_repo.pop("repo")
        with self.assertRaises(RuntimeError):
            agent.validate_bootstrap_params(no_safetensors_repo)


class PreStopOrderTests(unittest.TestCase):
    def _gpu(self):
        return {"name": "NVIDIA A100", "vram_mib": 81920, "vram_free_mib": 80000,
                "driver": "580", "compute_capability": "8.0"}

    def _params(self, **extra):
        params = {"repo": "o/m", "alias": "alias", "model_file": "f.gguf",
                  "mmproj_file": "", "port": 8090, "api_key": "k",
                  "llama_tag": "b13335", "context": 0, "output": 16384,
                  "format": "gguf", "backend": "llamacpp", "tunnel_mode": "ssh"}
        params.update(extra)
        return params

    def _bootstrap_started(self, stack, agent, tmp, params):
        def patch(name, *args, **kwargs):
            return stack.enter_context(mock.patch.object(agent, name, *args, **kwargs))
        patch("detect_gpu", return_value=self._gpu())
        patch("resolve_context", return_value=16384)
        patch("read_json", return_value=None)
        patch("stop_orphan_cloudflared")
        patch("port_in_use", side_effect=[True, False])
        patch("find_listener_pid", return_value=4321)
        fake_identity = {"pid": 4321, "starttime": "7", "cmdline": "llama-server"}
        patch("process_identity", return_value=fake_identity)
        tokens = ["/opt/llama-server", "-m", "/content/models/other/m/f.gguf",
                  "--port", "8090", "--alias", "otro"]
        patch("_server_cmdline_tokens", return_value=tokens)
        terminate = patch("terminate_pid", return_value=agent.TERMINATE_STOPPED)
        patch("_wait_port_free", return_value=True)
        patch("find_other_bridge_server_pids", return_value=[])
        stack.enter_context(mock.patch.object(
            agent.shutil, "disk_usage", return_value=mock.Mock(free=200 * 1024**3)))
        patch("ensure_llama", return_value=(tmp / "llama-server", tmp, {}))
        model = tmp / "f.gguf"
        model.write_bytes(b"not a real gguf")
        patch("ensure_model", return_value=model)
        patch("gguf_command", return_value=["llama-server"])
        patch("prepare_log")
        popen = stack.enter_context(mock.patch.object(
            agent.subprocess, "Popen", return_value=mock.Mock(pid=9999)))
        patch("start_log_pump")
        patch("reap_async")
        patch("wait_ready", return_value="alias")
        patch("served_context", return_value=16384)
        patch("pid_alive", return_value=True)
        patch("write_api_key_file")
        return terminate, popen

    def test_restart_stops_other_config_bridge_server(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.SERVER_LOG = tmp / "server.log"
        agent.API_KEY_FILE = tmp / ".api-key"
        agent.MODELS = tmp / "models"
        params = self._params(restart=True)
        with contextlib.ExitStack() as stack:
            terminate, popen = self._bootstrap_started(stack, agent, tmp, params)
            result = agent.action_bootstrap(params)
        self.assertFalse(result["reused"])
        terminate.assert_called_once()
        self.assertEqual(terminate.call_args.args[:2], (4321, "servidor del modelo anterior"))
        self.assertEqual(terminate.call_args.args[3], ("llama-server",))
        popen.assert_called_once()

    def test_restart_does_not_suggest_restart_for_foreign_process(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        params = self._params(restart=True)
        with mock.patch.object(agent, "detect_gpu", return_value=self._gpu()), \
                mock.patch.object(agent, "resolve_context", return_value=16384), \
                mock.patch.object(agent, "read_json", return_value=None), \
                mock.patch.object(agent, "stop_orphan_cloudflared"), \
                mock.patch.object(agent, "port_in_use", return_value=True), \
                mock.patch.object(agent, "find_listener_pid", return_value=4321), \
                mock.patch.object(agent, "process_identity",
                                  return_value={"pid": 4321, "starttime": "7"}), \
                mock.patch.object(agent, "_server_cmdline_tokens",
                                  return_value=["python", "-m", "http.server", "8090"]), \
                mock.patch.object(agent.shutil, "disk_usage",
                                  side_effect=AssertionError("no debe llegar a disco")), \
                mock.patch.object(agent, "terminate_pid") as terminate:
            with self.assertRaises(RuntimeError) as error:
                agent.action_bootstrap(params)
        message = str(error.exception)
        self.assertIn("puerto remoto", message)
        self.assertNotIn("--restart", message)
        terminate.assert_not_called()

    def test_disk_is_checked_before_stopping_previous_server(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        params = self._params()
        cfg = agent.expected_config(params, 16384)
        old = {"pid": 1234, "config": dict(cfg, port=8091, alias="viejo"),
               "instance_id": "inst", "config_hash": "x"}
        with mock.patch.object(agent, "detect_gpu", return_value=self._gpu()), \
                mock.patch.object(agent, "resolve_context", return_value=16384), \
                mock.patch.object(agent, "read_json", return_value=old), \
                mock.patch.object(agent, "stop_orphan_cloudflared"), \
                mock.patch.object(agent, "port_in_use", return_value=False), \
                mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "pid_matches", return_value=True), \
                mock.patch.object(agent, "stop_server") as stop, \
                mock.patch.object(agent, "find_other_bridge_server_pids") as others, \
                mock.patch.object(agent.shutil, "disk_usage",
                                  return_value=mock.Mock(free=1)), \
                mock.patch.object(agent, "ensure_llama",
                                  side_effect=AssertionError("no descargar")):
            with self.assertRaisesRegex(RuntimeError, "Poco espacio"):
                agent.action_bootstrap(params)
        stop.assert_not_called()
        others.assert_not_called()

    def test_disk_is_checked_before_stopping_verified_old_on_restart(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        params = self._params(restart=True)
        tokens = ["/opt/llama-server", "-m", "/content/models/o/m/f.gguf",
                  "--port", "8090", "--alias", "alias"]
        with mock.patch.object(agent, "detect_gpu", return_value=self._gpu()), \
                mock.patch.object(agent, "resolve_context", return_value=16384), \
                mock.patch.object(agent, "read_json", return_value=None), \
                mock.patch.object(agent, "stop_orphan_cloudflared") as orphan, \
                mock.patch.object(agent, "port_in_use", return_value=True), \
                mock.patch.object(agent, "find_listener_pid", return_value=4321), \
                mock.patch.object(agent, "process_identity",
                                  return_value={"pid": 4321, "starttime": "7"}), \
                mock.patch.object(agent, "_server_cmdline_tokens", return_value=tokens), \
                mock.patch.object(agent, "terminate_pid") as terminate, \
                mock.patch.object(agent.shutil, "disk_usage",
                                  return_value=mock.Mock(free=1)):
            with self.assertRaisesRegex(RuntimeError, "Poco espacio"):
                agent.action_bootstrap(params)
        terminate.assert_not_called()
        orphan.assert_not_called()

    def test_low_disk_does_not_stop_other_port_bridge_server(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        params = self._params()
        with mock.patch.object(agent, "detect_gpu", return_value=self._gpu()), \
                mock.patch.object(agent, "resolve_context", return_value=16384), \
                mock.patch.object(agent, "read_json", return_value=None), \
                mock.patch.object(agent, "stop_orphan_cloudflared"), \
                mock.patch.object(agent, "port_in_use", return_value=False), \
                mock.patch.object(agent, "find_other_bridge_server_pids",
                                  return_value=[555]), \
                mock.patch.object(agent, "terminate_pid") as terminate, \
                mock.patch.object(agent.shutil, "disk_usage",
                                  return_value=mock.Mock(free=1)), \
                mock.patch.object(agent, "ensure_llama",
                                  side_effect=AssertionError("no descargar")):
            with self.assertRaisesRegex(RuntimeError, "Poco espacio"):
                agent.action_bootstrap(params)
        terminate.assert_not_called()


class StopServerVerificationTests(unittest.TestCase):
    def _agent(self, tmp):
        agent = load_agent_module()
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.TUNNEL_STATE = tmp / "tunnel.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        agent.API_KEY_FILE.write_text("k\n", encoding="utf-8")
        return agent

    def test_stop_without_state_fails_and_preserves_api_key(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = self._agent(tmp)
        agent.STATE_PATH.write_text("{corrupto", encoding="utf-8")
        with mock.patch.object(agent, "port_in_use") as busy:
            with self.assertRaisesRegex(RuntimeError, "no se declara parado|no se pudo verificar"):
                agent.action_stop({})
        busy.assert_not_called()
        self.assertTrue(agent.API_KEY_FILE.exists())
        self.assertEqual(agent.STATE_PATH.read_text(encoding="utf-8"), "{corrupto")

    def test_action_stop_with_port_hint_and_clean_port_succeeds(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = self._agent(tmp)
        with mock.patch.object(agent, "port_in_use", return_value=False), \
                mock.patch.object(agent, "find_cloudflared_pids_for_port", return_value=[]):
            result = agent.action_stop({"port": 8090})
        self.assertTrue(result["stopped"])
        self.assertFalse(agent.API_KEY_FILE.exists())

    def test_stop_stops_orphan_cloudflared_when_pid_is_null(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = self._agent(tmp)
        state = {"pid": 123, "cloudflared_pid": None,
                 "config": {"port": 8090, "backend": "llamacpp"}}
        identity = {"starttime": "5", "cmdline": "cloudflared tunnel"}
        calls = []

        def fake_terminate(pid, label, ident=None, markers=(), grace=15, port=None):
            calls.append((pid, label, markers))
            return agent.TERMINATE_STOPPED

        with mock.patch.object(agent, "terminate_pid", side_effect=fake_terminate), \
                mock.patch.object(agent, "find_cloudflared_pids_for_port", return_value=[777]), \
                mock.patch.object(agent, "process_identity", return_value=identity):
            agent.stop_server(state)
        self.assertIn((123, "servidor del modelo", ("llama-server",)), calls)
        self.assertIn((777, "cloudflared", ("cloudflared",)), calls)
        self.assertFalse(agent.STATE_PATH.exists())
        self.assertFalse(agent.API_KEY_FILE.exists())

    def test_stop_keeps_state_if_orphan_cloudflared_cannot_stop(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = self._agent(tmp)
        state = {"pid": 123, "cloudflared_pid": None,
                 "config": {"port": 8090, "backend": "llamacpp"}}
        agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")

        def fake_terminate(pid, label, ident=None, markers=(), grace=15, port=None):
            if label == "cloudflared":
                return agent.TERMINATE_FAILED
            return agent.TERMINATE_STOPPED

        with mock.patch.object(agent, "terminate_pid", side_effect=fake_terminate), \
                mock.patch.object(agent, "find_cloudflared_pids_for_port", return_value=[777]), \
                mock.patch.object(agent, "process_identity", return_value={"cmdline": "cloudflared"}):
            with self.assertRaisesRegex(RuntimeError, "cloudflared"):
                agent.stop_server(state)
        self.assertTrue(agent.API_KEY_FILE.exists())
        self.assertTrue(agent.STATE_PATH.exists())

    def test_stop_finds_bridge_listener_when_pid_missing(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = self._agent(tmp)
        state = {"pid": None, "cloudflared_pid": None,
                 "config": {"port": 8090, "backend": "llamacpp"}}
        tokens = ["/opt/llama-server", "-m", "/content/models/o/m/f.gguf",
                  "--port", "8090", "--alias", "alias"]
        calls = []

        def fake_terminate(pid, label, ident=None, markers=(), grace=15, port=None):
            calls.append((pid, label, markers))
            return agent.TERMINATE_STOPPED

        with mock.patch.object(agent, "port_in_use", return_value=True), \
                mock.patch.object(agent, "find_listener_pid", return_value=555), \
                mock.patch.object(agent, "process_identity",
                                  return_value={"pid": 555, "starttime": "9"}), \
                mock.patch.object(agent, "_server_cmdline_tokens", return_value=tokens), \
                mock.patch.object(agent, "terminate_pid", side_effect=fake_terminate), \
                mock.patch.object(agent, "find_cloudflared_pids_for_port", return_value=[]):
            agent.stop_server(state)
        self.assertIn((555, "servidor del modelo", ("llama-server",)), calls)
        self.assertFalse(agent.API_KEY_FILE.exists())

    def test_stop_fails_if_busy_port_is_not_a_bridge_server(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = self._agent(tmp)
        state = {"pid": None, "cloudflared_pid": None,
                 "config": {"port": 8090, "backend": "llamacpp"}}
        with mock.patch.object(agent, "port_in_use", return_value=True), \
                mock.patch.object(agent, "find_listener_pid", return_value=555), \
                mock.patch.object(agent, "process_identity", return_value={"pid": 555}), \
                mock.patch.object(agent, "_server_cmdline_tokens",
                                  return_value=["python", "-m", "http.server"]), \
                mock.patch.object(agent, "terminate_pid") as terminate, \
                mock.patch.object(agent, "find_cloudflared_pids_for_port", return_value=[]):
            with self.assertRaises(RuntimeError):
                agent.stop_server(state)
        terminate.assert_not_called()
        self.assertTrue(agent.API_KEY_FILE.exists())

    def test_stop_invalid_state_port_uses_hint_port_for_tunnel_check(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = self._agent(tmp)
        state = {"pid": None, "cloudflared_pid": None,
                 "config": {"port": 0, "backend": "llamacpp"}}
        agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
        identity = {"starttime": "5", "cmdline": "cloudflared tunnel"}
        with mock.patch.object(agent, "port_in_use", return_value=False) as busy, \
                mock.patch.object(agent, "find_cloudflared_pids_for_port",
                                  return_value=[777]) as find_cf, \
                mock.patch.object(agent, "process_identity", return_value=identity), \
                mock.patch.object(agent, "terminate_pid",
                                  return_value=agent.TERMINATE_STOPPED) as terminate:
            result = agent.action_stop({"port": 8090})
        self.assertTrue(result["stopped"])
        busy.assert_called_once_with(8090)
        find_cf.assert_called_once_with(8090)
        terminate.assert_called_once()
        self.assertEqual(terminate.call_args.args[:2], (777, "cloudflared"))
        self.assertFalse(agent.API_KEY_FILE.exists())

    def test_stop_rejects_invalid_ports_without_deleting_key(self):
        for bad_port in (0, True, 0.5, 70000, "8090"):
            with self.subTest(state_port=bad_port):
                tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
                agent = self._agent(tmp)
                state = {"pid": None, "cloudflared_pid": None,
                         "config": {"port": bad_port, "backend": "llamacpp"}}
                agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
                with mock.patch.object(agent, "port_in_use") as busy, \
                        mock.patch.object(agent, "find_cloudflared_pids_for_port") as find_cf:
                    with self.assertRaisesRegex(RuntimeError, "no se pudo verificar|no se declara"):
                        agent.stop_server(state)
                busy.assert_not_called()
                find_cf.assert_not_called()
                self.assertTrue(agent.API_KEY_FILE.exists())
        for bad_hint in (0, True, 0.5, "8090"):
            with self.subTest(hint_port=bad_hint):
                tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
                agent = self._agent(tmp)
                state = {"pid": None, "cloudflared_pid": None,
                         "config": {"port": 8090, "backend": "llamacpp"}}
                agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
                with mock.patch.object(agent, "port_in_use", return_value=False), \
                        mock.patch.object(agent, "find_cloudflared_pids_for_port",
                                          return_value=[]):
                    with self.assertRaisesRegex(RuntimeError, "no se pudo verificar|no se declara"):
                        agent.stop_server(state, port_hint=bad_hint)
                self.assertTrue(agent.API_KEY_FILE.exists())

    def test_stop_verifies_state_and_different_hint_ports(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = self._agent(tmp)
        state = {"pid": None, "cloudflared_pid": None,
                 "config": {"port": 8090, "backend": "llamacpp"}}
        agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
        with mock.patch.object(agent, "_stop_port_bridge_listener",
                               return_value=None) as stop_listener, \
                mock.patch.object(agent, "find_cloudflared_pids_for_port",
                                  return_value=[]) as find_cf:
            agent.stop_server(state, port_hint=8091)
            calls = [call.args[0] for call in stop_listener.call_args_list]
            self.assertEqual(calls, [8090, 8091])
            cf_calls = [call.args[0] for call in find_cf.call_args_list]
            self.assertEqual(cf_calls, [8090, 8091])
            self.assertFalse(agent.API_KEY_FILE.exists())
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = self._agent(tmp)
        agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
        with mock.patch.object(agent, "_stop_port_bridge_listener",
                               side_effect=[None, agent.TERMINATE_FAILED]), \
                mock.patch.object(agent, "find_cloudflared_pids_for_port",
                                  return_value=[]):
            with self.assertRaises(RuntimeError):
                agent.stop_server(state, port_hint=8091)
        self.assertTrue(agent.API_KEY_FILE.exists())


class CloudflaredReconnectTests(unittest.TestCase):
    def _setup(self, agent, tmp):
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.TUNNEL_LOG = tmp / "cloudflared.log"
        agent.CLOUDFLARED_BIN = tmp / "cloudflared"
        cfg = {"port": 8090, "api_key": "k", "alias": "m"}
        state = {"pid": 1, "config": cfg, "instance_id": "inst",
                 "config_hash": agent.config_hash(cfg),
                 "cloudflared_pid": 222,
                 "cloudflared_identity": {"starttime": "7", "cmdline": "cloudflared"},
                 "tunnel_url": "https://old.trycloudflare.com"}
        agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
        return cfg, state

    def test_transient_local_failure_retries_and_reuses_tunnel(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self._setup(agent, tmp)
        with mock.patch.object(agent, "_local_server_ready",
                               side_effect=[(False, "health=None"), (True, "")]) as ready, \
                mock.patch.object(agent.time, "sleep"), \
                mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "pid_matches", return_value=True), \
                mock.patch.object(agent, "_url_works", return_value=True), \
                mock.patch.object(agent, "terminate_pid") as terminate, \
                mock.patch.object(agent, "ensure_cloudflared_bin") as ensure, \
                mock.patch.object(agent.subprocess, "Popen") as popen:
            result = agent.action_cloudflared({})
        self.assertTrue(result["reused"])
        self.assertEqual(result["tunnel_url"], "https://old.trycloudflare.com")
        self.assertEqual(ready.call_count, 2)
        terminate.assert_not_called()
        ensure.assert_not_called()
        popen.assert_not_called()

    def test_timeout_does_not_destroy_existing_tunnel(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg, state = self._setup(agent, tmp)
        with mock.patch.object(agent, "_local_server_ready",
                               return_value=(False, "health=None")) as ready, \
                mock.patch.object(agent.time, "sleep"), \
                mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "pid_matches", return_value=True), \
                mock.patch.object(agent, "terminate_pid") as terminate, \
                mock.patch.object(agent, "stop_orphan_cloudflared") as orphan, \
                mock.patch.object(agent, "ensure_cloudflared_bin") as ensure, \
                mock.patch.object(agent.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "no esta sano|se conserva el tunel"):
                agent.action_cloudflared({})
        self.assertEqual(ready.call_count, 3)
        terminate.assert_not_called()
        orphan.assert_not_called()
        ensure.assert_not_called()
        popen.assert_not_called()
        disk = json.loads(agent.STATE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(disk["cloudflared_pid"], 222)
        self.assertEqual(disk["tunnel_url"], state["tunnel_url"])

    def test_open_auth_failure_stops_existing_tunnel(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self._setup(agent, tmp)
        open_detail = "el motor no exige la API key (responde sin clave o con clave falsa)"
        with mock.patch.object(agent, "_local_server_ready",
                               return_value=(False, open_detail)) as ready, \
                mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "pid_matches", return_value=True), \
                mock.patch.object(agent, "terminate_pid",
                                  return_value=agent.TERMINATE_STOPPED) as terminate, \
                mock.patch.object(agent, "stop_orphan_cloudflared", return_value=[]), \
                mock.patch.object(agent, "ensure_cloudflared_bin") as ensure, \
                mock.patch.object(agent.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "API key|no valida"):
                agent.action_cloudflared({})
        self.assertEqual(ready.call_count, 1)
        terminate.assert_called_once()
        self.assertEqual(terminate.call_args.args[:2], (222, "cloudflared"))
        ensure.assert_not_called()
        popen.assert_not_called()
        disk = json.loads(agent.STATE_PATH.read_text(encoding="utf-8"))
        self.assertIsNone(disk["cloudflared_pid"])
        self.assertIsNone(disk["tunnel_url"])

    def test_auth_status_classifies_open_timeout_and_enforced(self):
        agent = load_agent_module()
        with mock.patch.object(agent, "http_json", return_value=(200, {}, "")) as http:
            self.assertEqual(agent._auth_status("http://127.0.0.1:1/v1", "k"), "open")
        self.assertEqual(http.call_count, 1)
        with mock.patch.object(agent, "http_json", return_value=(None, {}, "")):
            self.assertEqual(agent._auth_status("http://127.0.0.1:1/v1", "k"), "unknown")
        with mock.patch.object(agent, "http_json", return_value=(401, {}, "")):
            self.assertEqual(agent._auth_status("http://127.0.0.1:1/v1", "k"), "enforced")
        with mock.patch.object(agent, "http_json",
                               side_effect=[(401, {}, ""), (200, {}, "")]):
            self.assertEqual(agent._auth_status("http://127.0.0.1:1/v1", "k"), "open")
        self.assertFalse(agent._is_open_auth_failure("health=None"))
        self.assertFalse(agent._is_open_auth_failure(
            "no se pudo comprobar la API key (timeout o error)"))
        self.assertTrue(agent._is_open_auth_failure(
            "el motor no exige la API key (responde sin clave o con clave falsa)"))


class LockStarttimeTests(unittest.TestCase):
    def test_lock_token_stores_owner_starttime(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with mock.patch.object(ct, "_process_starttime", return_value="12345"):
            lock = tmp / "client.lock"
            with ct.file_lock(lock, timeout=1):
                raw = lock.read_text(encoding="ascii")
            self.assertEqual(raw.split(":")[4], "12345")
        agent = load_agent_module()
        with mock.patch.object(agent, "_proc_starttime", return_value="67890"):
            lock = tmp / "agent.lock"
            with agent.file_lock(lock, timeout=1):
                raw = lock.read_text(encoding="ascii")
            self.assertEqual(raw.split(":")[5], "67890")

    def test_reused_pid_with_different_starttime_is_stale(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = load_agent_module()
        cases = (
            (ct, "100", lambda pid: f"{pid}:1:abc:123:{self.owner}"),
            (agent, "100", lambda pid: f"{pid}:1:abc:123:{agent.LOCK_RUN_ID}:{self.owner}"),
        )
        for client, owner, make_token in cases:
            with self.subTest(client=client.__name__):
                self.owner = owner
                lock = tmp / f"{client.__name__}-reuse.lock"
                lock.write_text(make_token(4242), encoding="ascii")
                with mock.patch.object(
                        client, "pid_alive",
                        side_effect=lambda pid, start=None: start == "200") as alive:
                    self.assertTrue(client._lock_is_stale(lock))
                alive.assert_called_with(4242, "100")
                self.owner = "200"
                lock.write_text(make_token(4242), encoding="ascii")
                with mock.patch.object(
                        client, "pid_alive",
                        side_effect=lambda pid, start=None: start == "200"):
                    self.assertFalse(client._lock_is_stale(lock))

    def test_pid_alive_compares_starttime(self):
        agent = load_agent_module()
        with mock.patch.object(agent.os, "kill"), \
                mock.patch.object(agent, "_proc_starttime", return_value="200"):
            self.assertFalse(agent.pid_alive(4242, "100"))
            self.assertTrue(agent.pid_alive(4242, "200"))
        fake_result = mock.Mock(stdout='"4242","python.exe"\n')
        with mock.patch.object(ct.os, "name", "nt"), \
                mock.patch.object(ct, "run_capture", return_value=fake_result), \
                mock.patch.object(ct, "_process_starttime", return_value="200"):
            self.assertFalse(ct.pid_alive(4242, "100"))
            self.assertTrue(ct.pid_alive(4242, "200"))

    def test_macos_ps_starttime_is_normalized_for_lock_token(self):
        fake = mock.Mock(stdout="Sun Dec 20 12:00:00 2026\n")
        with mock.patch.object(ct, "run_capture", return_value=fake):
            value = ct._ps_starttime(4242)
        self.assertEqual(value, "Sun Dec 20 12:00:00 2026")
        key = ct._starttime_key(value)
        self.assertTrue(key)
        self.assertNotIn(":", key)
        with mock.patch.object(ct.os, "name", "posix"), \
                mock.patch.object(ct.sys, "platform", "darwin"), \
                mock.patch.object(ct, "run_capture", return_value=fake):
            self.assertEqual(ct._process_starttime(4242), value)

    def test_agent_own_pid_lock_detects_different_starttime(self):
        agent = load_agent_module()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        lock = tmp / "agent-own.lock"
        fresh = time.time()
        lock.write_text(f"{os.getpid()}:1:abc:{fresh:.6f}:{'0' * 32}:999",
                        encoding="ascii")
        with mock.patch.object(agent, "_proc_starttime", return_value="200"):
            self.assertTrue(agent._lock_is_stale(lock))
        lock.write_text(f"{os.getpid()}:1:abc:{fresh:.6f}:{'0' * 32}:200",
                        encoding="ascii")
        with mock.patch.object(agent, "_proc_starttime", return_value="200"):
            self.assertFalse(agent._lock_is_stale(lock))


@unittest.skipUnless(HAS_QT, "PySide6 no instalado")
class EffectfulTaskExpiryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.dict(
            os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1"))
        self.enterContext(mock.patch.object(studio.Studio, "poll"))
        self.enterContext(mock.patch.object(studio.Studio, "background"))
        self.enterContext(mock.patch.object(studio.cli, "load_state", return_value={}))
        self.enterContext(mock.patch.object(studio, "notification_sound"))

    def _window(self):
        w = studio.Studio()
        w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        w.show()
        self.addCleanup(w.hide)
        self.addCleanup(w.timer.stop)
        return w

    def test_effectful_kind_stays_busy_while_worker_thread_is_alive(self):
        w = self._window()
        started = threading.Event()
        release = threading.Event()

        def work():
            started.set()
            release.wait(2)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        self.addCleanup(release.set)
        self.assertTrue(started.wait(1))
        w.tasks = {"download"}
        w.task_generations = {"download": 1}
        w.task_started = {"download": time.monotonic() - studio.task_deadline("download") - 1}
        w.task_finished = {}
        w.task_threads = {"download": thread}
        self.assertFalse(w._expire_task("download"))
        self.assertIn("download", w.tasks)
        self.assertEqual(w.task_generations["download"], 1)
        self.assertFalse(REAL_STUDIO_BACKGROUND(w, "download", lambda: None))
        release.set()
        thread.join(1)
        w._task_completed("download", 1, ("resultado", 1.0))
        self.assertNotIn("download", w.tasks)
        self.assertEqual(w.task_generations["download"], 2)

    def test_non_effectful_kind_can_expire_with_thread_alive(self):
        w = self._window()
        release = threading.Event()
        thread = threading.Thread(target=release.wait, args=(2,), daemon=True)
        thread.start()
        self.addCleanup(release.set)
        w.tasks = {"catalog"}
        w.task_generations = {"catalog": 1}
        w.task_started = {"catalog": time.monotonic() - studio.task_deadline("catalog") - 1}
        w.task_finished = {}
        w.task_threads = {"catalog": thread}
        self.assertTrue(w._expire_task("catalog"))
        self.assertNotIn("catalog", w.tasks)
        self.assertEqual(w.task_generations["catalog"], 2)


class GrabOrderTests(unittest.TestCase):
    def test_max_wait_bounds_current_attempt_timeout(self):
        clock = [1000.0]
        calls = []

        def fake_stream(cmd, **kwargs):
            calls.append(kwargs.get("timeout"))
            clock[0] += 20.0
            return 1, "HTTP 412 Too Many Requests"

        with mock.patch.object(ct, "colab_exe", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "colab_command", return_value=["colab"]), \
                mock.patch.object(ct.time, "monotonic", side_effect=lambda: clock[0]), \
                mock.patch.object(ct.time, "sleep",
                                  side_effect=lambda s: clock.__setitem__(0, clock[0] + s)), \
                mock.patch.object(ct, "run_stream", side_effect=fake_stream):
            with self.assertRaisesRegex(ct.ToolError, "agotado"):
                ct.portable_grab("s", "A100,H100", 60, "50s", False)
        # 50 s menos los 20 de la primera peticion y la pausa entre peticiones.
        self.assertEqual(calls, [50, 30 - ct.GRAB_REQUEST_SPACING])

    def test_ambiguous_grab_does_not_request_another_gpu_if_sessions_fails(self):
        with mock.patch.object(ct, "colab_exe", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "colab_command", return_value=["colab"]), \
                mock.patch.object(ct, "run_stream",
                                  return_value=(1, "ReadTimeout: timed out")) as run, \
                mock.patch.object(ct, "get_sessions",
                                  side_effect=ct.ToolError("sin conexion")):
            with self.assertRaisesRegex(ct.ToolError, "No se pudo confirmar|doble sesion"):
                ct.portable_grab("s", "A100,H100", 60, "1h", False)
        self.assertEqual(run.call_count, 1)

    def test_ambiguous_grab_bounds_sessions_timeout_to_remaining(self):
        clock = [100.0]

        def fake_stream(cmd, **kwargs):
            clock[0] += 17.5
            return 1, "ReadTimeout: timed out"

        with mock.patch.object(ct, "colab_exe", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "colab_command", return_value=["colab"]), \
                mock.patch.object(ct.time, "monotonic", side_effect=lambda: clock[0]), \
                mock.patch.object(ct, "run_stream", side_effect=fake_stream), \
                mock.patch.object(ct, "get_sessions",
                                  return_value={"s": {"hardware": "A100"}}) as sessions:
            self.assertEqual(ct.portable_grab("s", "A100", 60, "30s", False), "A100")
        sessions.assert_called_once()
        self.assertAlmostEqual(sessions.call_args.kwargs.get("timeout"), 12.5)
        self.assertLessEqual(sessions.call_args.kwargs.get("timeout"), 12.5)

    def test_ambiguous_grab_exhausted_wait_does_not_query_sessions_or_retry(self):
        clock = [100.0]

        def fake_stream(cmd, **kwargs):
            clock[0] += 30.0
            return 1, "ReadTimeout: timed out"

        with mock.patch.object(ct, "colab_exe", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "colab_command", return_value=["colab"]), \
                mock.patch.object(ct.time, "monotonic", side_effect=lambda: clock[0]), \
                mock.patch.object(ct, "run_stream", side_effect=fake_stream) as run, \
                mock.patch.object(ct, "get_sessions") as sessions:
            with self.assertRaisesRegex(ct.ToolError, "agoto el tiempo|no se pudo confirmar"):
                ct.portable_grab("s", "A100,H100", 60, "30s", False)
        self.assertEqual(run.call_count, 1)
        sessions.assert_not_called()

    def test_get_sessions_timeout_is_bounded_by_caller(self):
        with mock.patch.object(ct, "colab_command", return_value=["colab"]), \
                mock.patch.object(ct, "colab_env", return_value={}), \
                mock.patch.object(ct, "run_stream", return_value=(0, "")) as run:
            ct.get_sessions(Path("colab"), echo=False, timeout=12.5)
            self.assertEqual(run.call_args.kwargs["timeout"], 12.5)
            ct.get_sessions(Path("colab"), echo=False, timeout=9999)
            self.assertEqual(run.call_args.kwargs["timeout"], ct.SESSION_TIMEOUT)
            ct.get_sessions(Path("colab"))
            self.assertEqual(run.call_args.kwargs["timeout"], ct.SESSION_TIMEOUT)


if __name__ == "__main__":
    unittest.main()
