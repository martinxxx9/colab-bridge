"""Pruebas offline de la auditoria 1.5.5, parte 1."""

import contextlib
import importlib.util
import json
import os
import sys
import tempfile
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


if __name__ == "__main__":
    unittest.main()
