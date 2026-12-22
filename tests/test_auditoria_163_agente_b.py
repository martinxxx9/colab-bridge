import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import backends

ROOT = Path(__file__).resolve().parent.parent


def load_agent():
    spec = importlib.util.spec_from_file_location(
        "remote_agent_audit163_b", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SafetensorsDiscardTests(unittest.TestCase):
    def test_discards_empty_and_tiny_files_without_manifest(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        good = b"x" * (1024 * 1024)
        (tmp / "good.safetensors").write_bytes(good)
        (tmp / "tiny.safetensors").write_bytes(b"x" * 10)
        (tmp / "empty.json").write_bytes(b"")
        (tmp / "config.json").write_bytes(b'{"model_type": "qwen3"}')
        removed = agent._discard_bad_safetensors(
            tmp,
            ["good.safetensors", "tiny.safetensors", "empty.json", "config.json"],
            [], [])
        self.assertEqual(removed, ["tiny.safetensors", "empty.json"])
        self.assertTrue((tmp / "good.safetensors").is_file())
        self.assertTrue((tmp / "config.json").is_file())
        self.assertFalse((tmp / "tiny.safetensors").exists())
        self.assertFalse((tmp / "empty.json").exists())

    def test_discards_zero_byte_file_with_sizes(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (tmp / "a.safetensors").write_bytes(b"")
        self.assertEqual(agent._discard_bad_safetensors(
            tmp, ["a.safetensors"], [1024], [""]), ["a.safetensors"])
        self.assertFalse((tmp / "a.safetensors").exists())


class ToolsSupportedAdoptionTests(unittest.TestCase):
    def _cfg(self, agent, architecture, model_type, repo):
        params = {
            "format": "safetensors", "backend": "vllm", "repo": repo,
            "model_file": "a.safetensors", "model_files": ["a.safetensors"],
            "mmproj_file": "", "alias": "alias", "context": 16384,
            "output": 16384, "port": 8090, "api_key": "k",
            "llama_tag": "b13489", "architecture": architecture,
            "model_type": model_type,
        }
        return agent.expected_config(params, 16384)

    def _adopt(self, agent, cfg):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        identity = {"pid": 4321, "starttime": "99",
                    "cmdline": "vllm serve /content/models/o/m"}
        gpu = {"name": "NVIDIA A100", "vram_mib": 81920, "vram_free_mib": 80000,
               "driver": "580", "compute_capability": "8.0"}
        with mock.patch.object(agent, "server_health", return_value=(True, 200, {})), \
                mock.patch.object(agent, "served_model_ids", return_value=["alias"]), \
                mock.patch.object(agent, "_served_context_value", return_value=None), \
                mock.patch.object(agent, "_model_context_value", return_value=16384), \
                mock.patch.object(agent, "find_listener_pid", return_value=4321), \
                mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "process_identity", return_value=identity), \
                mock.patch.object(agent, "_looks_like_expected_server", return_value=True), \
                mock.patch.object(agent, "stop_orphan_cloudflared"):
            result = agent.adopt_running_server(cfg, 16384, 16384, gpu)
        self.assertIsNotNone(result)
        saved = json.loads(agent.STATE_PATH.read_text(encoding="utf-8"))
        return result, saved

    def test_adoption_marks_tools_unsupported_without_parser(self):
        agent = load_agent()
        cfg = self._cfg(agent, "Gemma3ForCausalLM", "gemma3", "org/Gemma-3-12B")
        result, saved = self._adopt(agent, cfg)
        self.assertIs(result["tools_supported"], False)
        self.assertIs(saved["tools_supported"], False)

    def test_adoption_keeps_tools_supported_with_verified_parser(self):
        agent = load_agent()
        cfg = self._cfg(agent, "Qwen3ForCausalLM", "qwen3", "org/Qwen3-8B")
        result, saved = self._adopt(agent, cfg)
        self.assertIs(result["tools_supported"], True)
        self.assertIs(saved["tools_supported"], True)

    def test_bootstrap_result_recomputes_tools_supported_for_legacy_state(self):
        agent = load_agent()
        cases = [
            ("Gemma3ForCausalLM", "gemma3", "org/Gemma-3-12B", False),
            ("Qwen3ForCausalLM", "qwen3", "org/Qwen3-8B", True),
        ]
        for architecture, model_type, repo, expected in cases:
            with self.subTest(model_type=model_type):
                cfg = self._cfg(agent, architecture, model_type, repo)
                state = {"config": cfg, "pid": 1, "instance_id": "i",
                         "config_hash": "h", "gpu": "GPU", "vram_mib": 4096}
                result = agent.bootstrap_result(state, "alias", 16384, 16384, True)
                self.assertIs(result["tools_supported"], expected)
                state["tools_supported"] = False
                result = agent.bootstrap_result(state, "alias", 16384, 16384, True)
                self.assertIs(result["tools_supported"], False)


class StopServerRaceTests(unittest.TestCase):
    def _agent(self, tmp):
        agent = load_agent()
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.API_KEY_FILE = tmp / ".api-key"
        agent.API_KEY_FILE.write_text("k\n", encoding="utf-8")
        return agent

    def test_vanished_orphan_cloudflared_does_not_block_stop(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = self._agent(tmp)
        state = {"pid": None, "cloudflared_pid": None,
                 "config": {"port": 8090, "backend": "llamacpp"}}
        agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
        with mock.patch.object(agent, "port_in_use", return_value=False), \
                mock.patch.object(agent, "find_cloudflared_pids_for_port",
                                  return_value=[777]), \
                mock.patch.object(agent, "process_identity", return_value=None), \
                mock.patch.object(agent, "pid_alive", return_value=False):
            self.assertTrue(agent.stop_server(state))
        self.assertFalse(agent.STATE_PATH.exists())
        self.assertFalse(agent.API_KEY_FILE.exists())

    def test_live_cloudflared_without_identity_still_blocks_stop(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = self._agent(tmp)
        state = {"pid": None, "cloudflared_pid": None,
                 "config": {"port": 8090, "backend": "llamacpp"}}
        agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
        with mock.patch.object(agent, "port_in_use", return_value=False), \
                mock.patch.object(agent, "find_cloudflared_pids_for_port",
                                  return_value=[777]), \
                mock.patch.object(agent, "process_identity", return_value=None), \
                mock.patch.object(agent, "pid_alive", return_value=True):
            with self.assertRaises(RuntimeError):
                agent.stop_server(state)
        self.assertTrue(agent.STATE_PATH.exists())
        self.assertTrue(agent.API_KEY_FILE.exists())

    def test_port_listener_that_vanished_does_not_block_stop(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = self._agent(tmp)
        state = {"pid": None, "cloudflared_pid": None,
                 "config": {"port": 8090, "backend": "llamacpp"}}
        agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
        with mock.patch.object(agent, "port_in_use", side_effect=[True, False]), \
                mock.patch.object(agent, "find_listener_pid", return_value=None), \
                mock.patch.object(agent, "find_cloudflared_pids_for_port",
                                  return_value=[]):
            self.assertTrue(agent.stop_server(state))
        self.assertFalse(agent.STATE_PATH.exists())

    def test_unknown_listener_on_busy_port_still_blocks_stop(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent = self._agent(tmp)
        state = {"pid": None, "cloudflared_pid": None,
                 "config": {"port": 8090, "backend": "llamacpp"}}
        agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
        with mock.patch.object(agent, "port_in_use", return_value=True), \
                mock.patch.object(agent, "find_listener_pid", return_value=555), \
                mock.patch.object(agent, "process_identity", return_value=None), \
                mock.patch.object(agent, "find_cloudflared_pids_for_port",
                                  return_value=[]):
            with self.assertRaises(RuntimeError):
                agent.stop_server(state)
        self.assertTrue(agent.API_KEY_FILE.exists())


class CloudflaredOrphanTests(unittest.TestCase):
    def test_new_tunnel_stops_orphans_before_spawning(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK = tmp
        agent.STATE_PATH = tmp / "server.json"
        agent.TUNNEL_LOG = tmp / "cloudflared.log"
        agent.CLOUDFLARED_BIN = tmp / "cloudflared"
        cfg = {"port": 8090, "api_key": "k", "alias": "m"}
        state = {"pid": 1, "config": cfg, "instance_id": "inst",
                 "config_hash": agent.config_hash(cfg),
                 "cloudflared_pid": None, "tunnel_url": None}
        agent.STATE_PATH.write_text(json.dumps(state), encoding="utf-8")
        events = []
        proc = mock.Mock(pid=222)

        def fake_popen(*_args, **_kwargs):
            events.append(("popen", 0))
            agent.TUNNEL_LOG.write_text(
                "INF |  https://nuevo.trycloudflare.com  |\n", encoding="utf-8")
            return proc

        with mock.patch.object(agent, "_local_server_ready", return_value=(True, "")), \
                mock.patch.object(agent, "stop_orphan_cloudflared",
                                  side_effect=lambda port: events.append(("orphan", port))), \
                mock.patch.object(agent, "ensure_cloudflared_bin",
                                  side_effect=lambda: (events.append(("ensure", 0)),
                                                       agent.CLOUDFLARED_BIN)[1]), \
                mock.patch.object(agent, "prepare_log"), \
                mock.patch.object(agent.subprocess, "Popen", side_effect=fake_popen), \
                mock.patch.object(agent, "start_log_pump"), \
                mock.patch.object(agent, "reap_async"), \
                mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "process_identity",
                                  return_value={"starttime": "1", "cmdline": "cloudflared"}), \
                mock.patch.object(agent, "_wait_url_works", return_value=True):
            result = agent.action_cloudflared({})
        self.assertEqual(result["tunnel_url"], "https://nuevo.trycloudflare.com")
        self.assertEqual(events[0], ("orphan", 8090))
        self.assertLess(events.index(("orphan", 8090)), events.index(("popen", 0)))
        self.assertLess(events.index(("orphan", 8090)), events.index(("ensure", 0)))


class ApiKeyFileTests(unittest.TestCase):
    def test_write_api_key_file_unlinks_symlink_before_create(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.API_KEY_FILE = tmp / ".api-key"
        agent.API_KEY_FILE.write_text("vieja-clave\n", encoding="utf-8")
        with mock.patch.object(Path, "is_symlink", return_value=True), \
                mock.patch.object(Path, "unlink", autospec=True) as unlink:
            agent.write_api_key_file("clave-nueva")
        unlink.assert_called_once_with(agent.API_KEY_FILE)
        self.assertEqual(agent.API_KEY_FILE.read_text(encoding="utf-8"),
                         "clave-nueva\n")

    def test_write_api_key_file_does_not_follow_symlink_target(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        victim = tmp / "victima.txt"
        victim.write_text("original", encoding="utf-8")
        link = tmp / ".api-key"
        try:
            os.symlink(victim, link)
        except (OSError, NotImplementedError, AttributeError):
            self.skipTest("el entorno no permite crear enlaces simbolicos")
        agent.API_KEY_FILE = link
        agent.write_api_key_file("clave-secreta")
        self.assertEqual(victim.read_text(encoding="utf-8"), "original")
        self.assertFalse(link.is_symlink())
        self.assertEqual(link.read_text(encoding="utf-8"), "clave-secreta\n")


class BackendParityTests(unittest.TestCase):
    def test_model_types_matching_verified_architectures_are_accepted(self):
        for model_type in ("qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe",
                           "mistral3", "pixtral", "deepseek_v32"):
            with self.subTest(model_type=model_type):
                self.assertEqual(
                    backends.choose_backend("safetensors", "", model_type)[0],
                    "vllm")
        self.assertEqual(
            backends.choose_backend("safetensors", "", "qwen3_5"),
            ("", "unknown-architecture"))

    def test_duplicated_agent_constants_match_backends(self):
        agent = load_agent()
        for name in ("MEMORY_UTILIZATION", "KV_CACHE_FACTORS", "MISTRAL_FORK_REPO",
                     "MISTRAL_FORK_WHEEL_COMMIT", "VLLM_VERSION", "TORCH_VERSION",
                     "FLASHINFER_VERSION", "HF_HUB_VERSION", "HF_XET_VERSION",
                     "SETUPTOOLS_VERSION", "SETUPTOOLS_RUST_VERSION",
                     "MISTRAL_COMMON_VERSION", "HF_HUB_PINS", "VLLM_PINS",
                     "MISTRAL_FORK_BUILD_PINS", "MISTRAL_FORK_RUNTIME_PINS"):
            with self.subTest(name=name):
                self.assertEqual(getattr(agent, name), getattr(backends, name))
        self.assertEqual(agent.BACKEND_COMPUTE_CAPABILITIES["vllm-mistral-fork"],
                         backends.BACKENDS["vllm-mistral-fork"].compute_capabilities)
        self.assertEqual(agent.BACKEND_MIN_VRAM_GIB["vllm-mistral-fork"],
                         backends.BACKENDS["vllm-mistral-fork"].min_vram_gib)
        for name, (cc, _vram) in backends.KNOWN_GPUS.items():
            self.assertEqual(agent.KNOWN_GPU_CC[name], cc)

    def test_nemochonk_manifest_matches_catalog_sizes(self):
        catalog = json.loads((ROOT / "catalog_safetensors.json").read_text(encoding="utf-8"))
        row = next(item for item in catalog
                   if item["repo"] == backends.NEMOCHONK_REPO)
        self.assertEqual(tuple(row["files"]), backends.NEMOCHONK_FILES)
        self.assertEqual(tuple(row["file_sizes"]),
                         tuple(size for _name, size in backends.NEMOCHONK_SHARDS)
                         + (5169469, 3908, 33528416))
        self.assertEqual(backends.NEMOCHONK_DOWNLOAD_BYTES, sum(row["file_sizes"]))


if __name__ == "__main__":
    unittest.main()
