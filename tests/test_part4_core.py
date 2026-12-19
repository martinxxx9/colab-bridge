"""Offline tests for Part 4: models/agent/CLI contracts, i18n, persistence and critical paths."""
import ast
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import bridge
import colab_t3 as cli
import galician
import models

ROOT = Path(__file__).resolve().parent.parent


def load_agent():
    spec = importlib.util.spec_from_file_location("remote_agent_part4", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def siblings(files):
    return {"siblings": [{"rfilename": name, "size": size} for name, size in files]}


class ModelContractTests(unittest.TestCase):
    def test_external_safetensors_vision_from_config_and_architecture(self):
        files = [("model-00001-of-00002.safetensors", 4 * 2**30),
                 ("model-00002-of-00002.safetensors", 4 * 2**30),
                 ("config.json", 1000), ("tokenizer.json", 2000)]
        data = siblings(files)
        data["config"] = {"architectures": ["Qwen3VLForConditionalGeneration"],
                          "model_type": "qwen3_vl", "max_position_embeddings": 131072}
        with mock.patch.object(models, "hf_json", return_value=data):
            model = models.search("org/qwen3-vl")[0]
        self.assertEqual(model.backend, "vllm")
        self.assertTrue(model.vision)
        self.assertTrue(model.reasoning)
        self.assertEqual(model.reasoning_parser, "qwen3")

        data["config"] = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}
        with mock.patch.object(models, "hf_json", return_value=data):
            text_only = models.search("org/qwen3")[0]
        self.assertFalse(text_only.vision)

        # config.json descargado aparte (la API no trae config): manda vision_config.
        data["config"] = {}
        with mock.patch.object(models, "hf_json", return_value=data), \
                mock.patch.object(models, "hf_file_json", return_value={
                    "architectures": ["Qwen2_5_VLForConditionalGeneration"],
                    "model_type": "qwen2_5_vl", "vision_config": {"depth": 32}}):
            from_config = models.search("org/qwen-vl")[0]
        self.assertTrue(from_config.vision)

        # Mistral3 puede declarar vision_config solo en config.json.
        data["config"] = {"architectures": ["Mistral3ForCausalLM"], "model_type": "mistral3"}
        with mock.patch.object(models, "hf_json", return_value=data), \
                mock.patch.object(models, "hf_file_json", return_value={
                    "architectures": ["Mistral3ForCausalLM"], "model_type": "mistral3",
                    "vision_config": {"depth": 24}}) as fetch:
            mistral3 = models.search("org/mistral3")[0]
        self.assertTrue(mistral3.vision)
        fetch.assert_called_once_with("org/mistral3", "config.json")

    def test_vision_helper_flags_nested_vision_config(self):
        self.assertTrue(models.config_vision({"text_config": {"vision_config": {}}}, "Mistral3ForCausalLM"))
        self.assertTrue(models.config_vision({"vision_config": {"hidden_size": 1024}}, "Custom"))
        self.assertFalse(models.config_vision({"model_type": "qwen3"}, "Qwen3ForCausalLM"))

    def test_sampling_and_reasoning_metadata_per_model(self):
        catalog = list(models.catalog("Q4_K_M"))
        coder = next(m for m in catalog if m.repo == "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF")
        reasoning = next(m for m in catalog if m.repo == "unsloth/Qwen3-8B-GGUF")
        nemochonk = next(m for m in catalog if m.backend == "vllm-mistral-fork")
        self.assertAlmostEqual(coder.temperature, 0.7)
        self.assertAlmostEqual(coder.top_p, 0.8)
        self.assertEqual(coder.top_k, 20)
        self.assertFalse(coder.reasoning)
        self.assertAlmostEqual(reasoning.temperature, 0.6)
        self.assertAlmostEqual(reasoning.top_p, 0.95)
        self.assertTrue(reasoning.reasoning)
        self.assertEqual(nemochonk.category, "General")
        self.assertTrue(nemochonk.reasoning)
        self.assertEqual(nemochonk.reasoning_parser, "mistral")
        self.assertAlmostEqual(nemochonk.temperature, 1.0)
        self.assertAlmostEqual(nemochonk.top_p, 1.0)
        self.assertAlmostEqual(nemochonk.min_p, 0.005)

    def test_categories_normalized_and_unknown_preserved(self):
        catalogs = list(models.catalog("Q4_K_M"))
        self.assertIn("Coding", {m.category for m in catalogs})
        self.assertNotIn("Programación", {m.category for m in catalogs})
        self.assertEqual(models.normalize_category("Programación"), "Coding")
        self.assertEqual(models.normalize_category("razonamiento"), "Reasoning")
        self.assertEqual(models.normalize_category("General"), "General")
        self.assertEqual(models.normalize_category("Audio"), "Audio")

    def test_safetensors_catalog_is_cached_until_atomic_update(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "catalog_safetensors.json"
            row = {"name": "Test", "repo": "org/model", "files": ["a.safetensors"],
                   "size_gib": 2, "category": "General", "backend": "vllm"}
            path.write_text(json.dumps([row]), encoding="utf-8")
            models._safetensors_rows.cache_clear()
            with mock.patch.object(models.json, "loads", wraps=json.loads) as parse:
                self.assertEqual(len(list(models.safetensors_catalog(path))), 1)
                self.assertEqual(len(list(models.safetensors_catalog(path))), 1)
                self.assertEqual(parse.call_count, 1)
                copy = path.with_suffix(".tmp")
                row = dict(row, name="Updated")
                copy.write_text(json.dumps([row]), encoding="utf-8")
                stamp = path.stat().st_mtime_ns
                os.utime(copy, ns=(stamp, stamp))
                copy.replace(path)
                self.assertEqual(next(models.safetensors_catalog(path)).name, "Updated")
                self.assertEqual(parse.call_count, 2)

    def test_model_args_carry_context_limit_sampling_and_reasoning(self):
        catalog = list(models.catalog("Q4_K_M"))
        coder = next(m for m in catalog if m.repo == "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF")
        opts = cli.resolve_up_options(cli.build_parser().parse_args(coder.args(32768, True)), {})
        self.assertEqual(opts["context_limit"], 131072)
        self.assertAlmostEqual(opts["temperature"], 0.7)
        self.assertAlmostEqual(opts["top_p"], 0.8)
        self.assertEqual(opts["top_k"], 20)
        self.assertFalse(opts["reasoning"])
        reasoning = next(m for m in catalog if m.repo == "unsloth/Qwen3-8B-GGUF")
        opts2 = cli.resolve_up_options(cli.build_parser().parse_args(reasoning.args(8192, False)), {})
        self.assertTrue(opts2["reasoning"])
        self.assertEqual(opts2["reasoning_parser"], "qwen3")
        self.assertAlmostEqual(opts2["temperature"], 0.6)


class AgentContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = load_agent()

    def test_gguf_context_is_capped_to_model_limit_in_auto_and_cli(self):
        params = {"format": "gguf", "model_file": "Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
                  "context": 0, "context_limit": 32768}
        gpu = {"name": "NVIDIA A100", "vram_mib": 81920}
        self.assertEqual(self.agent.resolve_context(params, gpu), 32768)
        self.assertEqual(self.agent.resolve_context(dict(params, context=131072), gpu), 32768)
        self.assertEqual(self.agent.resolve_context(dict(params, context=8192), gpu), 8192)
        # El CLI sin --context-limit toma el limite del catalogo local.
        args = cli.build_parser().parse_args([
            "up", "--repo", "bartowski/Qwen2.5-Coder-32B-Instruct-GGUF",
            "--model-file", "Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
            "--context", "131072"])
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["context_limit"], 32768)
        params2 = {"format": "gguf", "model_file": opts["model_file"],
                   "context": opts["context_requested"], "context_limit": opts["context_limit"]}
        self.assertEqual(self.agent.resolve_context(params2, gpu), 32768)

    def test_gguf_command_imposes_output_cap_and_sampling(self):
        cmd = self.agent.gguf_command(
            "llama-server", ["/models/main.gguf"], None, 8192, 8090, "k", "m",
            output=2048, sampling={"temperature": 0.7, "top_p": 0.8, "top_k": 20},
            reasoning=True)
        self.assertEqual(cmd[cmd.index("-n") + 1], "2048")
        self.assertEqual(cmd[cmd.index("--temp") + 1], "0.7")
        self.assertEqual(cmd[cmd.index("--top-p") + 1], "0.8")
        self.assertEqual(cmd[cmd.index("--top-k") + 1], "20")
        self.assertEqual(cmd[cmd.index("--reasoning-format") + 1], "deepseek")
        self.assertNotIn("--parallel", cmd)

    def test_vllm_generic_has_tool_and_reasoning_parser_and_output_cap(self):
        cmd = self.agent.serve_command(
            "vllm", "/models/m", "alias", 8090, "k", 32768, output=4096,
            architecture="Qwen3ForCausalLM", reasoning_parser="qwen3")
        self.assertIn("--tool-call-parser", cmd)
        self.assertEqual(cmd[cmd.index("--tool-call-parser") + 1], "hermes")
        self.assertEqual(cmd[cmd.index("--reasoning-parser") + 1], "qwen3")
        override = json.loads(cmd[cmd.index("--override-generation-config") + 1])
        self.assertEqual(override["max_new_tokens"], 4096)
        self.assertNotIn("temperature", override)
        self.assertNotIn("--trust-remote-code", cmd)

    def test_vllm_fork_carries_sampling_and_output_cap(self):
        cmd = self.agent.serve_command(
            "vllm-mistral-fork", "/models/m", "alias", 8090, "k", 524288,
            output=16384, sampling={"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        override = json.loads(cmd[cmd.index("--override-generation-config") + 1])
        self.assertEqual(override["max_new_tokens"], 16384)
        self.assertEqual(override["temperature"], 1.0)
        self.assertEqual(override["top_p"], 1.0)
        self.assertEqual(override["min_p"], 0.005)
        self.assertEqual(cmd[cmd.index("--reasoning-parser") + 1], "mistral")
        self.assertEqual(cmd[cmd.index("--tool-call-parser") + 1], "mistral")

    def test_expected_config_tracks_new_engine_knobs(self):
        params = {"repo": "o/m", "alias": "m", "model_file": "f.gguf", "mmproj_file": "",
                  "port": 8090, "api_key": "k", "format": "gguf", "context_limit": 32768,
                  "output": 4096, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                  "reasoning": True, "reasoning_parser": "qwen3"}
        cfg = self.agent.expected_config(params, 32768)
        self.assertEqual(cfg["context_limit"], 32768)
        self.assertEqual(cfg["output"], 4096)
        self.assertEqual(cfg["temperature"], 0.7)
        self.assertEqual(cfg["top_p"], 0.8)
        self.assertEqual(cfg["top_k"], 20)
        self.assertTrue(cfg["reasoning"])
        self.assertEqual(cfg["reasoning_parser"], "qwen3")

    def test_cloudflared_full_action_offline(self):
        agent = self.agent
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            agent.WORK = base / "work"
            agent.WORK.mkdir()
            agent.CLOUDFLARED_BIN = base / "cloudflared"
            agent.CLOUDFLARED_BIN.write_bytes(b"bin")
            agent.TUNNEL_LOG = agent.WORK / "cloudflared.log"
            agent.STATE_PATH = agent.WORK / "server.json"
            agent.write_json(agent.STATE_PATH, {
                "config": {"port": 8090, "api_key": "k"}, "pid": 111,
                "cloudflared_pid": None, "tunnel_url": None})
            proc = mock.Mock(pid=222)
            with mock.patch.object(agent.subprocess, "Popen", return_value=proc) as popen, \
                    mock.patch.object(agent, "pid_alive", return_value=True), \
                    mock.patch.object(agent, "_cloudflared_url", return_value="https://demo.trycloudflare.com"), \
                    mock.patch.object(agent, "_url_works", return_value=True):
                result = agent.action_cloudflared({})
            self.assertEqual(result["tunnel_url"], "https://demo.trycloudflare.com")
            self.assertFalse(result["reused"])
            popen.assert_called_once()
            state = agent.read_json(agent.STATE_PATH)
            self.assertEqual(state["cloudflared_pid"], 222)
            self.assertEqual(state["tunnel_url"], "https://demo.trycloudflare.com")
            # Reutiliza un tunel cloudflared sano.
            with mock.patch.object(agent, "pid_alive", return_value=True), \
                    mock.patch.object(agent, "_url_works", return_value=True):
                again = agent.action_cloudflared({})
            self.assertTrue(again["reused"])

    def test_ensure_model_gguf_downloads_and_reuses(self):
        agent = self.agent
        with tempfile.TemporaryDirectory() as tmp:
            agent.MODELS = Path(tmp) / "models"
            hub = mock.Mock()

            def fake_download(repo_id, filename, local_dir):
                path = Path(local_dir) / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"GGUF" + b"x" * (2 * 1024 * 1024))
                return str(path)

            hub.hf_hub_download.side_effect = fake_download
            with mock.patch.object(agent, "ensure_hf_hub", return_value=hub):
                path = agent.ensure_model("org/model", "m.gguf")
            self.assertTrue(path.is_file())
            hub.hf_hub_download.assert_called_once_with(
                repo_id="org/model", filename="m.gguf", local_dir=str(agent.MODELS / "org/model"))

    def test_fresh_bootstrap_saves_state_and_uses_engine_limits(self):
        agent = self.agent
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            agent.WORK = base / "work"
            agent.MODELS = base / "models"
            agent.DOWNLOADS = agent.WORK / "downloads"
            agent.STATE_PATH = agent.WORK / "server.json"
            agent.SERVER_LOG = agent.WORK / "llama-server.log"
            model = base / "m.gguf"
            model.write_bytes(b"GGUF" + b"x" * 100)
            gpu = {"name": "NVIDIA A100", "vram_mib": 81920, "driver": "580", "compute_capability": "8.0"}
            params = {"action": "bootstrap", "format": "gguf", "repo": "org/model",
                      "model_file": "m.gguf", "mmproj_file": "", "alias": "alias",
                      "context": 0, "context_limit": 32768, "output": 8192,
                      "port": 8090, "api_key": "k", "llama_tag": "test",
                      "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                      "reasoning": True, "reasoning_parser": "qwen3"}
            proc = mock.Mock(pid=4321)
            with mock.patch.object(agent, "detect_gpu", return_value=gpu), \
                    mock.patch.object(agent, "ensure_llama", return_value=(base / "llama-server", base, {})), \
                    mock.patch.object(agent, "ensure_model", return_value=model), \
                    mock.patch.object(agent, "port_in_use", return_value=False), \
                    mock.patch.object(agent.subprocess, "Popen", return_value=proc) as popen, \
                    mock.patch.object(agent, "wait_ready", return_value="alias"), \
                    mock.patch.object(agent, "served_context", return_value=32768), \
                    mock.patch.object(agent.shutil, "disk_usage", return_value=mock.Mock(free=200 * 1024**3)), \
                    mock.patch.object(agent, "pid_alive", return_value=True), \
                    mock.patch.object(agent, "read_json", return_value=None):
                result = agent.action_bootstrap(params)
            self.assertFalse(result["reused"])
            self.assertEqual(result["context"], 32768)
            self.assertEqual(result["output"], 8192)
            cmd = popen.call_args.args[0]
            self.assertEqual(cmd[cmd.index("-c") + 1], "32768")
            self.assertEqual(cmd[cmd.index("-n") + 1], "8192")
            self.assertEqual(cmd[cmd.index("--reasoning-format") + 1], "deepseek")
            saved = json.loads(agent.STATE_PATH.read_text(encoding="utf-8"))
            self.assertEqual(saved["pid"], 4321)
            self.assertEqual(saved["config"]["context_limit"], 32768)
            self.assertEqual(saved["config"]["reasoning"], True)


class CliContractTests(unittest.TestCase):
    def test_smoke_chat_accepts_content_list(self):
        body = {"choices": [{"message": {"content": [{"type": "text", "text": "OK"}]}}]}
        with mock.patch.object(cli, "http_json", return_value=(200, body, "")):
            good, detail = cli.smoke_chat("http://localhost", "k", "m")
        self.assertTrue(good, detail)

    def test_test_tools_accepts_dict_and_string_arguments(self):
        for arguments in ({"valor": 7}, '{"valor": 7}'):
            body = {"choices": [{"message": {"tool_calls": [
                {"function": {"name": "eco", "arguments": arguments}}]}}]}
            with mock.patch.object(cli, "http_json", return_value=(200, body, "")):
                self.assertTrue(cli.test_tools("http://localhost", "k", "m"))
        bad = {"choices": [{"message": {"tool_calls": [{"function": {"name": "eco", "arguments": "not json"}}]}}]}
        with mock.patch.object(cli, "http_json", return_value=(200, bad, "")):
            self.assertFalse(cli.test_tools("http://localhost", "k", "m"))

    def test_cli_log_is_spanish_only(self):
        self.assertEqual(cli.CLI_LANG, "es")
        for text in ("Solicitando A100...", "Sesion de Colab lista.", "ERROR: fallo"):
            self.assertEqual(cli._localize(text), text)

    def test_provider_entry_declares_reasoning_and_options(self):
        entry = cli.build_provider_entry(
            base_url="http://127.0.0.1:18080/v1", api_key="k", model_key="m",
            served_model_id="m", display_name="M", context=4096, output=1024,
            has_vision=True, has_reasoning=True,
            sampling={"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "top_k": 20})
        model = entry["models"]["m"]
        self.assertTrue(model["reasoning"])
        self.assertTrue(model["capabilities"]["reasoning"])
        self.assertEqual(model["options"], {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.005})
        plain = cli.build_provider_entry(
            base_url="http://x", api_key="k", model_key="m", served_model_id="m",
            display_name="M", context=4096, output=1024, has_vision=False)
        self.assertNotIn("reasoning", plain["models"]["m"])
        self.assertNotIn("options", plain["models"]["m"])

    def test_save_opencode_passes_state_sampling_and_reasoning(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = Path(folder) / "opencode.json"
            state = {"opencode_config": str(cfg), "provider": "colab", "alias": "m",
                     "display_name": "M", "api_key": "k", "reasoning": True,
                     "temperature": 0.7, "top_p": 0.8, "top_k": 20, "vision": True}
            with mock.patch.object(cli, "reload_opencode_service"), \
                    mock.patch.object(cli, "verify_opencode_model", return_value=None):
                cli._save_opencode(state, base_url="http://127.0.0.1:18080/v1",
                                   context=8192, output=4096, served_model_id="m")
            model = json.loads(cfg.read_text(encoding="utf-8"))["providers"]["colab"]["models"]["m"]
            self.assertTrue(model["reasoning"])
            self.assertEqual(model["options"], {"temperature": 0.7, "top_p": 0.8, "top_k": 20})


class PersistenceTests(unittest.TestCase):
    def test_keyring_receives_service_and_session_and_failure_is_reported(self):
        vault = mock.Mock()
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, COLAB_T3_HOME=folder), \
                mock.patch.dict(sys.modules, keyring=vault):
            cli.save_state({"secure": True, "session": "mysession", "api_key": "secret"})
            vault.set_password.assert_called_once_with("Colab Bridge", "mysession", "secret")
            self.assertNotIn("secret", cli.state_path().read_text(encoding="utf-8"))
            vault.get_password.return_value = "secret"
            self.assertEqual(cli.load_state()["api_key"], "secret")
            vault.get_password.assert_called_once_with("Colab Bridge", "mysession")
            vault.set_password.side_effect = RuntimeError("locked")
            with self.assertRaises(cli.ToolError) as error:
                cli.save_state({"secure": True, "session": "mysession", "api_key": "secret"})
            self.assertIn("llavero", str(error.exception))

    def test_corrupt_and_future_state_is_handled(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, COLAB_T3_HOME=folder):
            cli.state_path().write_text("{ corrupt", encoding="utf-8")
            self.assertEqual(cli.load_state(), {})
            cli.save_state({"session": "s", "future_field": {"x": 1}})
            loaded = cli.load_state()
            self.assertEqual(loaded["future_field"], {"x": 1})

    def test_paths_with_spaces_and_accents(self):
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder) / "espacios y ñandú" / "café"
            with mock.patch.dict(os.environ, COLAB_T3_HOME=str(home)):
                cli.save_state({"session": "s", "api_key": "k"})
                self.assertEqual(cli.load_state()["session"], "s")
                cfg = home / "configuración local.json"
                changed, _ = cli.update_opencode_provider(cfg, "colab", {"name": "ok"})
                self.assertTrue(changed)
                self.assertEqual(json.loads(cfg.read_text("utf-8"))["providers"]["colab"]["name"], "ok")


class CriticalPathTests(unittest.TestCase):
    def test_is_ssh_pid_verifies_process_name_and_cmdline(self):
        with mock.patch.object(cli, "pid_alive", return_value=True), \
                mock.patch.object(cli.os, "name", "nt"), \
                mock.patch.object(cli, "run_capture") as run:
            run.return_value = SimpleNamespace(stdout='"ssh.exe","321","Console","1","1 K"\n')
            self.assertTrue(cli._is_ssh_pid(321))
            run.return_value = SimpleNamespace(stdout='"python.exe","321","Console","1","1 K"\n')
            self.assertFalse(cli._is_ssh_pid(321))
        with mock.patch.object(cli, "pid_alive", return_value=True), \
                mock.patch.object(cli.os, "name", "posix"), \
                mock.patch.object(cli.sys, "platform", "linux"), \
                mock.patch.object(cli.Path, "read_bytes", return_value=b"ssh -N colab-runtime"):
            self.assertTrue(cli._is_ssh_pid(321))

    def test_kill_process_tree_escalates_after_grace(self):
        with mock.patch.object(cli.os, "name", "posix"), \
                mock.patch.object(cli.signal, "SIGKILL", 9, create=True), \
                mock.patch.object(cli.os, "killpg", create=True) as killpg, \
                mock.patch.object(cli.os, "kill", create=True) as kill, \
                mock.patch.object(cli, "pid_alive", return_value=True), \
                mock.patch.object(cli.time, "time", side_effect=[0, 0, 10]), \
                mock.patch.object(cli.time, "sleep"):
            cli.kill_process_tree(4321, grace=1)
        signals = [call.args[1] for call in killpg.call_args_list]
        self.assertEqual(signals[0], cli.signal.SIGTERM)
        self.assertEqual(signals[-1], 9)
        self.assertFalse(kill.called)

    def test_open_ssh_tunnel_launches_and_saves_pid(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, COLAB_T3_HOME=folder):
            state = {}
            fake_proc = mock.Mock(pid=555)
            fake_proc.poll.return_value = None
            not_ok = {"ok": False}
            ok = {"ok": True}
            with mock.patch.object(cli, "check_endpoint", side_effect=[not_ok, ok]), \
                    mock.patch.object(cli, "port_in_use", return_value=False), \
                    mock.patch.object(cli, "_ssh_exe", return_value="ssh"), \
                    mock.patch.object(cli, "venv_python", return_value=Path("python")), \
                    mock.patch.object(cli, "save_state") as save, \
                    mock.patch.object(cli.subprocess, "Popen", return_value=fake_proc) as popen, \
                    mock.patch.object(cli.time, "sleep"), \
                    mock.patch.object(cli, "step"):
                url, pid = cli.open_ssh_tunnel(state, Path(__file__), "s", Path("key"), 18080, 8090, "k", "m")
            self.assertEqual(url, "http://127.0.0.1:18080/v1")
            self.assertEqual(pid, 555)
            self.assertEqual(state["tunnel_pid"], 555)
            save.assert_called()
            args = popen.call_args.args[0]
            self.assertIn("-L", args)
            self.assertIn("127.0.0.1:18080:127.0.0.1:8090", args)

    def test_open_ssh_tunnel_early_exit_reports_error(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, COLAB_T3_HOME=folder):
            state = {}
            fake_proc = mock.Mock(pid=556)
            fake_proc.poll.return_value = 1
            with mock.patch.object(cli, "check_endpoint", return_value={"ok": False}), \
                    mock.patch.object(cli, "port_in_use", return_value=False), \
                    mock.patch.object(cli, "_ssh_exe", return_value="ssh"), \
                    mock.patch.object(cli, "venv_python", return_value=Path("python")), \
                    mock.patch.object(cli, "save_state"), \
                    mock.patch.object(cli.subprocess, "Popen", return_value=fake_proc), \
                    mock.patch.object(cli, "step"):
                with self.assertRaises(cli.ToolError) as error:
                    cli.open_ssh_tunnel(state, Path(__file__), "s", Path("key"), 18080, 8090, "k", "m")
            self.assertIn("termino antes de abrirse", str(error.exception))

    def test_setup_login_doctor_commands_offline(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, COLAB_T3_HOME=folder), \
                mock.patch.object(cli, "PORTABLE", True), \
                mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab")), \
                mock.patch.object(cli, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(cli, "_ssh_exe", return_value="ssh"), \
                mock.patch.object(cli, "_ssh_keygen", return_value="ssh-keygen"), \
                mock.patch.object(cli, "find_bash", return_value=None), \
                mock.patch.object(cli, "run_stream", return_value=(0, "")), \
                mock.patch.object(cli, "emit"), \
                mock.patch.object(cli.shutil, "which", return_value=None), \
                mock.patch.object(cli, "run_capture") as run_capture:
            run_capture.return_value = SimpleNamespace(stdout="colab 0.8.1\n", returncode=0)
            self.assertEqual(cli.main(["setup"]), 0)
            self.assertEqual(cli.main(["login"]), 0)
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, COLAB_T3_HOME=folder), \
                mock.patch.object(cli, "colab_exe", return_value=Path(__file__)), \
                mock.patch.object(cli, "_ssh_exe", return_value=None), \
                mock.patch.object(cli, "find_bash", return_value=None), \
                mock.patch.object(cli, "default_opencode_config", return_value=Path(folder) / "none.json"), \
                mock.patch.object(cli.Path, "home", return_value=Path(folder)), \
                mock.patch.object(cli, "run_capture") as run_capture, \
                mock.patch.object(cli, "emit"), \
                mock.patch.object(cli.shutil, "which", return_value=None):
            run_capture.return_value = SimpleNamespace(stdout="colab 0.8.1\n", returncode=0)
            self.assertEqual(cli.main(["doctor"]), 0)

    def test_reconnect_success_persists_tunnel(self):
        state = {"active": True, "api_key": "k", "session": "s", "tunnel_mode": "ssh",
                 "identity": "key", "local_port": 18080, "remote_port": 8090,
                 "resolved_model_id": "m"}
        with mock.patch.object(cli, "load_state", return_value=state), \
                mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab")), \
                mock.patch.object(cli, "get_sessions", return_value={"s": {}}), \
                mock.patch.object(cli, "open_ssh_tunnel", return_value=("http://127.0.0.1:18080/v1", 77)) as tunnel, \
                mock.patch.object(cli, "save_state") as save, \
                mock.patch.object(cli, "emit"):
            cli.cmd_reconnect(SimpleNamespace())
        tunnel.assert_called_once()
        save.assert_called_once()
        self.assertEqual(state["tunnel_pid"], 77)
        self.assertEqual(state["tunnel_url"], "http://127.0.0.1:18080/v1")

    def test_cmd_up_reports_remote_failure(self):
        args = cli.build_parser().parse_args(["up", "--session", "s"])
        with mock.patch.object(cli, "load_state", return_value={}), \
                mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab")), \
                mock.patch.object(cli, "get_sessions", return_value={"s": {"hardware": "A100"}}), \
                mock.patch.object(cli, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(cli, "save_state"), \
                mock.patch.object(cli, "run_remote", return_value=(0, "boom", {"ok": False, "error": "fallo remoto"})), \
                mock.patch.object(cli, "emit"), \
                mock.patch.object(cli, "step"):
            with self.assertRaises(cli.ToolError) as error:
                cli.cmd_up(args)
        self.assertIn("fallo remoto", str(error.exception))


class I18nAndLauncherTests(unittest.TestCase):
    def test_every_static_spanish_text_has_galician_translation(self):
        source = (ROOT / "studio.py").read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        missing = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr == "t" and len(node.args) >= 2:
                first, second = node.args[0], node.args[1]
                if not (isinstance(first, ast.Constant) and isinstance(second, ast.Constant)):
                    continue
                if not isinstance(first.value, str) or not isinstance(second.value, str):
                    continue
                if second.value not in galician.TEXT:
                    missing.add(second.value)
        self.assertEqual(missing, set())
        tree = ast.parse(source)
        categories = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "CATEGORIES" for target in node.targets):
                categories = ast.literal_eval(node.value)
        self.assertTrue(categories)
        for _en, es, _value in categories:
            self.assertIn(es, galician.TEXT)

    def test_galician_dictionary_has_no_dead_keys_or_duplicates(self):
        source = (ROOT / "studio.py").read_text(encoding="utf-8-sig") + \
                 (ROOT / "bridge.py").read_text(encoding="utf-8-sig")
        dead = [key for key in galician.TEXT if key not in source]
        self.assertEqual(dead, [])
        tree = ast.parse((ROOT / "galician.py").read_text(encoding="utf-8-sig"))
        dictionary = next(node for node in ast.walk(tree) if isinstance(node, ast.Dict)
                          and any(isinstance(key, ast.Constant) and key.value == "Limpiar"
                                  for key in node.keys))
        keys = [key.value for key in dictionary.keys]
        self.assertEqual(len(keys), len(set(keys)))
        for key, value in galician.TEXT.items():
            self.assertNotIn(" no portapapeis", value, key)
            self.assertNotIn("no portapapeis", value, key)
        self.assertEqual(galician.TEXT["Más modelos"], "Máis modelos")

    def test_guide_has_three_languages(self):
        for code in ("en", "es", "gl"):
            self.assertEqual(len(bridge.app_steps(code)), 6)
            for client in bridge.CLIENTS:
                self.assertEqual(len(bridge.client_steps(client, code)), 5)
                self.assertTrue(bridge.client_text(client, code))

    def test_docs_declare_chat_only_and_ssh_trust(self):
        doc = (ROOT / "docs" / "multimotor.md").read_text(encoding="utf-8")
        self.assertIn("/v1/embeddings", doc)
        self.assertIn("No se sirve", doc)
        self.assertIn("StrictHostKeyChecking=no", doc)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("/v1/embeddings", readme)
        self.assertIn("español", readme)

    def test_launcher_rotates_log_detects_early_exit_and_returns_code(self):
        source = (ROOT / "Launcher.cs").read_text(encoding="utf-8")
        for needle in ("launcher.log", "MaxLogBytes", "RedirectStandardError",
                       "BeginErrorReadLine", "StartupGraceMs", "ShowError", "logPath",
                       "return earlyCode", "static int Main"):
            self.assertIn(needle, source)
        compiler = Path(os.environ.get("SystemRoot", r"C:\Windows")) / \
            "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"
        if os.name == "nt" and compiler.is_file():
            with tempfile.TemporaryDirectory() as folder:
                import subprocess
                result = subprocess.run(
                    [str(compiler), "/nologo", "/target:winexe",
                     "/out:" + str(Path(folder) / "launcher.exe"), str(ROOT / "Launcher.cs")],
                    capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
