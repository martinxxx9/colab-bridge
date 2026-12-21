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
        # Qwen3-VL-Instruct no razona por defecto; no debe declararse reasoning.
        self.assertFalse(model.reasoning)

        data["config"] = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}
        with mock.patch.object(models, "hf_json", return_value=data):
            text_only = models.search("org/qwen3")[0]
        self.assertFalse(text_only.vision)
        self.assertFalse(text_only.reasoning)

        with mock.patch.object(models, "hf_json", return_value=data):
            thinking = models.search("org/Qwen3-8B-Thinking")[0]
        self.assertTrue(thinking.reasoning)
        self.assertEqual(thinking.reasoning_parser, "qwen3")

        # config.json descargado aparte (la API no trae config): manda vision_config.
        data["config"] = {}
        with mock.patch.object(models, "hf_json", return_value=data), \
                mock.patch.object(models, "hf_file_json", return_value={
                    "architectures": ["Qwen2_5_VLForConditionalGeneration"],
                    "model_type": "qwen2_5_vl", "vision_config": {"depth": 32}}):
            from_config = models.search("org/qwen-vl")[0]
        self.assertTrue(from_config.vision)

        # Mistral3 se declara por model_type/arquitectura exactos aunque el config de la API sea parcial.
        data["config"] = {"architectures": ["Mistral3ForCausalLM"], "model_type": "mistral3"}
        with mock.patch.object(models, "hf_json", return_value=data):
            mistral3 = models.search("org/mistral3")[0]
        self.assertTrue(mistral3.vision)
        # Otra arquitectura VL nueva sin vision_config en la API completa config.json.
        data["config"] = {"architectures": ["NuevaVLForConditionalGeneration"], "model_type": "custom"}
        with mock.patch.object(models, "hf_json", return_value=data), \
                mock.patch.object(models, "hf_file_json", return_value={
                    "architectures": ["NuevaVLForConditionalGeneration"], "model_type": "custom",
                    "vision_config": {"depth": 24}}) as fetch:
            hinted = models.search("org/vl-nueva")[0]
        self.assertTrue(hinted.vision)
        fetch.assert_called_once_with("org/vl-nueva", "config.json")

    def test_vision_helper_flags_nested_vision_config(self):
        self.assertTrue(models.config_vision(
            {"text_config": {"vision_config": {"depth": 4}}}, "Mistral3ForCausalLM"))
        self.assertFalse(models.config_vision(
            {"text_config": {"vision_config": {}}}, "Mistral3ForCausalLM"))
        self.assertTrue(models.config_vision({"vision_config": {"hidden_size": 1024}}, "Custom"))
        self.assertFalse(models.config_vision({"vision_config": {}}, "Custom"))
        self.assertFalse(models.config_vision({"model_type": "qwen3"}, "Qwen3ForCausalLM"))

    def test_reasoning_profile_by_variant_not_bare_architecture(self):
        profile = models._reasoning_profile
        self.assertEqual(profile("org/Qwen3-8B-Instruct-2507", "Qwen3-8B-Instruct-2507",
                                 "General", "Qwen3ForCausalLM", "qwen3", "vllm"), (False, ""))
        self.assertEqual(profile("org/Qwen3-VL-8B-Instruct", "Qwen3-VL-8B-Instruct",
                                 "Vision", "Qwen3VLForConditionalGeneration", "qwen3_vl", "vllm"), (False, ""))
        self.assertEqual(profile("org/Qwen3-Coder-30B", "Qwen3-Coder-30B",
                                 "Coding", "Qwen3MoeForCausalLM", "qwen3_moe", "vllm"), (False, ""))
        self.assertEqual(profile("org/DeepSeek-V3", "DeepSeek-V3", "General",
                                 "DeepseekV3ForCausalLM", "deepseek_v3", "vllm"), (False, ""))
        self.assertEqual(profile("org/DeepSeek-R1-Distill-Qwen-32B", "DeepSeek-R1-Distill-Qwen-32B",
                                 "Reasoning", "DeepseekV3ForCausalLM", "deepseek_v3", "vllm"),
                         (True, "deepseek_r1"))
        self.assertEqual(profile("org/GLM-4-9B-Instruct", "GLM-4-9B-Instruct", "General",
                                 "Glm4ForCausalLM", "glm4", "vllm"), (False, ""))
        self.assertEqual(profile("org/GLM-4.5-Air", "GLM-4.5-Air", "General",
                                 "Glm4ForCausalLM", "glm4", "vllm"), (True, "glm45"))
        self.assertEqual(profile("org/Qwen3-8B-Thinking", "Qwen3-8B-Thinking", "Reasoning",
                                 "Qwen3ForCausalLM", "qwen3", "vllm"), (True, "qwen3"))
        self.assertEqual(profile("org/gpt-oss-20b", "gpt-oss-20b", "General",
                                 "GptOssForCausalLM", "gpt_oss", "vllm"), (True, "openai_gptoss"))
        self.assertEqual(profile("mistralai/NemoChonk-Nano-95B-A7B-Preview", "NemoChonk", "General",
                                 "MistralNative", "", "vllm-mistral-fork"), (True, "mistral"))
        catalog = list(models.catalog("Q4_K_M"))
        qwen = next(m for m in catalog if m.repo == "unsloth/Qwen3.5-9B-GGUF")
        reasoning = next(m for m in catalog if m.repo == "ggml-org/Qwen3.8-Flash-Next-GGUF")
        self.assertFalse(qwen.reasoning)
        self.assertTrue(reasoning.reasoning)
        self.assertEqual(reasoning.reasoning_parser, "qwen3")

    def test_sampling_and_reasoning_metadata_per_model(self):
        catalog = list(models.catalog("Q4_K_M"))
        qwen = next(m for m in catalog if m.repo == "unsloth/Qwen3.5-9B-GGUF")
        reasoning = next(m for m in catalog if m.repo == "ggml-org/Qwen3.8-Flash-Next-GGUF")
        nemochonk = next(m for m in catalog if m.backend == "vllm-mistral-fork")
        self.assertAlmostEqual(qwen.temperature, 0.6)
        self.assertAlmostEqual(qwen.top_p, 0.95)
        self.assertEqual(qwen.top_k, 20)
        self.assertFalse(qwen.reasoning)
        self.assertAlmostEqual(reasoning.temperature, 0.6)
        self.assertAlmostEqual(reasoning.top_p, 0.95)
        self.assertTrue(reasoning.reasoning)
        self.assertEqual(nemochonk.category, "General")
        self.assertTrue(nemochonk.reasoning)
        self.assertEqual(nemochonk.reasoning_parser, "mistral")
        self.assertAlmostEqual(nemochonk.temperature, 1.0)
        self.assertAlmostEqual(nemochonk.top_p, 1.0)
        self.assertAlmostEqual(nemochonk.min_p, 0.005)
        nemotron = [m for m in catalog
                    if m.repo == "Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF"]
        self.assertEqual(len(nemotron), 2)
        for model in nemotron:
            self.assertTrue(model.reasoning)
            self.assertAlmostEqual(model.temperature, 1.0)
            self.assertAlmostEqual(model.top_p, 0.95)
            self.assertEqual(model.top_k, 0)
        glimmer = [m for m in catalog
                   if m.repo in ("meta-models/Muse-Glimmer-1.5-30B-GGUF",
                                 "sergiogmn/Muse-Glimmer-1.5-30B-Cyber-GGUF")]
        self.assertEqual(len(glimmer), 2)
        for model in glimmer:
            self.assertAlmostEqual(model.temperature, 1.0)
            self.assertAlmostEqual(model.top_p, 0.95)
            self.assertEqual(model.top_k, 64)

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
                   "size_gib": 2, "kv_kib": 128, "category": "General", "backend": "vllm"}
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
        qwen = next(m for m in catalog if m.repo == "unsloth/Qwen3.5-9B-GGUF")
        opts = cli.resolve_up_options(cli.build_parser().parse_args(qwen.args(32768, True)), {})
        self.assertEqual(opts["context_limit"], 262144)
        self.assertAlmostEqual(opts["temperature"], 0.6)
        self.assertAlmostEqual(opts["top_p"], 0.95)
        self.assertEqual(opts["top_k"], 20)
        self.assertFalse(opts["reasoning"])
        reasoning = next(m for m in catalog if m.repo == "ggml-org/Qwen3.8-Flash-Next-GGUF")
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
                  "size_gib": 20.0, "kv_kib": 128, "context": 0, "context_limit": 32768}
        gpu = {"name": "NVIDIA A100", "vram_mib": 81920}
        self.assertEqual(self.agent.resolve_context(params, gpu), 32768)
        self.assertEqual(self.agent.resolve_context(dict(params, context=131072), gpu), 32768)
        self.assertEqual(self.agent.resolve_context(dict(params, context=8192), gpu), 8192)
        # El CLI sin --context-limit toma el limite del catalogo local.
        args = cli.build_parser().parse_args([
            "up", "--repo", "unsloth/Qwen3.5-9B-GGUF",
            "--model-file", "Qwen3.5-9B-Q4_K_M.gguf",
            "--context", "524288"])
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["context_limit"], 262144)
        params2 = {"format": "gguf", "model_file": opts["model_file"],
                   "size_gib": opts["size_gib"], "kv_kib": opts["kv_kib"],
                   "context": opts["context_requested"], "context_limit": opts["context_limit"]}
        self.assertEqual(self.agent.resolve_context(params2, gpu), 262144)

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
        self.assertIn("--kv-unified", cmd)
        # temperature=0 es un valor valido y no debe sustituirse por el default.
        zero = self.agent.gguf_command(
            "llama-server", ["/m.gguf"], None, 8192, 8090, "k", "m",
            sampling={"temperature": 0, "top_p": 0, "top_k": 0, "min_p": 0})
        self.assertEqual(zero[zero.index("--temp") + 1], "0")
        self.assertEqual(zero[zero.index("--top-p") + 1], "0")
        self.assertEqual(zero[zero.index("--top-k") + 1], "0")
        self.assertEqual(zero[zero.index("--min-p") + 1], "0")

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

    def test_vllm_fork_does_not_risk_unverified_override_config(self):
        cmd = self.agent.serve_command(
            "vllm-mistral-fork", "/models/m", "alias", 8090, "k", 524288,
            output=16384, sampling={"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        self.assertNotIn("--override-generation-config", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning-parser") + 1], "mistral")
        self.assertEqual(cmd[cmd.index("--tool-call-parser") + 1], "mistral")

    def test_cloudflared_url_parsing_and_readiness_check_are_real(self):
        agent = self.agent
        with tempfile.TemporaryDirectory() as tmp:
            agent.TUNNEL_LOG = Path(tmp) / "cloudflared.log"
            agent.TUNNEL_LOG.write_text(
                "INF |  https://demo-123.trycloudflare.com  |\n", encoding="utf-8")
            self.assertEqual(agent._cloudflared_url(), "https://demo-123.trycloudflare.com")
            agent.TUNNEL_LOG.write_text("sin url todavia\n", encoding="utf-8")
            self.assertIsNone(agent._cloudflared_url())
        # Health-check real contra un servidor HTTP local (sin mocks de _url_works).
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_GET(self):
                ok = self.path == "/v1/models" and self.headers.get("Authorization") == "Bearer fixture"
                body = b'{"object":"list","data":[]}' if ok else b'{"error":"no"}'
                self.send_response(200 if ok else 401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            root = f"http://127.0.0.1:{server.server_address[1]}"
            self.assertTrue(agent._url_works(root, "fixture"))
            self.assertFalse(agent._url_works(root, "wrong"))
        finally:
            server.shutdown()
            server.server_close()

    def test_tool_parser_uses_hermes_for_qwen2_5_coder_and_qwen3_coder_for_qwen3(self):
        self.assertEqual(self.agent.tool_call_parser_for(
            "Qwen2ForCausalLM", "qwen2", "org/Qwen2.5-Coder-32B-Instruct"), "hermes")
        self.assertEqual(self.agent.tool_call_parser_for(
            "Qwen3MoeForCausalLM", "qwen3_moe", "org/Qwen3-Coder-30B-A3B"), "qwen3_coder")
        self.assertEqual(self.agent.tool_call_parser_for(
            "Qwen3ForCausalLM", "qwen3", "org/Qwen3-8B"), "hermes")

    def test_generic_vllm_does_not_infer_reasoning_from_bare_qwen3_or_deepseek_v3(self):
        for architecture, repo in (("Qwen3ForCausalLM", "org/Qwen3-8B-Instruct-2507"),
                                   ("Qwen3MoeForCausalLM", "org/Qwen3-Coder-30B"),
                                   ("DeepseekV3ForCausalLM", "org/DeepSeek-V3"),
                                   ("Glm4ForCausalLM", "org/GLM-4-9B-Instruct")):
            cmd = self.agent.serve_command("vllm", "/m", "a", 8090, "k", 8192,
                                           architecture=architecture, repo=repo)
            self.assertNotIn("--reasoning-parser", cmd, architecture)
        thinking = self.agent.serve_command(
            "vllm", "/m", "a", 8090, "k", 8192,
            architecture="Qwen3ForCausalLM", repo="org/Qwen3-8B-Thinking")
        self.assertEqual(thinking[thinking.index("--reasoning-parser") + 1], "qwen3")
        r1 = self.agent.serve_command(
            "vllm", "/m", "a", 8090, "k", 8192,
            architecture="DeepseekV3ForCausalLM", repo="org/DeepSeek-R1")
        self.assertEqual(r1[r1.index("--reasoning-parser") + 1], "deepseek_r1")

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
        zero = self.agent.expected_config(dict(params, temperature=0.0, top_p=0.0,
                                                top_k=0, min_p=0.0), 32768)
        self.assertEqual((zero["temperature"], zero["top_p"], zero["top_k"], zero["min_p"]),
                         (0.0, 0.0, 0, 0.0))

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

            def fake_popen(*args, **kwargs):
                # El parser real de _cloudflared_url lee el log del proceso.
                agent.TUNNEL_LOG.write_text(
                    "INF |  https://demo.trycloudflare.com  |\n", encoding="utf-8")
                return proc

            with mock.patch.object(agent.subprocess, "Popen", side_effect=fake_popen) as popen, \
                    mock.patch.object(agent, "ensure_cloudflared_bin",
                                      return_value=agent.CLOUDFLARED_BIN), \
                    mock.patch.object(agent, "_local_server_ready", return_value=(True, "")), \
                    mock.patch.object(agent, "_url_works", return_value=True), \
                    mock.patch.object(agent, "start_log_pump"), \
                    mock.patch.object(agent, "reap_async"), \
                    mock.patch.object(agent, "pid_alive", return_value=True), \
                    mock.patch.object(agent, "process_identity",
                                      return_value={"starttime": "1", "cmdline": "cloudflared"}), \
                    mock.patch.object(agent.time, "sleep"):
                result = agent.action_cloudflared({})
            self.assertEqual(result["tunnel_url"], "https://demo.trycloudflare.com")
            self.assertFalse(result["reused"])
            popen.assert_called_once()
            state = agent.read_json(agent.STATE_PATH)
            self.assertEqual(state["cloudflared_pid"], 222)
            self.assertEqual(state["tunnel_url"], "https://demo.trycloudflare.com")
            # Reutiliza un tunel cloudflared sano.
            with mock.patch.object(agent, "pid_alive", return_value=True), \
                    mock.patch.object(agent, "pid_matches", return_value=True), \
                    mock.patch.object(agent, "_local_server_ready", return_value=(True, "")), \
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
                      "size_gib": 10.0, "kv_kib": 128,
                      "context": 0, "context_limit": 32768, "output": 8192,
                      "port": 8090, "api_key": "k", "llama_tag": "b13335",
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

    def test_gguf_context_length_parser_and_unknown_external_cap(self):
        agent = self.agent
        import struct

        def text(value):
            raw = value.encode("utf-8")
            return struct.pack("<Q", len(raw)) + raw

        def gguf_bytes(limit=32768, key="qwen2.context_length"):
            parts = [b"GGUF", struct.pack("<I", 3), struct.pack("<QQ", 0, 2),
                     text("general.architecture"), struct.pack("<I", 8), text("qwen2"),
                     text(key), struct.pack("<I", 4), struct.pack("<I", limit)]
            return b"".join(parts)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            model = base / "m.gguf"
            model.write_bytes(gguf_bytes())
            self.assertEqual(agent.gguf_context_length(model), 32768)
            model.write_bytes(gguf_bytes(65536, "general.context_length"))
            self.assertEqual(agent.gguf_context_length(model), 65536)
            model.write_bytes(b"not a gguf")
            self.assertEqual(agent.gguf_context_length(model), 0)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            agent.WORK = base / "work"
            agent.MODELS = base / "models"
            agent.DOWNLOADS = agent.WORK / "downloads"
            agent.STATE_PATH = agent.WORK / "server.json"
            agent.SERVER_LOG = agent.WORK / "llama-server.log"
            model = base / "unknown.gguf"
            model.write_bytes(gguf_bytes(32768))
            gpu = {"name": "NVIDIA A100", "vram_mib": 81920, "driver": "580", "compute_capability": "8.0"}
            params = {"action": "bootstrap", "format": "gguf", "repo": "org/unknown-GGUF",
                      "model_file": "unknown.gguf", "mmproj_file": "", "alias": "alias",
                      "size_gib": 10.0, "kv_kib": 128,
                      "context": 0, "output": 16384, "port": 8090, "api_key": "k",
                      "llama_tag": "b13335"}  # sin context_limit: externo desconocido
            proc = mock.Mock(pid=4444)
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
            self.assertEqual(result["context"], 32768)
            cmd = popen.call_args.args[0]
            self.assertEqual(cmd[cmd.index("-c") + 1], "32768")
            saved = json.loads(agent.STATE_PATH.read_text(encoding="utf-8"))
            self.assertEqual(saved["config"]["context"], 32768)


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

    def test_cli_log_is_spanish_default_and_keeps_english_dictionary(self):
        self.assertEqual(cli.CLI_LANG, "es")
        for text in ("Solicitando A100...", "Sesion de Colab lista.", "ERROR: fallo"):
            self.assertEqual(cli._localize(text), text)
        with mock.patch.object(cli, "CLI_LANG", "en"):
            self.assertIn("Requesting", cli._localize("Solicitando A100..."))
            self.assertEqual(cli._localize("Consultando el servicio"), "Contacting the service")
            self.assertEqual(cli._localize("Sesion de Colab lista."), "Colab session ready.")

    def test_provider_entry_declares_reasoning_and_options(self):
        entry = cli.build_provider_entry(
            base_url="http://127.0.0.1:18080/v1", api_key="k", model_key="m",
            served_model_id="m", display_name="M", context=4096, output=1024,
            has_vision=True, has_reasoning=True,
            sampling={"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "top_k": 20})
        model = entry["models"]["m"]
        # Claves validas del esquema vigente Config.ModelEncoded.
        self.assertNotIn("options", model)
        self.assertNotIn("reasoning", model)
        self.assertEqual(model["capabilities"]["reasoning"], {"supported": True})
        self.assertEqual(model["body"], {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.005})
        plain = cli.build_provider_entry(
            base_url="http://x", api_key="k", model_key="m", served_model_id="m",
            display_name="M", context=4096, output=1024, has_vision=False)
        self.assertNotIn("reasoning", plain["models"]["m"]["capabilities"])
        self.assertNotIn("body", plain["models"]["m"])
        # temperature=0 debe conservarse.
        zero = cli.build_provider_entry(
            base_url="http://x", api_key="k", model_key="m", served_model_id="m",
            display_name="M", context=4096, output=1024, has_vision=False,
            sampling={"temperature": 0.0, "top_p": 0.0, "top_k": 0, "min_p": 0.0})
        self.assertEqual(zero["models"]["m"]["body"],
                         {"temperature": 0.0, "top_p": 0.0, "top_k": 0, "min_p": 0.0})

    def test_sampling_ranges_validated_and_zero_preserved(self):
        for argv in (["--temperature", "100"], ["--temperature", "-1"],
                     ["--top-p", "1.5"], ["--min-p", "2"], ["--top-k", "-1"]):
            with self.assertRaises(cli.ToolError, msg=argv):
                cli.resolve_up_options(cli.build_parser().parse_args(["up", *argv]), {})
        opts = cli.resolve_up_options(cli.build_parser().parse_args(
            ["up", "--temperature", "0", "--top-p", "0", "--top-k", "0", "--min-p", "0"]), {})
        self.assertEqual((opts["temperature"], opts["top_p"], opts["top_k"], opts["min_p"]),
                         (0.0, 0.0, 0, 0.0))
        model = models.Model("Zero", "o/m", "m.gguf", "General", 1, 16, 8192,
                             temperature=0.0, top_p=0.0, top_k=0, min_p=0.0)
        args = cli.build_parser().parse_args(model.args(8192, False))
        self.assertEqual(args.temperature, 0.0)
        self.assertEqual(args.top_p, 0.0)
        self.assertEqual(args.top_k, 0)
        self.assertEqual(args.min_p, 0.0)

    def test_save_opencode_passes_state_sampling_and_reasoning_and_preserves_user_body(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = Path(folder) / "opencode.json"
            cfg.write_text(json.dumps({"providers": {"colab": {"models": {"m": {
                "body": {"temperature": 0.2, "custom_flag": True}}}}}}), encoding="utf-8")
            state = {"opencode_config": str(cfg), "provider": "colab", "alias": "m",
                     "display_name": "M", "api_key": "k", "reasoning": True,
                     "temperature": 0.7, "top_p": 0.8, "top_k": 20, "vision": True}
            with mock.patch.object(cli, "reload_opencode_service"), \
                    mock.patch.object(cli, "verify_opencode_model", return_value=None):
                cli._save_opencode(state, base_url="http://127.0.0.1:18080/v1",
                                   context=8192, output=4096, served_model_id="m")
            model = json.loads(cfg.read_text(encoding="utf-8"))["providers"]["colab"]["models"]["m"]
            self.assertEqual(model["capabilities"]["reasoning"], {"supported": True})
            self.assertNotIn("options", model)
            self.assertNotIn("reasoning", model)
            self.assertEqual(model["body"], {"temperature": 0.2, "top_p": 0.8,
                                             "top_k": 20, "custom_flag": True})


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

    def test_load_state_can_skip_keyring_for_ui_thread(self):
        vault = mock.Mock()
        vault.get_password.return_value = "secret"
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, COLAB_T3_HOME=folder), \
                mock.patch.dict(sys.modules, keyring=vault):
            cli.save_state({"secure": True, "session": "mysession", "api_key": "secret"})
            vault.reset_mock()
            raw = cli.load_state(resolve_credentials=False)
            vault.get_password.assert_not_called()
            self.assertEqual(raw["credential"], "mysession")
            self.assertNotIn("api_key", raw)
            full = cli.load_state()
            vault.get_password.assert_called_once_with("Colab Bridge", "mysession")
            self.assertEqual(full["api_key"], "secret")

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
            run.return_value = SimpleNamespace(
                returncode=0,
                stdout="ssh.exe\nssh -N colab-runtime --proxy-mode\n2026-01-01T00:00:00Z\n")
            self.assertTrue(cli._is_ssh_pid(321))
            run.return_value = SimpleNamespace(
                returncode=0,
                stdout="python.exe\npython colab-runtime --proxy-mode\n2026-01-01T00:00:00Z\n")
            self.assertFalse(cli._is_ssh_pid(321))
        with mock.patch.object(cli, "pid_alive", return_value=True), \
                mock.patch.object(cli.os, "name", "posix"), \
                mock.patch.object(cli.sys, "platform", "linux"), \
                mock.patch.object(cli.Path, "read_bytes",
                                  return_value=b"ssh\x00-N\x00colab-runtime\x00--proxy-mode\x00"):
            self.assertTrue(cli._is_ssh_pid(321))

    def test_kill_process_tree_escalates_after_grace(self):
        ticks = iter([0.0, 0.5, 2.0, 2.5, 3.0, 6.0])
        with mock.patch.object(cli.os, "name", "posix"), \
                mock.patch.object(cli.signal, "SIGKILL", 9, create=True), \
                mock.patch.object(cli.os, "getpgid", create=True, return_value=4321), \
                mock.patch.object(cli.os, "killpg", create=True) as killpg, \
                mock.patch.object(cli.os, "kill", create=True) as kill, \
                mock.patch.object(cli, "pid_alive", return_value=True), \
                mock.patch.object(cli.time, "monotonic", side_effect=lambda: next(ticks, 100.0)), \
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
                    mock.patch.object(cli, "TUNNEL_RETRY_ATTEMPTS", 1), \
                    mock.patch.object(cli, "port_in_use", return_value=False), \
                    mock.patch.object(cli, "_ssh_exe", return_value="ssh"), \
                    mock.patch.object(cli, "_kill_orphan_proxies"), \
                    mock.patch.object(cli, "_local_process_identity",
                                      return_value={"starttime": None, "cmdline": ""}), \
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

    def test_models_catalog_objects_are_cached_between_refreshes(self):
        models._gguf_models.cache_clear()
        models._safetensors_models.cache_clear()
        first = list(models.catalog("Q4_K_M"))
        second = list(models.catalog("Q4_K_M"))
        self.assertEqual(len(first), len(second))
        self.assertTrue(all(a is b for a, b in zip(first, second)))

    def test_catalog_context_limit_exact_and_fallback(self):
        self.assertEqual(cli._catalog_context_limit(
            "unsloth/Qwen3.5-9B-GGUF",
            "Qwen3.5-9B-Q4_K_M.gguf", "Q4_K_M"), 262144)
        self.assertEqual(cli._catalog_context_limit(
            "unsloth/Qwen3.5-9B-GGUF", "otro.gguf", "Q4_K_M"), 262144)
        self.assertEqual(cli._catalog_context_limit("org/externo", "x.gguf", "Q4_K_M"), 0)

    def test_setup_login_doctor_commands_offline(self):
        emitted = []
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, COLAB_T3_HOME=folder), \
                mock.patch.object(cli, "PORTABLE", True), \
                mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab")), \
                mock.patch.object(cli, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(cli, "_ssh_exe", return_value="ssh"), \
                mock.patch.object(cli, "_ssh_keygen", return_value="ssh-keygen"), \
                mock.patch.object(cli, "find_bash", return_value="/bin/bash"), \
                mock.patch.object(cli, "run_stream", return_value=(0, "")) as run_stream, \
                mock.patch.object(cli, "emit", side_effect=lambda text="", end="\n": emitted.append(str(text))), \
                mock.patch.object(cli.shutil, "which", return_value="opencode.exe"), \
                mock.patch.object(cli, "run_capture") as run_capture:
            run_capture.return_value = SimpleNamespace(stdout="colab 0.8.1\n", returncode=0)
            self.assertEqual(cli.main(["setup"]), 0)
            text = "\n".join(emitted)
            self.assertIn("== colab-t3 setup ==", text)
            self.assertIn("OpenCode:     opencode.exe", text)
            self.assertIn("Git Bash:     disponible", text)
            self.assertIn("Siguiente paso:  colab-t3 login", text)
            emitted.clear()
            self.assertEqual(cli.main(["login"]), 0)
            run_stream.assert_called_once()
            cmd = run_stream.call_args.args[0]
            self.assertEqual(cmd[-1], "sessions")
            self.assertIn("Sesion de Colab lista.", "\n".join(emitted))
            run_stream.return_value = (1, "fallo")
            with self.assertRaises(cli.ToolError):
                cli.cmd_login(SimpleNamespace())
            run_stream.return_value = (0, "")
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, COLAB_T3_HOME=folder), \
                mock.patch.object(cli, "colab_exe", return_value=Path(__file__)), \
                mock.patch.object(cli, "_ssh_exe", return_value=None), \
                mock.patch.object(cli, "find_bash", return_value=None), \
                mock.patch.object(cli, "default_opencode_config", return_value=Path(folder) / "none.json"), \
                mock.patch.object(cli.Path, "home", return_value=Path(folder)), \
                mock.patch.object(cli, "run_capture") as run_capture, \
                mock.patch.object(cli, "emit") as emit, \
                mock.patch.object(cli.shutil, "which", return_value=None):
            run_capture.return_value = SimpleNamespace(stdout="colab 0.8.1\n", returncode=0)
            self.assertEqual(cli.main(["doctor"]), 0)
            emitted_text = "\n".join(str(call.args[0]) for call in emit.call_args_list if call.args)
            self.assertIn("== colab-t3 doctor ==", emitted_text)
            self.assertIn("Python:", emitted_text)
            self.assertIn("Cliente ssh no encontrado.", emitted_text)
            self.assertIn("aviso(s)", emitted_text)
            self.assertIn("version", run_capture.call_args.args[0])
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, COLAB_T3_HOME=folder), \
                mock.patch.object(cli, "colab_exe", return_value=Path(folder) / "missing-colab"), \
                mock.patch.object(cli, "_ssh_exe", return_value=None), \
                mock.patch.object(cli, "find_bash", return_value=None), \
                mock.patch.object(cli, "default_opencode_config", return_value=Path(folder) / "none.json"), \
                mock.patch.object(cli.Path, "home", return_value=Path(folder)), \
                mock.patch.object(cli, "emit") as emit, \
                mock.patch.object(cli.shutil, "which", return_value=None):
            self.assertEqual(cli.main(["doctor"]), 0)
            emitted_text = "\n".join(str(call.args[0]) for call in emit.call_args_list if call.args)
            self.assertIn("Colab CLI no instalado", emitted_text)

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
        self.assertEqual(galician.TEXT["Copiar clave"], "Copiar chave")
        for key in ("Copiar clave", "Pega URL, modelo y clave en tu cliente. OpenCode no cambia."):
            self.assertIn("chave", galician.TEXT[key], key)
        self.assertNotIn("clave", galician.TEXT["Clave copiada durante 45 s. Puede permanecer en el historial del portapapeles."].lower())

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
        decisions = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
        self.assertIn("no como tope duro", decisions)
        self.assertNotIn("se impone en el motor", decisions)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("/v1/embeddings", readme)
        self.assertIn("español", readme)

    def test_launcher_rotates_log_detects_early_exit_and_returns_code(self):
        source = (ROOT / "Launcher.cs").read_text(encoding="utf-8")
        for needle in ("launcher.log", "MaxLogBytes", "RedirectStandardError",
                       "BeginErrorReadLine", "StartupGraceMs", "ShowError", "logPath",
                       "return earlyCode", "static int Main", "HasInteractiveDesktop",
                       "SessionId != 0", "el lanzador termina"):
            self.assertIn(needle, source)
        self.assertNotIn("child.WaitForExit();\n            int code = child.ExitCode", source)
        self.assertNotIn("using System.Threading;", source)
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
