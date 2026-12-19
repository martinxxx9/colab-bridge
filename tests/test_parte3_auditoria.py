"""Pruebas offline de la parte 3 de la auditoría 1.5.0 (API, visión y rendimiento)."""
import contextlib
import hashlib
import importlib.util
import json
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import colab_t3 as cli
import models


def load_agent():
    spec = importlib.util.spec_from_file_location(
        "remote_agent_p3", Path(__file__).resolve().parent.parent / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def siblings(files):
    return {"siblings": [{"rfilename": name, "size": size} for name, size in files]}


class VisionAuditTests(unittest.TestCase):
    def _safetensors_data(self, config, extra=()):
        files = [("model.safetensors", 8 * 2**30), ("config.json", 1000),
                 ("tokenizer.json", 2000), *extra]
        data = siblings(files)
        data["config"] = config
        return data

    def test_safetensors_args_respect_vision_checkbox(self):
        model = next(m for m in models.catalog("Q4_K_M") if m.format == "safetensors")
        self.assertTrue(model.vision)
        off = cli.build_parser().parse_args(model.args(8192, False))
        on = cli.build_parser().parse_args(model.args(8192, True))
        self.assertNotIn("--vision", model.args(8192, False))
        self.assertIn("--vision", model.args(8192, True))
        self.assertFalse(off.vision)
        self.assertTrue(on.vision)
        self.assertFalse(cli.resolve_up_options(off, {})["vision"])
        self.assertTrue(cli.resolve_up_options(on, {})["vision"])

    def test_vision_detection_ignores_preprocessor_and_generic_conditional_generation(self):
        data = self._safetensors_data(
            {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
             "max_position_embeddings": 131072})
        data["siblings"] += [
            {"rfilename": "preprocessor_config.json", "size": 500},
            {"rfilename": "processor_config.json", "size": 500},
        ]
        with mock.patch.object(models, "hf_json", return_value=data):
            model = models.search("org/texto")[0]
        self.assertFalse(model.vision)

        audio = self._safetensors_data(
            {"architectures": ["MusicgenForConditionalGeneration"],
             "model_type": "musicgen"})
        with mock.patch.object(models, "hf_json", return_value=audio):
            made = models.search("org/audio")[0]
        self.assertFalse(made.vision)
        self.assertFalse(models.config_vision(
            {"architectures": ["WhisperForConditionalGeneration"],
             "model_type": "whisper"}, "WhisperForConditionalGeneration", "whisper"))
        self.assertFalse(models.config_vision({"image_token_index": 1}, "Custom"))

    def test_vision_still_detected_by_vision_config_and_known_vl_architecture(self):
        self.assertTrue(models.config_vision({"vision_config": {}}, "Custom"))
        self.assertTrue(models.config_vision({}, "Qwen2_5_VLForConditionalGeneration"))
        self.assertTrue(models.config_vision({}, "Gemma3ForConditionalGeneration"))
        data = self._safetensors_data({
            "architectures": ["Qwen3VLForConditionalGeneration"],
            "model_type": "qwen3_vl", "max_position_embeddings": 131072})
        with mock.patch.object(models, "hf_json", return_value=data):
            model = models.search("org/vl")[0]
        self.assertTrue(model.vision)


class ToolParserAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = load_agent()

    def test_unknown_and_non_hermes_architectures_do_not_use_hermes(self):
        parser = self.agent.tool_call_parser_for
        for arch, kind, repo in (
                ("Gemma3ForCausalLM", "gemma3", "org/Gemma-3-12B"),
                ("Phi3ForCausalLM", "phi3", "org/Phi-3"),
                ("Phi4ForCausalLM", "phi4", "org/Phi-4"),
                ("CommandRForCausalLM", "cohere", "org/Command-R"),
                ("InternLM2ForCausalLM", "internlm2", "org/internlm2"),
                ("Starcoder2ForCausalLM", "starcoder2", "org/starcoder2"),
                ("FalconForCausalLM", "falcon", "org/falcon")):
            with self.subTest(arch=arch):
                self.assertEqual(parser(arch, kind, repo), "")

    def test_verified_parser_map_and_old_variants(self):
        parser = self.agent.tool_call_parser_for
        self.assertEqual(parser("Qwen2ForCausalLM", "qwen2", "org/Qwen2.5-Coder-32B"), "hermes")
        self.assertEqual(parser("Qwen3MoeForCausalLM", "qwen3_moe", "org/Qwen3-Coder-30B"), "qwen3_coder")
        self.assertEqual(parser("Qwen3ForCausalLM", "qwen3", "org/Qwen3-8B"), "hermes")
        self.assertEqual(parser("LlamaForCausalLM", "llama", "meta-llama/Llama-3.1-8B-Instruct"),
                         "llama3_json")
        self.assertEqual(parser("LlamaForCausalLM", "llama", "meta-llama/Llama-2-7b-chat-hf"), "")
        self.assertEqual(parser("MistralForCausalLM", "mistral", "org/Mistral-7B-Instruct"), "mistral")
        self.assertEqual(parser("PixtralForConditionalGeneration", "pixtral", "org/Pixtral"), "mistral")
        self.assertEqual(parser("MixtralForCausalLM", "mixtral", "mistralai/Mixtral-8x7B"), "")
        self.assertEqual(parser("DeepseekV3ForCausalLM", "deepseek_v3", "org/DeepSeek-V3"),
                         "deepseek_v3")
        self.assertEqual(parser("DeepseekV3ForCausalLM", "deepseek_v3", "org/DeepSeek-R1"), "")
        self.assertEqual(parser("DeepseekV3ForCausalLM", "deepseek_v3",
                                "org/DeepSeek-R1-Distill-Qwen-32B"), "")
        self.assertEqual(parser("Glm4ForCausalLM", "glm4", "org/GLM-4-9B-Instruct"), "")
        self.assertEqual(parser("Glm4ForCausalLM", "glm4", "org/GLM-4.5-Air"), "glm45")
        self.assertEqual(parser("GraniteForCausalLM", "granite", "org/granite"), "granite")
        self.assertEqual(parser("GptOssForCausalLM", "gpt_oss", "org/gpt-oss-20b"), "openai")

    def test_serve_command_omits_auto_tool_choice_without_known_parser(self):
        cmd = self.agent.serve_command(
            "vllm", "/m", "m", 8090, "k", 8192,
            architecture="Gemma3ForCausalLM", model_type="gemma3", repo="org/Gemma-3-12B")
        self.assertNotIn("--enable-auto-tool-choice", cmd)
        self.assertNotIn("--tool-call-parser", cmd)
        known = self.agent.serve_command(
            "vllm", "/m", "m", 8090, "k", 8192,
            architecture="Qwen3ForCausalLM", model_type="qwen3", repo="org/Qwen3-8B")
        self.assertIn("--enable-auto-tool-choice", known)
        self.assertEqual(known[known.index("--tool-call-parser") + 1], "hermes")


class DownloadProgressAuditTests(unittest.TestCase):
    def test_download_watchdog_samples_destination_files_every_2_to_5_seconds(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.MODELS = tmp / "models"
        agent.WORK = tmp / "work"
        folder = agent.MODELS / "org" / "model"
        folder.mkdir(parents=True)
        (folder / "old.bin").write_bytes(b"a" * (5 * 1024 * 1024))
        hub = __import__("types").ModuleType("huggingface_hub")
        agent.ensure_hf_hub = lambda: hub
        intervals = []
        seen = {}

        def fake_worker(label, payload, bytes_fn, progress=None, interval=5.0, worker_code=None):
            intervals.append(interval)
            before = bytes_fn()
            target = Path(payload["local_dir"]) / (
                payload.get("filename") or payload["allow_patterns"][0])
            target.parent.mkdir(parents=True, exist_ok=True)
            if payload.get("mode") == "snapshot":
                target.write_bytes(b"x" * (2 * 1024 * 1024))
            else:
                target.write_bytes(b"GGUF" + b"x" * (1024 * 1024))
            seen[payload.get("mode")] = (before, bytes_fn())
            return ""

        with mock.patch.object(agent, "_run_hf_download_worker", side_effect=fake_worker):
            agent.ensure_model("org/model", "model.gguf")
            agent.ensure_safetensors("org/model", ["a.safetensors"], 0.01)
        self.assertTrue(all(2.0 <= value <= 5.0 for value in intervals), intervals)
        self.assertEqual(seen["gguf"][0], 0)
        self.assertGreaterEqual(seen["gguf"][1], 1024 * 1024)
        self.assertEqual(seen["snapshot"][0], 0)
        self.assertEqual(seen["snapshot"][1], 2 * 1024 * 1024)


class HashAndHeartbeatAuditTests(unittest.TestCase):
    def test_cache_check_does_not_hash_twice_and_heartbeats_hashing(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.MODELS = tmp / "models"
        folder = agent.MODELS / "org" / "model"
        folder.mkdir(parents=True)
        payload = b"x" * (2 * 1024 * 1024)
        (folder / "a.safetensors").write_bytes(payload)
        files = ["a.safetensors"]
        sizes = [len(payload)]
        hashes = [hashlib.sha256(payload).hexdigest()]
        labels = []

        class RecordingHeartbeat:
            def __init__(self, label, interval=20):
                labels.append(label)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        with mock.patch.object(agent, "Heartbeat", RecordingHeartbeat), \
                mock.patch.object(agent, "_sha256_file", wraps=agent._sha256_file) as digest:
            self.assertTrue(agent.safetensors_cached(folder, files, sizes, hashes))
            self.assertEqual(digest.call_count, 1)
            self.assertTrue(any("SHA-256" in label for label in labels))
            hub = types.ModuleType("huggingface_hub")
            hub.snapshot_download = mock.Mock(side_effect=AssertionError("no descargar"))
            agent.ensure_hf_hub = lambda: hub
            # bootstrap ya verifico la cache: no se vuelve a hashear antes de reutilizarla.
            self.assertEqual(agent.ensure_safetensors(
                "org/model", files, 0.01, sizes, hashes,
                verified=True, cache_checked=True), folder)
            self.assertEqual(digest.call_count, 1)
            hub.snapshot_download.assert_not_called()
            # Llamada directa con cache valida: un solo hash y reutiliza.
            self.assertEqual(agent.ensure_safetensors(
                "org/model", files, 0.01, sizes, hashes), folder)
            self.assertEqual(digest.call_count, 2)
            hub.snapshot_download.assert_not_called()

    def test_ensure_llama_heartbeats_hash_and_extraction(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        labels = []
        tar_timeouts = []

        class RecordingHeartbeat:
            def __init__(self, label, interval=20):
                labels.append(label)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        hashes = {}
        for filename, _label in agent.llama_assets("testp3"):
            content = filename.encode("ascii")
            hashes[filename] = hashlib.sha256(content).hexdigest()

        def fake_run(cmd, **kwargs):
            if cmd[0] == "curl":
                archive = Path(cmd[-2])
                archive.parent.mkdir(parents=True, exist_ok=True)
                archive.write_bytes((Path(tmp) / "assets" / archive.name).read_bytes())
            elif cmd[0] == "tar":
                tar_timeouts.append(kwargs.get("timeout"))
                (Path(cmd[-1]) / "llama-server").touch()

        assets = Path(tmp) / "assets"
        assets.mkdir()
        for filename in hashes:
            (assets / filename).write_bytes(filename.encode("ascii"))
        agent.LLAMA_ASSET_SHA256["testp3"] = hashes
        self.addCleanup(lambda: agent.LLAMA_ASSET_SHA256.pop("testp3", None))
        agent.WORK = tmp / "work"
        agent.DOWNLOADS = tmp / "downloads"
        agent.run = fake_run
        agent.validate_llama = mock.Mock()
        with mock.patch.object(agent, "Heartbeat", RecordingHeartbeat):
            agent.ensure_llama("testp3")
        self.assertTrue(any("SHA-256" in label for label in labels), labels)
        self.assertTrue(any("Extrayendo" in label for label in labels), labels)
        self.assertEqual(len(tar_timeouts), 2)
        self.assertTrue(all(value is None or value > 300 for value in tar_timeouts))

    def test_cmd_login_has_timeout_and_idle_watchdog(self):
        with mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(cli, "colab_command", return_value=["colab.exe", "sessions"]), \
                mock.patch.object(cli, "run_stream", return_value=(0, "")) as run:
            self.assertEqual(cli.cmd_login(SimpleNamespace()), 0)
        self.assertEqual(run.call_args.kwargs.get("timeout"), cli.SESSION_TIMEOUT)
        self.assertEqual(run.call_args.kwargs.get("idle_timeout"), cli.SESSION_TIMEOUT)


if __name__ == "__main__":
    unittest.main()
