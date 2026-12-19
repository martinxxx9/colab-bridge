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


class ContextAndKvAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = load_agent()

    def test_models_use_092_budget_real_limit_options_and_no_48gib_cap(self):
        # GGUF: 100 % free VRAM would fit 4096, but not with the 0.92 reserve.
        tight = models.Model("T", "org/t.gguf", "t.gguf", "General", 16.0, 64, 131072)
        self.assertGreater(tight.memory(4096), 20 * models.MEMORY_UTILIZATION)
        self.assertEqual(tight.context(20), 0)
        # Opciones hasta el limite real de 1M (Muse Glimmer).
        muse = next(m for m in models.catalog("Q4_K_M")
                    if m.repo == "meta-models/Muse-Glimmer-1.5-30B-GGUF")
        self.assertEqual(muse.limit, 1048576)
        self.assertEqual(muse.context(79), 1048576)
        self.assertEqual(muse.context(140), 1048576)
        # Con mmproj en GPU <48 GiB ya no se capa a 32768 si cabe mas.
        vision = models.Model("V", "org/v.gguf", "v.gguf", "General", 5.0, 16,
                              131072, "mmproj.gguf", projection_gib=0.5)
        self.assertEqual(vision.context(40, True), 131072)

    def test_gguf_cli_passes_kv_size_and_projection_to_agent(self):
        llamas = [m for m in models.catalog("Q4_K_M")
                  if m.repo == "bartowski/Llama-3.3-70B-Instruct-GGUF"]
        self.assertTrue(llamas)
        llama = max(llamas, key=lambda m: m.size)
        args = cli.build_parser().parse_args(llama.args(8192, False))
        self.assertEqual(args.kv_kib, llama.kv)
        self.assertAlmostEqual(args.size_gib, llama.size, places=2)
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["kv_kib"], llama.kv)
        self.assertAlmostEqual(opts["size_gib"], llama.size, places=2)
        # CLI manual sin --kv-kib/--size-gib: se toman del catalogo local.
        manual = cli.build_parser().parse_args([
            "up", "--repo", llama.repo, "--model-file", llama.file,
            "--context-limit", str(llama.limit)])
        opts_manual = cli.resolve_up_options(manual, {})
        self.assertEqual(opts_manual["kv_kib"], llama.kv)
        self.assertAlmostEqual(opts_manual["size_gib"], llama.size, places=2)
        qwen = next(m for m in models.catalog("Q4_K_M")
                    if m.repo == "sergiogmn/Qwen4-35B-A3B-Cyber-GGUF")
        with_vision = cli.resolve_up_options(
            cli.build_parser().parse_args(qwen.args(8192, True)), {})
        self.assertAlmostEqual(with_vision["projection_gib"], qwen.projection_gib, places=2)
        self.assertEqual(with_vision["mmproj_file"], qwen.projection)

    def test_remote_gguf_auto_context_uses_size_kv_mmproj_and_limit(self):
        resolve = self.agent.resolve_context
        llama = {"format": "gguf", "model_file": "Llama-3.3-70B-Instruct-Q4_K_M.gguf",
                 "size_gib": 39.6, "kv_kib": 320, "context_limit": 131072, "context": 0,
                 "mmproj_file": ""}
        # A100 40 GB: ni siquiera caben los pesos con la reserva 0.92.
        with self.assertRaises(RuntimeError):
            resolve(dict(llama), {"name": "NVIDIA A100", "vram_mib": 40960})
        # A100 80 GB: 65536 cabe, 131072 no (~84.4 GiB > 73.6 GiB).
        self.assertEqual(resolve(dict(llama), {"name": "NVIDIA A100", "vram_mib": 81920}),
                         65536)
        # Muse Glimmer: se ofrece hasta su limite real de 1M.
        muse = {"format": "gguf", "model_file": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                "size_gib": 14.61, "kv_kib": 52, "context_limit": 1048576, "context": 0,
                "mmproj_file": ""}
        self.assertEqual(resolve(dict(muse), {"name": "NVIDIA H200", "vram_mib": 140 * 1024}),
                         1048576)
        # mmproj en A100 40: reserva su tamano y elige 16384, no el tier ciego 32768.
        vision = {"format": "gguf", "model_file": "model-Q4_K_M.gguf",
                  "size_gib": 30.63, "kv_kib": 80, "context_limit": 131072, "context": 0,
                  "mmproj_file": "mmproj.gguf", "projection_gib": 0.84}
        self.assertEqual(resolve(vision, {"name": "NVIDIA A100", "vram_mib": 40960}), 16384)

    def test_remote_vllm_context_uses_092_not_095(self):
        params = {"format": "safetensors", "backend": "vllm-mistral-fork",
                  "size_gib": 58.94, "kv_kib": 16, "context_limit": 1048576,
                  "context": 0, "repo": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                  "alias": "nano", "model_file": "consolidated-00001-of-00004.safetensors",
                  "model_files": ["consolidated-00001-of-00004.safetensors"],
                  "port": 8090, "api_key": "k"}
        # ~84 GiB: con 0.95 cabria 1M; con el 0.92 real de vLLM no.
        gpu = {"name": "NVIDIA H100", "compute_capability": "9.0", "vram_mib": 86000}
        self.assertEqual(self.agent.resolve_context(dict(params), gpu), 524288)

    def test_kv_derivation_value_length_sliding_hybrid_and_mla(self):
        # value_length distinto de key_length.
        config = {"num_hidden_layers": 10, "num_attention_heads": 8,
                  "num_key_value_heads": 4, "key_length": 128, "value_length": 64,
                  "torch_dtype": "bfloat16"}
        self.assertEqual(models.kv_kib_from_config(config), 15)
        import struct

        def gguf_string(text):
            raw = text.encode("utf-8")
            return struct.pack("<Q", len(raw)) + raw
        meta = b"GGUF" + struct.pack("<IQQ", 3, 0, 7)
        meta += gguf_string("general.architecture") + struct.pack("<I", 8) + gguf_string("qwen3")
        for key, value in (("block_count", 36), ("context_length", 40960),
                           ("attention.head_count", 32), ("attention.head_count_kv", 8),
                           ("attention.key_length", 128), ("attention.value_length", 64)):
            meta += gguf_string("qwen3." + key) + struct.pack("<II", 4, value)
        kv, limit, known = models._gguf_profile(models._parse_gguf_metadata(meta))
        self.assertEqual((kv, limit, known), (108, 40960, True))
        # Hibrido sliding/full: solo las capas full pagan contexto completo.
        hybrid = {"num_hidden_layers": 4, "num_attention_heads": 4,
                  "num_key_value_heads": 2, "head_dim": 128, "torch_dtype": "bfloat16",
                  "max_position_embeddings": 32768, "sliding_window": 1024,
                  "layer_types": ["sliding_attention", "full_attention",
                                  "sliding_attention", "full_attention"]}
        self.assertEqual(models.kv_kib_from_config(hybrid), 3)
        full_only = dict(hybrid, layer_types=["full_attention"] * 4)
        self.assertEqual(models.kv_kib_from_config(full_only), 4)
        # Hibrido con capas sin KV (linear attention): no pagan KV completo.
        linear = dict(full_only, layer_types=["linear_attention", "full_attention",
                                              "linear_attention", "full_attention"])
        self.assertEqual(models.kv_kib_from_config(linear), 2)
        # MLA (DeepSeek V2/V3): latent comprimido + rope, no cabezas KV completas.
        mla = {"num_hidden_layers": 60, "num_attention_heads": 128,
               "kv_lora_rank": 512, "qk_rope_head_dim": 64, "torch_dtype": "bfloat16"}
        self.assertEqual(models.kv_kib_from_config(mla), 68)


if __name__ == "__main__":
    unittest.main()
