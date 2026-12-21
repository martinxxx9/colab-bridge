"""Pruebas offline de la parte 3 de la auditoría 1.5.0 (API, visión y rendimiento)."""
import hashlib
import importlib.util
import json
import os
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
        # Un vision_config vacio no declara vision; con contenido si.
        self.assertFalse(models.config_vision({"vision_config": {}}, "Custom"))
        self.assertTrue(models.config_vision({"vision_config": {"depth": 24}}, "Custom"))
        self.assertTrue(models.config_vision({}, "Qwen2_5_VLForConditionalGeneration"))
        self.assertTrue(models.config_vision({}, "Gemma3ForConditionalGeneration"))
        self.assertTrue(models.config_vision({}, "Mistral3ForConditionalGeneration"))
        self.assertTrue(models.config_vision({}, "Llama4ForConditionalGeneration"))
        self.assertTrue(models.config_vision({"model_type": "mistral3"}, "Custom"))
        self.assertTrue(models.config_vision({"model_type": "llama4"}, "Custom"))
        self.assertTrue(models.config_vision({"model_type": "qwen2_vl"}, "Custom"))
        self.assertFalse(models.config_vision({"model_type": "qwen2_vl_audio"}, "Custom"))
        self.assertFalse(models.config_vision({"model_type": "vision_encoder"}, "Custom"))
        data = self._safetensors_data({
            "architectures": ["Qwen3VLForConditionalGeneration"],
            "model_type": "qwen3_vl", "max_position_embeddings": 131072})
        with mock.patch.object(models, "hf_json", return_value=data):
            model = models.search("org/vl")[0]
        self.assertTrue(model.vision)

    def test_smoke_vision_timeout_is_capped_leaving_time_for_text(self):
        captured = {}
        body = {"choices": [{"message": {"content": "OK"}}]}

        def fake_vision(base, key, model, timeout=600, backend="llamacpp"):
            captured["timeout"] = timeout
            return False, "vision: timeout"

        with mock.patch.object(cli, "smoke_vision", side_effect=fake_vision), \
                mock.patch.object(cli, "http_json", return_value=(200, body, "")):
            report = {}
            good, detail = cli.smoke_chat("http://localhost", "k", "m", timeout=600,
                                          has_vision=True, vision_report=report)
        self.assertTrue(good, detail)
        self.assertLessEqual(captured["timeout"], cli.VISION_SMOKE_TIMEOUT)
        self.assertGreater(captured["timeout"], 0)
        self.assertFalse(report["ok"])
        self.assertIn("aviso: vision", detail)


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
        self.assertEqual(parser("LlamaForCausalLM", "llama", "meta-llama/Llama-4-Scout"), "llama4_json")
        self.assertEqual(parser("LlamaForCausalLM", "llama", "org/CodeLlama-7b"), "")
        self.assertEqual(parser("LlamaForCausalLM", "llama", "org/Vicuna-7b"), "")
        self.assertEqual(parser("LlamaForCausalLM", "llama", ""), "")
        self.assertEqual(parser("MistralForCausalLM", "mistral", "org/Mistral-7B-Instruct-v0.3"),
                         "mistral")
        self.assertEqual(parser("MistralForCausalLM", "mistral", "mistralai/Mistral-7B-v0.1"), "")
        self.assertEqual(parser("MistralForCausalLM", "mistral",
                                "mistralai/Mistral-7B-Instruct-v0.2"), "")
        self.assertEqual(parser("PixtralForConditionalGeneration", "pixtral", "org/Pixtral"), "mistral")
        self.assertEqual(parser("MixtralForCausalLM", "mixtral", "mistralai/Mixtral-8x7B"), "")
        self.assertEqual(parser("DeepseekV3ForCausalLM", "deepseek_v3", "org/DeepSeek-V3"),
                         "deepseek_v3")
        self.assertEqual(parser("DeepseekV3ForCausalLM", "deepseek_v3", "org/DeepSeek-V3.1"),
                         "deepseek_v31")
        self.assertEqual(parser("DeepseekV3ForCausalLM", "deepseek_v3", "org/DeepSeek-R1"), "")
        self.assertEqual(parser("DeepseekV3ForCausalLM", "deepseek_v3",
                                "org/DeepSeek-R1-Distill-Qwen-32B"), "")
        self.assertEqual(parser("Glm4ForCausalLM", "glm4", "org/GLM-4-9B-Instruct"), "")
        self.assertEqual(parser("Glm4ForCausalLM", "glm4", "org/GLM-4.5-Air"), "glm45")
        self.assertEqual(parser("Glm4ForCausalLM", "glm4", "org/GLM-5"), "")
        # Granite/OpenAI no tienen parser verificado para la vLLM fijada.
        self.assertEqual(parser("GraniteForCausalLM", "granite", "org/granite"), "")
        self.assertEqual(parser("GptOssForCausalLM", "gpt_oss", "org/gpt-oss-20b"), "")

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

    def test_progress_counts_real_hashed_incomplete_under_download_cache(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = tmp / "models" / "org" / "model"
        download = folder / ".cache" / "huggingface" / "download"
        download.mkdir(parents=True)
        short = agent._hf_short_hash("model.gguf.metadata")
        temp_file = download / f"{short}.e5f60708.incomplete"
        temp_file.write_bytes(b"x" * 1234)
        (folder / "unrelated.incomplete").write_bytes(b"u" * 999)
        self.assertEqual(agent._download_progress_bytes(folder, ["model.gguf"]), 1234)
        temp_file.write_bytes(b"x" * 5000)
        self.assertEqual(agent._download_progress_bytes(folder, ["model.gguf"]), 5000)

    def test_growing_hashed_incomplete_does_not_trigger_false_stall(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = tmp / "models" / "org" / "model"
        download = folder / ".cache" / "huggingface" / "download"
        download.mkdir(parents=True)
        short = agent._hf_short_hash("model.gguf.metadata")
        temp_file = download / f"{short}.aabbccdd.incomplete"
        worker = (
            "import time, pathlib\n"
            f"p = pathlib.Path({str(temp_file)!r})\n"
            "for _ in range(20):\n"
            "    with p.open('ab') as f: f.write(b'x' * 1024)\n"
            "    time.sleep(0.04)\n"
        )
        with mock.patch.object(agent, "HF_STALL_TIMEOUT", 0.35), \
                mock.patch.object(agent, "HF_DOWNLOAD_DEADLINE", 5.0):
            agent._run_hf_download_worker(
                "modelo", {"mode": "snapshot"},
                lambda: agent._download_progress_bytes(folder, ["model.gguf"]),
                interval=0.05, worker_code=worker)
        self.assertGreaterEqual(temp_file.stat().st_size, 20 * 1024)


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
            # Llamada directa con cache valida: el sidecar evita re-hashear.
            self.assertEqual(agent.ensure_safetensors(
                "org/model", files, 0.01, sizes, hashes), folder)
            self.assertEqual(digest.call_count, 1)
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

    def test_cmd_login_has_generous_timeout_and_idle_watchdog(self):
        with mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(cli, "colab_command", return_value=["colab.exe", "sessions"]), \
                mock.patch.object(cli, "run_stream", return_value=(0, "OK")) as run:
            self.assertEqual(cli.cmd_login(SimpleNamespace()), 0)
        idle = run.call_args.kwargs.get("idle_timeout")
        total = run.call_args.kwargs.get("timeout")
        self.assertIsNotNone(idle)
        self.assertGreaterEqual(idle, 600)
        self.assertTrue(total is None or total >= 900)
        self.assertGreaterEqual(total if total is not None else 900, idle)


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
        officials = [m for m in models.catalog("Q4_K_M")
                     if m.repo == "ggml-org/Qwen4-35B-A3B-GGUF"]
        self.assertTrue(officials)
        official = max(officials, key=lambda m: m.size)
        args = cli.build_parser().parse_args(official.args(8192, False))
        self.assertEqual(args.kv_kib, official.kv)
        self.assertAlmostEqual(args.size_gib, official.size, places=2)
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["kv_kib"], official.kv)
        self.assertAlmostEqual(opts["size_gib"], official.size, places=2)
        # CLI manual sin --kv-kib/--size-gib: se toman del catalogo local.
        manual = cli.build_parser().parse_args([
            "up", "--repo", official.repo, "--model-file", official.file,
            "--context-limit", str(official.limit)])
        opts_manual = cli.resolve_up_options(manual, {})
        self.assertEqual(opts_manual["kv_kib"], official.kv)
        self.assertAlmostEqual(opts_manual["size_gib"], official.size, places=2)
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

    def test_unknown_size_or_vram_is_rejected_instead_of_blind_tiers(self):
        resolve = self.agent.resolve_context
        with self.assertRaisesRegex(RuntimeError, "--size-gib"):
            resolve({"format": "gguf", "model_file": "manual-70b.gguf", "context": 32768},
                    {"name": "NVIDIA A100", "vram_mib": 40960})
        with self.assertRaisesRegex(RuntimeError, "--size-gib"):
            resolve({"format": "gguf", "model_file": "x.gguf", "size_gib": 0, "context": 0},
                    {"name": "NVIDIA A100", "vram_mib": 40960})
        with self.assertRaises(RuntimeError):
            resolve({"format": "gguf", "model_file": "x.gguf", "size_gib": 20,
                     "kv_kib": 128, "context": 0}, {"name": "NVIDIA A100", "vram_mib": 0})

    def test_catalog_fallback_only_lends_limit_not_kv_or_size(self):
        args = cli.build_parser().parse_args([
            "up", "--repo", "unsloth/Qwen3.5-9B-GGUF",
            "--model-file", "otro-archivo-Q8_0.gguf", "--no-mmproj"])
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["context_limit"], 262144)
        self.assertEqual(opts["kv_kib"], models.UNKNOWN_KV_KIB)
        self.assertFalse(opts["kv_known"])
        self.assertEqual(opts["size_gib"], 0.0)
        self.assertEqual(opts["projection_gib"], 0.0)

    def test_inherited_kv_size_projection_require_same_repo(self):
        args = cli.build_parser().parse_args([
            "up", "--repo", "org/nuevo", "--model-file", "n.gguf", "--no-mmproj"])
        previous = {"session": cli.DEFAULT_SESSION, "repo": "org/viejo",
                    "kv_kib": 999, "kv_known": True, "size_gib": 12.0,
                    "projection_gib": 0.5}
        opts = cli.resolve_up_options(args, previous)
        self.assertEqual(opts["kv_kib"], models.UNKNOWN_KV_KIB)
        self.assertFalse(opts["kv_known"])
        self.assertEqual(opts["size_gib"], 0.0)
        self.assertEqual(opts["projection_gib"], 0.0)
        same_args = cli.build_parser().parse_args([
            "up", "--repo", "org/viejo", "--model-file", "n.gguf", "--no-mmproj"])
        same = cli.resolve_up_options(same_args, previous)
        self.assertEqual(same["kv_kib"], 999)
        self.assertAlmostEqual(same["size_gib"], 12.0)

    def test_unknown_context_limit_caps_gguf_auto_to_conservative_limit(self):
        resolve = self.agent.resolve_context
        params = {"format": "gguf", "model_file": "x.gguf", "size_gib": 14.61,
                  "kv_kib": 52, "context_limit": 0, "context": 0, "mmproj_file": ""}
        gpu = {"name": "NVIDIA H200", "vram_mib": 140 * 1024}
        self.assertEqual(resolve(dict(params), gpu), 32768)
        self.assertEqual(resolve(dict(params, context=1048576), gpu), 32768)

    def test_remote_sliding_kv_does_not_underestimate_intermediate_context(self):
        agent = self.agent
        # sliding 128 KiB/tok con ventana 8192: a 4096 tokens ocupa 0,5 GiB,
        # no los 0,125 GiB del promedio lineal.
        params = {"format": "gguf", "model_file": "sliding.gguf", "size_gib": 10.0,
                  "kv_kib": 32, "kv_full_kib": 0, "kv_sliding_kib": 128, "kv_window": 8192,
                  "context_limit": 32768, "context": 0, "mmproj_file": ""}
        self.assertAlmostEqual(
            agent.estimate_memory_gib(10.0, 32, 4096, "llamacpp", 0.0, 0, 128, 8192),
            12.9, places=2)
        with self.assertRaises(RuntimeError):
            agent.resolve_context(dict(params), {"name": "NVIDIA A100", "vram_mib": 14000})
        # El pipeline CLI/modelo transmite el desglose sliding.
        model = models.Model("H", "org/h.gguf", "h.gguf", "General", 10.0, 32, 32768,
                             kv_full=0, kv_sliding=128, kv_window=8192)
        opts = cli.resolve_up_options(
            cli.build_parser().parse_args(model.args(8192, False)), {})
        self.assertEqual((opts["kv_full_kib"], opts["kv_sliding_kib"], opts["kv_window"]),
                         (0, 128, 8192))

    def test_gpu_compatibility_classifies_with_092_budget(self):
        params = {"format": "gguf", "backend": "llamacpp", "model_file": "x.gguf",
                  "size_gib": 10.0, "kv_kib": 0, "mmproj_file": ""}
        state, reason = self.agent.gpu_compatibility(
            params, {"name": "NVIDIA A100", "vram_mib": 13312}, context=0)
        self.assertEqual((state, reason), ("incompatible", "vram"))
        reducing = {"format": "gguf", "backend": "llamacpp", "model_file": "x.gguf",
                    "size_gib": 10.0, "kv_kib": 128, "mmproj_file": ""}
        state, reason = self.agent.gpu_compatibility(
            reducing, {"name": "NVIDIA A100", "vram_mib": 20480}, context=65536)
        self.assertEqual((state, reason), ("limited", "reduce-context"))

    def test_bootstrap_validation_accepts_and_bounds_new_resource_params(self):
        valid = {"format": "gguf", "backend": "llamacpp", "repo": "org/model",
                 "model_file": "model.gguf", "mmproj_file": "mmproj.gguf", "alias": "model",
                 "context": 4096, "output": 1024, "port": 8090, "llama_tag": "b13489",
                 "size_gib": 30.63, "projection_gib": 0.84, "download_gib": 31.47,
                 "kv_kib": 80, "kv_full_kib": 2, "kv_sliding_kib": 2, "kv_window": 1024}
        self.agent.validate_bootstrap_params(valid)
        bad = [
            dict(valid, size_gib=-1), dict(valid, size_gib=float("nan")),
            dict(valid, projection_gib=-0.1), dict(valid, projection_gib=float("inf")),
            dict(valid, kv_kib=-1), dict(valid, kv_full_kib="x"),
            dict(valid, kv_sliding_kib=-2), dict(valid, kv_window=1048577),
            dict(valid, kv_window=True),
        ]
        for case in bad:
            with self.subTest(case=case), self.assertRaises(RuntimeError):
                self.agent.validate_bootstrap_params(case)


class UpStateAuditTests(unittest.TestCase):
    def _run_up(self, smoke_side_effect, bootstrap_extra=None, args_extra=()):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        bootstrap = {"ok": True, "reused": False, "gpu_name": "NVIDIA A100",
                     "vram_gib": 40.0, "driver": "1", "context": 8192, "output": 4096,
                     "alias": cli.DEFAULT_ALIAS, "served_model_id": cli.DEFAULT_ALIAS,
                     "port": 8090, "api_key": "k", "instance_id": "i", "config_hash": "h"}
        bootstrap.update(bootstrap_extra or {})
        args = cli.build_parser().parse_args([
            "up", "--session", "s", "--no-configure", "--tunnel", "ssh", *args_extra])
        patches = [
            mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab.exe")),
            mock.patch.object(cli, "get_sessions", return_value={"s": {"hardware": "A100"}}),
            mock.patch.object(cli, "ensure_ssh_identity", return_value=Path("key")),
            mock.patch.object(cli, "port_in_use", return_value=False),
            mock.patch.object(cli, "run_remote", return_value=(0, "", bootstrap)),
            mock.patch.object(cli, "open_ssh_tunnel",
                              return_value=("http://127.0.0.1:18080/v1", 123)),
            mock.patch.object(cli, "check_endpoint",
                              return_value={"ok": True, "health_status": 200,
                                            "models_status": 200,
                                            "models": [cli.DEFAULT_ALIAS], "detail": ""}),
            mock.patch.object(cli, "smoke_chat", side_effect=smoke_side_effect),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.assertEqual(cli.cmd_up(args), 0)
        state = json.loads(cli.state_path().read_text(encoding="utf-8"))
        self.last_tmp = tmp
        return state

    def test_up_degrades_vision_and_uses_vision_report_for_state(self):
        def smoke(base, key, model, backend="llamacpp", has_vision=False, vision_report=None):
            if isinstance(vision_report, dict):
                vision_report.update(ok=False, detail="vision: wrong color")
            return True, "0.2s; aviso: vision no disponible (vision: wrong color)"

        state = self._run_up(smoke)
        self.assertTrue(state["chat_ok"])
        self.assertFalse(state["vision_ok"])
        self.assertTrue(state["active"])

    def test_up_declares_tools_unsupported_without_testing_them(self):
        def smoke(base, key, model, backend="llamacpp", has_vision=False, vision_report=None):
            if isinstance(vision_report, dict):
                vision_report["ok"] = True
            return True, "0.2s"

        with mock.patch.object(cli, "test_tools", return_value=True) as test_tools:
            state = self._run_up(smoke, {"tools_supported": False},
                                 args_extra=["--test-tools"])
        self.assertFalse(state["tools_supported"])
        self.assertFalse(state["tools_ok"])
        test_tools.assert_not_called()


if __name__ == "__main__":
    unittest.main()
