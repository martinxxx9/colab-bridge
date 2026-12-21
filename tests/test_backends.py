import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import backends
import colab_t3 as cli
import models

ROOT = Path(__file__).resolve().parent.parent


def load_agent():
    spec = importlib.util.spec_from_file_location("remote_agent", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def nemochonk():
    return next(m for m in models.catalog("Q4_K_M") if m.format == "safetensors")


class BackendRegistryTests(unittest.TestCase):
    def test_registry_is_extensible_and_honest(self):
        self.assertTrue(backends.BACKENDS["llamacpp"].available)
        self.assertTrue(backends.BACKENDS["vllm"].available)
        self.assertTrue(backends.BACKENDS["vllm-mistral-fork"].available)
        for future in ("sglang", "transformers"):
            self.assertFalse(backends.BACKENDS[future].available)
            self.assertTrue(backends.BACKENDS[future].reason)

    def test_choose_backend(self):
        self.assertEqual(backends.choose_backend("gguf")[0], "llamacpp")
        self.assertEqual(backends.choose_backend(
            "safetensors", "Qwen3ForCausalLM")[0], "vllm")
        self.assertEqual(backends.choose_backend(
            "safetensors", "", "", ["params.json", "tekken.json"])[0],
            "vllm-mistral-fork")
        backend, reason = backends.choose_backend("safetensors", "InventadaForCausalLM")
        self.assertEqual(backend, "")
        self.assertEqual(reason, "unknown-architecture")

    def test_moe_memory_uses_total_params(self):
        model = nemochonk()
        # 58.94 GiB de pesos totales aunque solo active 6.7B por token.
        self.assertGreater(model.memory(4096), 58.94)
        self.assertLess(model.memory(4096), 70)
        self.assertGreater(model.memory(4096, vision=True), model.memory(4096))
        self.assertEqual(model.license, "mistral-5-ecosystem-open-weight-license")
        self.assertEqual(model.context(79.6), 524288)  # H100: no 1M a la fuerza
        self.assertEqual(model.context(140), 1048576)  # H200

    def test_gpu_gating_nemochonk(self):
        model = nemochonk()
        cases = [
            ("NVIDIA H100 80GB HBM3", "9.0", 79.6, "compatible"),
            ("NVIDIA H200", "9.0", 140, "compatible"),
            ("NVIDIA A100-SXM4-80GB", "8.0", 79.6, "incompatible"),
            ("NVIDIA L4", "8.9", 22.5, "incompatible"),
            ("Tesla T4", "7.5", 15, "incompatible"),
            ("NVIDIA RTX PRO 6000 Blackwell", "12.0", 95, "incompatible"),
        ]
        for name, cc, vram, expected in cases:
            state, _reason = model.compatibility(name, vram, cc, 524288)
            self.assertEqual(state, expected, name)
        # Sin compute capability, el nombre conocido tambien decide.
        self.assertEqual(model.compatibility("NVIDIA A100", 79.6)[0], "incompatible")
        self.assertEqual(model.compatibility("GPU rara", 79.6)[0], "incompatible")

    def test_catalog_nemochonk_specs(self):
        model = nemochonk()
        self.assertEqual(model.repo, "mistralai/NemoChonk-Nano-95B-A7B-Preview")
        self.assertEqual((model.params_total_b, model.params_active_b), (95.2, 6.7))
        self.assertEqual(model.limit, 1048576)
        self.assertAlmostEqual(model.size, 58.94, places=2)
        self.assertIn("MXFP4", model.quant_label)
        self.assertIn("MXFP8", model.quant_label)
        self.assertEqual(model.backend, "vllm-mistral-fork")
        self.assertEqual(len([f for f in model.files if f.endswith(".safetensors")]), 4)
        self.assertIn("params.json", model.files)
        self.assertIn("tekken.json", model.files)
        # La cuantizacion GGUF no lo duplica ni lo altera.
        self.assertEqual(len([m for m in models.catalog("Q6_K")
                              if m.format == "safetensors"]), 1)

    def test_serve_and_install_commands(self):
        cmd = backends.serve_command(
            "vllm-mistral-fork", model="/content/models/x", alias="nano",
            port=8090, api_key="k", context=524288)
        for flag in ("--tokenizer-mode", "--config-format", "--load-format",
                     "--reasoning-parser", "--tool-call-parser",
                     "--enable-auto-tool-choice", "--max-model-len"):
            self.assertIn(flag, cmd)
        self.assertIn("mistral", cmd)
        self.assertNotIn("--trust-remote-code", cmd)
        self.assertNotIn("--quantization", cmd)
        install = backends.mistral_fork_install_commands("/content/colab-t3")
        flat = " ".join(" ".join(c) for c in install)
        self.assertIn("Mistral5-NemoChonk-Preview", flat)
        self.assertIn("mistral-common==2.0.0rc1", flat)
        self.assertIn("setuptools==80.9.0", flat)
        self.assertIn("setuptools-rust==1.13.0", flat)
        self.assertNotIn(">=", flat)
        self.assertNotIn("<", flat)
        self.assertEqual(backends.mistral_fork_env()["VLLM_PRECOMPILED_WHEEL_COMMIT"],
                         "5443de9e975463966b139b7d0432f074b3f0cfc2")

    def test_redact(self):
        text = backends.redact("vllm serve x --api-key secreto123 hf_abcdefgh1234",
                               ["secreto123"])
        self.assertNotIn("secreto123", text)
        self.assertNotIn("hf_abcdefgh", text)


class SearchTests(unittest.TestCase):
    def siblings(self, files):
        return {"siblings": [{"rfilename": name, "size": size} for name, size in files]}

    def test_search_gguf_still_works(self):
        data = self.siblings([("model-Q4_K_M.gguf", 5 * 2**30),
                              ("mmproj.gguf", 2**30)])
        with patch.object(models, "hf_json", return_value=data):
            results = models.search("https://huggingface.co/org/model-GGUF")
        self.assertEqual([m.format for m in results], ["gguf"])
        self.assertEqual(results[0].backend, "llamacpp")

    def test_abiray_gsq_shards_and_direct_url(self):
        main = "Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
        ngrams = ["ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf",
                  "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"]
        data = self.siblings([(main, 16 * 2**30), (ngrams[0], 10 * 2**30),
                              (ngrams[1], 20 * 2**30), ("mmproj-test.gguf", 2**20)])
        with patch.object(models, "hf_json", return_value=data):
            results = models.search("https://huggingface.co/" + models.ABIRAY_GSQ_REPO)
            self.assertEqual(len(results), 2)
            self.assertEqual({m.files[1] for m in results}, set(ngrams))
            self.assertTrue(all(m.size == 16 for m in results))
            direct = ("https://huggingface.co/" + models.ABIRAY_GSQ_REPO
                      + "/blob/main/" + main)
            filtered = models.search(direct)
            self.assertEqual(len(filtered), 2)
            self.assertTrue(all(m.file == main for m in filtered))
            by_name = models.search(main)
            self.assertEqual(len(by_name), 2)
            self.assertTrue(all(m.file == main for m in by_name))
        args = cli.build_parser().parse_args(results[0].args(8192, False))
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["format"], "gguf")
        self.assertEqual(opts["model_files"], list(results[0].files))
        self.assertEqual(opts["download_gib"], results[0].download_gib)

    def test_complete_gguf_shard_group_is_downloadable(self):
        data = self.siblings([("model-00001-of-00002.gguf", 4 * 2**30),
                              ("model-00002-of-00002.gguf", 4 * 2**30)])
        with patch.object(models, "hf_json", return_value=data):
            results = models.search("org/model")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].files,
                         ("model-00001-of-00002.gguf", "model-00002-of-00002.gguf"))
        self.assertEqual(results[0].size, 8)
        args = cli.build_parser().parse_args(results[0].args(8192, False))
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["format"], "gguf")
        self.assertEqual(opts["model_files"], list(results[0].files))
        cli_args = cli.build_parser().parse_args([
            "up", "--repo", "org/model", "--format", "gguf",
            "--model-files", ",".join(results[0].files)])
        self.assertEqual(cli.resolve_up_options(cli_args, {})["model_file"], results[0].file)
        single = self.siblings([("single-00001-of-00001.gguf", 2**30)])
        with patch.object(models, "hf_json", return_value=single):
            self.assertEqual(len(models.search("org/single")), 1)

    def test_search_safetensors_multishard(self):
        data = self.siblings([
            ("model-00001-of-00002.safetensors", 4 * 2**30),
            ("model-00002-of-00002.safetensors", 4 * 2**30),
            ("model.safetensors.index.json", 10000),
            ("config.json", 1000), ("tokenizer.json", 2000),
            ("generation_config.json", 500),
            ("modeling_evil.py", 5000), ("README.md", 1000),
        ])
        data["config"] = {"architectures": ["Qwen3ForCausalLM"],
                          "model_type": "qwen3", "max_position_embeddings": 131072}
        data["safetensors_index"] = {"weight_map": {
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors"}}
        with patch.object(models, "hf_json", return_value=data):
            results = models.search("org/qwen3")
        self.assertEqual(len(results), 1)
        model = results[0]
        self.assertEqual((model.format, model.backend), ("safetensors", "vllm"))
        self.assertEqual(model.limit, 131072)
        self.assertAlmostEqual(model.size, 8.0, places=1)
        self.assertNotIn("modeling_evil.py", model.files)
        self.assertNotIn("README.md", model.files)
        self.assertEqual(len(model.file_sizes), len(model.files))
        self.assertTrue(all(size > 0 for size in model.file_sizes))
        index = model.files.index("model.safetensors.index.json")
        self.assertEqual(model.file_sizes[index], 10000)
        # El config.json se pide para derivar KV/arquitectura si falta.
        self.assertEqual(model.kv_known, False)  # offline sin config.json completo
        self.assertEqual(model.kv, models.UNKNOWN_KV_KIB)

    def test_safetensors_index_excludes_variants_and_rejects_missing_shards(self):
        siblings = [
            {"rfilename": "model-00001-of-00002.safetensors", "size": 4 * 2**30,
             "lfs": {"sha256": "a" * 64}},
            {"rfilename": "model-00002-of-00002.safetensors", "size": 4 * 2**30,
             "lfs": {"sha256": "b" * 64}},
            {"rfilename": "model-fp16.safetensors", "size": 16 * 2**30},
            {"rfilename": "lora/adapter.safetensors", "size": 2**30},
            {"rfilename": "model.safetensors.index.json", "size": 1000},
            {"rfilename": "config.json", "size": 1000},
            {"rfilename": "tokenizer.json", "size": 2000},
        ]
        data = {"siblings": siblings,
                "safetensors_index": {"weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors"}},
                "config": {"architectures": ["Qwen3ForCausalLM"],
                           "model_type": "qwen3", "max_position_embeddings": 131072,
                           "num_hidden_layers": 36, "num_attention_heads": 32,
                           "num_key_value_heads": 8, "head_dim": 128}}
        with patch.object(models, "hf_json", return_value=data):
            model = models.search("org/qwen3")[0]
        self.assertEqual(model.backend, "vllm")
        self.assertEqual(model.files, (
            "config.json", "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors", "model.safetensors.index.json",
            "tokenizer.json"))
        self.assertNotIn("model-fp16.safetensors", model.files)
        self.assertNotIn("lora/adapter.safetensors", model.files)
        self.assertEqual(model.kv, 144)
        self.assertTrue(model.kv_known)
        self.assertEqual(model.file_hashes[model.files.index("model-00001-of-00002.safetensors")],
                         "a" * 64)
        # Un shard ausente lo marca incompatible, nunca instalable.
        broken = {"siblings": siblings[:1] + siblings[2:],
                  "safetensors_index": data["safetensors_index"],
                  "config": data["config"]}
        with patch.object(models, "hf_json", return_value=broken):
            bad = models.search("org/qwen3")[0]
        self.assertEqual(bad.backend, "")
        self.assertIn("shard", bad.note.lower())
        args = cli.build_parser().parse_args(model.args(131072, False))
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["model_sizes"], list(model.file_sizes))
        self.assertEqual(opts["model_hashes"], list(model.file_hashes))
        # Sin indice y con varios safetensors no se adivina el conjunto.
        ambiguous = {"siblings": [siblings[0], siblings[2], siblings[5], siblings[6]],
                     "config": data["config"]}
        with patch.object(models, "hf_json", return_value=ambiguous):
            self.assertEqual(models.search("org/qwen3")[0].backend, "")

    def test_safetensors_index_downloaded_from_hf_and_subfolders_rejected(self):
        siblings = [
            {"rfilename": "model-00001-of-00002.safetensors", "size": 4 * 2**30},
            {"rfilename": "model-00002-of-00002.safetensors", "size": 4 * 2**30},
            {"rfilename": "model.safetensors.index.json", "size": 1000},
            {"rfilename": "config.json", "size": 1000},
            {"rfilename": "tokenizer.json", "size": 2000},
        ]
        index = {"weight_map": {"a": "model-00001-of-00002.safetensors",
                                "b": "model-00002-of-00002.safetensors"}}
        config = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
                  "max_position_embeddings": 131072, "num_hidden_layers": 36,
                  "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128}
        # Camino real de produccion: el indice se descarga con hf_file_json.
        with patch.object(models, "hf_json", return_value={
                "siblings": siblings, "config": config}), \
                patch.object(models, "hf_file_json", return_value=index) as fetch:
            model = models.search("org/qwen3")[0]
        fetch.assert_called_once_with("org/qwen3", "model.safetensors.index.json")
        self.assertEqual(model.backend, "vllm")
        self.assertEqual(model.kv, 144)
        # Indice en subcarpeta o shards en subcarpeta: incompatible con nota clara.
        nested_index = [dict(item, rfilename="variant/" + item["rfilename"])
                        for item in siblings]
        with patch.object(models, "hf_json", return_value={
                "siblings": nested_index, "config": config}), \
                patch.object(models, "hf_file_json") as fetch:
            bad = models.search("org/qwen3")[0]
            fetch.assert_not_called()
        self.assertEqual(bad.backend, "")
        self.assertIn("subcarpeta", bad.note.lower())
        bad_index = {"weight_map": {"a": "variant/model-00001-of-00002.safetensors"}}
        with patch.object(models, "hf_json", return_value={
                "siblings": siblings, "config": config}), \
                patch.object(models, "hf_file_json", return_value=bad_index):
            bad2 = models.search("org/qwen3")[0]
        self.assertEqual(bad2.backend, "")
        self.assertIn("subcarpeta", bad2.note.lower())
        # Config/tokenizer de otra variante en subcarpeta no cuentan como raiz.
        mixed = [
            {"rfilename": "model.safetensors", "size": 2 * 2**30},
            {"rfilename": "variant/config.json", "size": 1000},
            {"rfilename": "variant/tokenizer.json", "size": 2000},
        ]
        with patch.object(models, "hf_json", return_value={
                "siblings": mixed, "config": {}}):
            bad3 = models.search("org/mixed")[0]
        self.assertEqual(bad3.backend, "")
        self.assertIn("raíz", bad3.note.lower())
        self.assertFalse(any("/" in f for f in bad3.files))

    def test_safetensors_requires_config_and_tokenizer(self):
        base = [{"rfilename": "model.safetensors", "size": 2 * 2**30}]
        config = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}
        with patch.object(models, "hf_json", return_value={
                "siblings": base, "config": config}):
            model = models.search("org/noconfig")[0]
        self.assertEqual(model.backend, "")
        self.assertIn("config", model.note.lower())
        with patch.object(models, "hf_json", return_value={
                "siblings": base + [{"rfilename": "config.json", "size": 100}],
                "config": config}):
            model = models.search("org/notokenizer")[0]
        self.assertEqual(model.backend, "")
        self.assertIn("tokenizador", model.note.lower())

    def test_search_mistral_native(self):
        data = self.siblings([
            ("consolidated-00001-of-00001.safetensors", 10 * 2**30),
            ("params.json", 3908), ("tekken.json", 33528416),
        ])
        with patch.object(models, "hf_json", return_value=data):
            model = models.search("mistralai/otro-nativo")[0]
        self.assertEqual(model.backend, "vllm-mistral-fork")
        self.assertIn("tekken.json", model.files)

    def test_search_unknown_architecture_is_incompatible(self):
        data = self.siblings([("model.safetensors", 2**31), ("config.json", 100),
                              ("tokenizer.json", 2000)])
        data["config"] = {"architectures": ["InventadaForCausalLM"]}
        with patch.object(models, "hf_json", return_value=data):
            model = models.search("org/rara")[0]
        self.assertEqual(model.backend, "")
        self.assertIn("no verificada", model.note)
        args = cli.build_parser().parse_args(
            ["up", "--repo", "org/rara", "--format", "safetensors",
             "--architecture", "InventadaForCausalLM",
             "--model-files", "model.safetensors,config.json"])
        with self.assertRaises(cli.ToolError):
            cli.resolve_up_options(args, {})

    def test_cli_rejects_repo_code_files(self):
        args = cli.build_parser().parse_args(
            ["up", "--repo", "org/x", "--format", "safetensors",
             "--backend", "vllm", "--model-files", "model.safetensors,evil.py"])
        with self.assertRaises(cli.ToolError):
            cli.resolve_up_options(args, {})

    def test_cli_nemochonk_auto_backend(self):
        model = nemochonk()
        args = cli.build_parser().parse_args(model.args(524288, True))
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["backend"], "vllm-mistral-fork")
        self.assertEqual(opts["format"], "safetensors")
        self.assertEqual(opts["mmproj_file"], "")
        self.assertTrue(opts["vision"])
        self.assertEqual(len(opts["model_files"]), 7)
        self.assertEqual(len(opts["model_sizes"]), 7)
        self.assertEqual(opts["model_sizes"][0], 19998636842)
        self.assertEqual(len(opts["model_hashes"]), 7)
        self.assertEqual(len(opts["model_hashes"][0]), 64)


class RemoteAgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = load_agent()

    def params(self, **extra):
        base = {"format": "safetensors", "backend": "vllm-mistral-fork",
                "size_gib": 58.94, "kv_kib": 16, "context_limit": 1048576,
                "context": 0, "repo": backends.NEMOCHONK_REPO,
                "alias": "nano", "model_file": "consolidated-00001-of-00004.safetensors",
                "model_files": list(backends.NEMOCHONK_FILES),
                "port": 8090, "api_key": "k"}
        base.update(extra)
        return base

    def test_agent_constants_match_backends(self):
        self.assertEqual(self.agent.MISTRAL_FORK_REPO, backends.MISTRAL_FORK_REPO)
        self.assertEqual(self.agent.MISTRAL_FORK_WHEEL_COMMIT,
                         backends.MISTRAL_FORK_WHEEL_COMMIT)
        cmd = self.agent.serve_command("vllm-mistral-fork", "/m", "nano", 8090, "k", 524288)
        self.assertNotIn("--trust-remote-code", cmd)
        self.assertIn("--load-format", cmd)

    def test_remote_gating_before_download(self):
        for name, cc, vram in [("NVIDIA A100-SXM4-80GB", "8.0", 81920),
                               ("NVIDIA L4", "8.9", 23028),
                               ("Tesla T4", "7.5", 15360),
                               ("NVIDIA RTX PRO 6000", "12.0", 98304)]:
            gpu = {"name": name, "compute_capability": cc, "vram_mib": vram}
            with self.assertRaises(RuntimeError) as ctx:
                self.agent.resolve_context(self.params(), gpu)
            self.assertIn("No se ha descargado", str(ctx.exception))
        gpu = {"name": "NVIDIA H100", "compute_capability": "9.0", "vram_mib": 81559}
        self.assertEqual(self.agent.resolve_context(self.params(), gpu), 524288)
        self.assertEqual(self.agent.resolve_context(
            self.params(context=1048576), gpu), 524288)

    def test_download_cache_and_patterns(self):
        agent = load_agent()
        with tempfile.TemporaryDirectory() as tmp:
            agent.MODELS = Path(tmp)
            agent.WORK = Path(tmp) / "work"
            hub = Mock()
            def fake_snapshot(repo_id, local_dir, allow_patterns):
                for name in allow_patterns:
                    path = Path(local_dir) / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"x" * (2 * 1024 * 1024
                                             if name.endswith(".safetensors") else 10))
            hub.snapshot_download.side_effect = fake_snapshot
            agent.ensure_hf_hub = lambda: hub
            files = ["a.safetensors", "config.json", "tokenizer.json"]
            folder = agent.ensure_safetensors("org/model", files, 0.01)
            self.assertTrue((folder / "a.safetensors").is_file())
            hub.snapshot_download.assert_called_once()
            self.assertEqual(hub.snapshot_download.call_args.kwargs["allow_patterns"], files)
            # Segunda vez: cache completa, sin duplicados.
            agent.ensure_safetensors("org/model", files, 0.01)
            hub.snapshot_download.assert_called_once()
            with self.assertRaises(RuntimeError):
                agent.ensure_safetensors("org/model", ["evil.py"], 0)
            # Cache remota: valida tamano exacto y SHA-256 (LFS OID) antes de reutilizar.
            sizes = [2 * 1024 * 1024, 10, 10]
            hashes = ["", __import__("hashlib").sha256(b"x" * 10).hexdigest(), ""]
            self.assertTrue(agent.safetensors_cached(folder, files, sizes, hashes))
            self.assertFalse(agent.safetensors_cached(folder, files, [2 * 1024 * 1024 + 1, 10, 10], hashes))
            self.assertFalse(agent.safetensors_cached(folder, files, sizes,
                                                      ["", "0" * 64, ""]))
            (folder / "config.json").write_bytes(b"brokendata")
            self.assertFalse(agent.safetensors_cached(folder, files, sizes, hashes))

    def test_ensure_safetensors_rejects_wrong_hash_after_download(self):
        agent = load_agent()
        with tempfile.TemporaryDirectory() as tmp:
            agent.MODELS = Path(tmp)
            agent.WORK = Path(tmp) / "work"
            hub = Mock()
            def fake_snapshot(repo_id, local_dir, allow_patterns):
                path = Path(local_dir) / "a.safetensors"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x" * (2 * 1024 * 1024))
            hub.snapshot_download.side_effect = fake_snapshot
            agent.ensure_hf_hub = lambda: hub
            with self.assertRaises(RuntimeError):
                agent.ensure_safetensors("org/model", ["a.safetensors"], 0.01,
                                         [2 * 1024 * 1024], ["0" * 64])
            # Se descarta: el cliente de HF lo daria por bueno en cada reintento.
            self.assertFalse((Path(tmp) / "org" / "model" / "a.safetensors").exists())
            agent.ensure_safetensors("org/model", ["a.safetensors"], 0.01,
                                     [2 * 1024 * 1024],
                                     [__import__("hashlib").sha256(b"x" * (2 * 1024 * 1024)).hexdigest()])
            self.assertEqual(hub.snapshot_download.call_count, 2)

    def test_download_error_propagates_for_resume(self):
        agent = load_agent()
        with tempfile.TemporaryDirectory() as tmp:
            agent.MODELS = Path(tmp)
            hub = Mock()
            hub.snapshot_download.side_effect = ConnectionError("red caida")
            agent.ensure_hf_hub = lambda: hub
            with patch.object(agent, "_run_hf_download_worker", side_effect=ConnectionError("red caida")):
                with self.assertRaises(ConnectionError):
                    agent.ensure_safetensors("org/model", ["a.safetensors"], 1)

    def test_hf_token_from_env_is_passed_without_logging(self):
        agent = load_agent()
        with tempfile.TemporaryDirectory() as tmp:
            agent.MODELS = Path(tmp)
            hub = Mock()
            def fake_snapshot(repo_id, local_dir, allow_patterns, **kwargs):
                for name in allow_patterns:
                    path = Path(local_dir) / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"x" * (2 * 1024 * 1024))
            hub.snapshot_download.side_effect = fake_snapshot
            agent.ensure_hf_hub = lambda: hub
            with patch.dict(os.environ, {"HF_TOKEN": "hf_secreto12345"}):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    agent.ensure_safetensors("org/gated", ["a.safetensors"], 0.01)
            self.assertEqual(hub.snapshot_download.call_args.kwargs["token"], "hf_secreto12345")
            self.assertNotIn("hf_secreto12345", output.getvalue())

    def test_uploaded_hf_token_file_is_consumed_deleted_and_validated(self):
        agent = load_agent()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            token_file = tmp_path / "hf-token"
            token_file.write_text("hf_file_secret\n", encoding="utf-8")
            token_file.chmod(0o600)
            agent.set_hf_download_token("")
            self.addCleanup(agent.set_hf_download_token, "")
            with patch.dict(os.environ, {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""}):
                self.assertEqual(agent._consume_hf_token_file(token_file), "hf_file_secret")
                self.assertFalse(token_file.exists())
                self.assertEqual(agent._hf_download_token(), "hf_file_secret")
            agent.set_hf_download_token("")
            bad = tmp_path / "bad-token"
            bad.write_text("token con espacio\n", encoding="utf-8")
            bad.chmod(0o600)
            with self.assertRaises(RuntimeError):
                agent._consume_hf_token_file(bad)
            self.assertFalse(bad.exists())
            self.assertEqual(agent._hf_download_token(), "")
            agent.set_hf_download_token("")
            base = {"format": "gguf", "repo": "org/x", "model_file": "x.gguf",
                    "alias": "m", "port": 8090, "context": 0, "llama_tag": "b13335"}
            agent.validate_bootstrap_params(dict(base, hf_token_file=str(agent.HF_TOKEN_FILE)))
            with self.assertRaises(RuntimeError):
                agent.validate_bootstrap_params(dict(base, hf_token_file="/tmp/otro"))
            with self.assertRaises(RuntimeError):
                agent.validate_bootstrap_params(dict(base, hf_token="hf_en_params"))
            with self.assertRaises(RuntimeError):
                agent.set_hf_download_token("token con espacio")
            # La validacion ocurre antes de consumir el archivo.
            pending = tmp_path / "pending-token"
            pending.write_text("hf_pending\n", encoding="utf-8")
            pending.chmod(0o600)
            with patch.object(agent, "HF_TOKEN_FILE", pending), \
                    patch.object(agent, "validate_bootstrap_params",
                                 side_effect=RuntimeError("invalido")):
                with self.assertRaises(RuntimeError):
                    agent.action_bootstrap(dict(base, hf_token_file=str(pending)))
            self.assertTrue(pending.exists())
            # Y el token consumido se usa en la descarga sin variable de entorno.
            agent.HF_TOKEN_FILE = pending
            token_file = pending
            hub = Mock()
            def fake_snapshot(repo_id, local_dir, allow_patterns, **kwargs):
                for name in allow_patterns:
                    path = Path(local_dir) / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"x" * (2 * 1024 * 1024))
            hub.snapshot_download.side_effect = fake_snapshot
            agent.ensure_hf_hub = lambda: hub
            agent.MODELS = tmp_path / "models"
            with patch.dict(os.environ, {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""}):
                agent._consume_hf_token_file(token_file)
                agent.ensure_safetensors("org/gated", ["a.safetensors"], 0.01)
            self.assertEqual(hub.snapshot_download.call_args.kwargs["token"], "hf_pending")

    def test_gguf_command_passes_additional_shards(self):
        cmd = self.agent.gguf_command(
            "llama-server", ["/models/main.gguf", "/models/ngram.gguf"],
            None, 8192, 8090, "k", "m")
        self.assertEqual(cmd[:5], ["llama-server", "-m", "/models/main.gguf",
                                   "--shard", "/models/ngram.gguf"])
        params = {"repo": "o/m", "alias": "m", "model_file": "main.gguf",
                  "mmproj_file": "", "port": 8090, "api_key": "k", "format": "gguf",
                  "model_files": ["main.gguf", "ngram.gguf"]}
        cfg = self.agent.expected_config(params, 8192)
        self.assertEqual(cfg["model_files"], ["main.gguf", "ngram.gguf"])
        uncensored = {"model_file": "Qwen4-35B-A3B-Uncensored-i1-IQ3_M.gguf",
                      "size_gib": 10.0, "kv_kib": 64, "context": 4096}
        self.assertEqual(self.agent.resolve_context(uncensored, {"vram_mib": 16384}), 4096)

    def test_mmproj_is_not_treated_as_shard(self):
        cfg = {"model_file": "main-Q4_K_M-00001-of-00002.gguf",
               "model_files": ["main-Q4_K_M-00001-of-00002.gguf",
                               "main-Q4_K_M-00002-of-00002.gguf"],
               "mmproj_file": "mmproj-BF16.gguf"}
        gguf_files = self.agent.gguf_files_for(cfg)
        disk_files = self.agent.disk_files_for(cfg)
        self.assertNotIn("mmproj-BF16.gguf", gguf_files)
        self.assertIn("mmproj-BF16.gguf", disk_files)
        model_paths = ["/models/" + name for name in gguf_files]
        mmproj = "/models/mmproj-BF16.gguf"
        cmd = self.agent.gguf_command("llama-server", model_paths, mmproj,
                                      8192, 8090, "k", "m")
        shard_values = [cmd[i + 1] for i, value in enumerate(cmd) if value == "--shard"]
        self.assertEqual(shard_values, ["/models/main-Q4_K_M-00002-of-00002.gguf"])
        self.assertNotIn(mmproj, shard_values)
        self.assertEqual(cmd[cmd.index("--mmproj") + 1], mmproj)

    def test_engine_env_strips_hf_token(self):
        with patch.dict(os.environ, {"HF_TOKEN": "hf_secreto12345", "OTRA": "1"}):
            env = self.agent.engine_env()
        self.assertNotIn("HF_TOKEN", env)
        self.assertNotIn("HUGGING_FACE_HUB_TOKEN", env)
        self.assertEqual(env.get("OTRA"), "1")

    def test_run_strips_hf_token_from_child_environment(self):
        captured = {}

        class Proc:
            returncode = 0
            def communicate(self, timeout=None):
                return "", None

        def fake_popen(cmd, **kwargs):
            captured.update(kwargs)
            return Proc()

        with patch.dict(os.environ, {"HF_TOKEN": "hf_secreto12345",
                                     "HUGGING_FACE_HUB_TOKEN": "hf_otro12345",
                                     "OTRA": "1"}), \
                patch.object(self.agent.subprocess, "Popen", side_effect=fake_popen):
            self.agent.run(["pip", "install", "x==1"])
        self.assertNotIn("HF_TOKEN", captured["env"])
        self.assertNotIn("HUGGING_FACE_HUB_TOKEN", captured["env"])
        self.assertEqual(captured["env"].get("OTRA"), "1")

    def test_expected_config_gguf_unchanged_safetensors_extended(self):
        gguf = {"repo": "o/m", "alias": "m", "model_file": "f.gguf",
                "mmproj_file": "", "port": 8090, "api_key": "k"}
        self.assertNotIn("backend", self.agent.expected_config(gguf, 8192))
        cfg = self.agent.expected_config(self.params(), 524288)
        self.assertEqual(cfg["backend"], "vllm-mistral-fork")
        self.assertEqual(cfg["format"], "safetensors")
        self.assertEqual(len(cfg["model_files"]), 7)

    def test_install_commands_pinned_and_remote_only(self):
        commands = self.agent.mistral_fork_install_commands("/content/colab-t3")
        flat = " ".join(" ".join(map(str, c)) for c in commands)
        self.assertIn("git clone", flat)
        self.assertIn("setuptools==80.9.0", flat)
        self.assertIn("setuptools-rust==1.13.0", flat)
        self.assertIn("mistral-common==2.0.0rc1", flat)
        self.assertIn("torch==2.14.0", flat)
        self.assertIn("flashinfer-python==0.7.6.post1", flat)
        self.assertIn("huggingface_hub==2.8.0", flat)
        self.assertIn("--no-build-isolation", flat)
        self.assertNotIn(">=", flat)
        self.assertNotIn("<", flat)
        self.assertNotIn("-U", flat)


if __name__ == "__main__":
    unittest.main()
