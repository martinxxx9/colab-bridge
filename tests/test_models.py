import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import HTTPRedirectHandler

import colab_t3 as cli
import models
from examples import chat


class ModelTests(unittest.TestCase):
    def test_profile_quantization_replaces_previous_choice(self):
        state = {}
        for quant in ["Q6_K", "Q4_K_M"]:
            model = next(models.catalog(quant))
            args = cli.build_parser().parse_args(model.args(8192, False))
            state = cli.resolve_up_options(args, state)
            self.assertEqual(state["quant"], quant)
            self.assertTrue(state["model_file"].endswith(quant + ".gguf"))

    def test_unicode_model_has_parseable_alias(self):
        model = models.Model("模型", "example/gguf", "模型.gguf", "Externo", 3, 256, 8192)
        args = cli.build_parser().parse_args(model.args(8192, False))
        self.assertRegex(args.alias, r"^model-[0-9a-f]{7}$")

    def test_public_downloadable_models_only(self):
        hits = [{"id": "a/b"}, {"id": "a/c", "private": True}, {"id": "a/d", "gated": "auto"}]
        with patch.object(models, "hf_json", return_value=hits):
            self.assertEqual(models.search("example"), ["a/b", "a/d"])
        files = [{"rfilename": f"{i}.gguf", "size": size}
                 for i, size in enumerate([128, None, "invalid", 2**20])]
        with patch.object(models, "hf_json", return_value={"siblings": files}) as api:
            self.assertEqual([m.file for m in models.search("a/b")], ["3.gguf"])
            api.return_value = {"gated": "manual", "siblings": files,
                                "cardData": {"license": "llama3.3"}}
            found = models.search("a/d")
            self.assertEqual(len(found), 1)
            self.assertTrue(found[0].gated)
            self.assertEqual(found[0].license, "llama3.3")
            self.assertIn("token", found[0].note.lower())
            self.assertIn("--needs-hf-token", found[0].args(8192, False))
            public = models.Model("Public", "org/public", "p.gguf", "General", 1, 48, 8192)
            self.assertNotIn("--needs-hf-token", public.args(8192, False))

    def test_chat_example_key_stays_on_original_request(self):
        with patch("builtins.input", side_effect=["", "model"]), patch("builtins.print"), \
                patch.object(chat, "getpass", return_value="fixture"), patch.object(chat, "build_opener") as opener:
            opener.return_value.open.return_value = io.BytesIO(b'{"choices":[{"message":{"content":"51"}}]}')
            chat.main()
            request = opener.return_value.open.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer fixture")
        redirected = HTTPRedirectHandler().redirect_request(request, None, 302, "", {}, "http://localhost:9000/")
        self.assertFalse(redirected.has_header("Authorization"))

    def test_quantizations_share_rows_until_atomic_update(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "catalog.json"
            row = ["Test A", "example/Test-GGUF", "General", 4, 6, 48, 8192]
            path.write_text(json.dumps([row]), encoding="utf-8")
            with patch.object(models.json, "loads", wraps=json.loads) as parse:
                self.assertEqual(next(models.catalog("Q4_K_M", path)).size, 4)
                self.assertEqual(next(models.catalog("Q6_K", path)).size, 6)
                self.assertEqual(parse.call_count, 1)
                tmp = path.with_suffix(".tmp")
                row[0] = "Test B"
                tmp.write_text(json.dumps([row]), encoding="utf-8")
                stamp = path.stat().st_mtime_ns
                os.utime(tmp, ns=(stamp, stamp))
                tmp.replace(path)
                self.assertTrue(next(models.catalog("Q4_K_M", path)).name.startswith("Test B"))
                self.assertEqual(parse.call_count, 2)

    def test_short_context_vision_model_fits_in_auto_mode(self):
        model = models.Model("Vision", "example/Test-GGUF", "test.gguf",
                             "General", 4, 48, 8192, "mmproj.gguf")
        self.assertEqual(model.context(16, vision=True), 8192)
        self.assertEqual(model.context(16, vision=True, requested=32768), 0)
        # Sin tamano de mmproj en catalogos antiguos, margen conservador explicito.
        self.assertAlmostEqual(model.memory(8192, True) - model.memory(8192, False),
                               models.UNKNOWN_PROJECTION_GIB)
        self.assertGreater(models.UNKNOWN_PROJECTION_GIB, 1.2)

    def test_muse_glimmer_catalog_entry(self):
        q4 = [m for m in models.catalog("Q4_K_M")
              if m.repo == "meta-models/Muse-Glimmer-1.5-30B-GGUF"]
        self.assertEqual(len(q4), 1)
        model = q4[0]
        self.assertEqual(model.category, "General")
        self.assertEqual(model.file, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        self.assertEqual(model.projection, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")
        self.assertEqual(model.projection_gib, 1.55)
        self.assertEqual(model.kv, 52)  # F16 real: 52 capas x 2 KV x 128 x 2 x 2 B
        self.assertEqual(model.limit, 1048576)
        self.assertEqual(model.context(22.5), 65536)
        self.assertEqual(model.context(15), 0)
        self.assertEqual(model.license, "apache-2.0")
        self.assertFalse(model.requires_offload)
        args = cli.build_parser().parse_args(model.args(131072, True))
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["model_file"], "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        self.assertEqual(opts["mmproj_file"], "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")
        # Quant nativa visible tambien al elegir Q6_K, con su etiqueta real.
        q6 = [m for m in models.catalog("Q6_K")
              if m.repo == "meta-models/Muse-Glimmer-1.5-30B-GGUF"]
        self.assertEqual(len(q6), 1)
        self.assertEqual(q6[0].file, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        self.assertIn("INT4-Q4_K", q6[0].name)
        self.assertEqual(q6[0].quant, "INT4-Q4_K")
        # Quant nativa bajo Q4_K_M tambien usa su quant real.
        q4 = next(m for m in models.catalog("Q4_K_M")
                  if m.repo == "meta-models/Muse-Glimmer-1.5-30B-GGUF")
        self.assertEqual(q4.quant, "INT4-Q4_K")
        self.assertAlmostEqual(q4.temperature, 1.0)
        self.assertAlmostEqual(q4.top_p, 0.95)
        self.assertEqual(q4.top_k, 64)

    def test_muse_glimmer_cyber_q3_catalog_entry(self):
        q4 = [m for m in models.catalog("Q4_K_M")
              if m.repo == "sergiogmn/Muse-Glimmer-1.5-30B-Cyber-GGUF"]
        self.assertEqual(len(q4), 1)
        model = q4[0]
        self.assertEqual(model.category, "Coding")
        self.assertAlmostEqual(model.size, 16.26, places=2)
        self.assertEqual(model.file, "Muse-Glimmer-1.5-30B-Cyber-Q3_K_M.gguf")
        self.assertEqual(model.quant, "Q3_K_M")
        self.assertIn("Q3_K_M", model.name)
        self.assertEqual(model.projection, "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf")
        self.assertAlmostEqual(model.projection_gib, 1.91, places=2)
        self.assertEqual(model.kv, 52)  # F16: 52 capas x 2 KV x 128 x 2 x 2 B
        self.assertEqual(model.limit, 1048576)
        self.assertEqual(model.license, "apache-2.0")
        self.assertFalse(model.gated)
        self.assertFalse(model.requires_offload)
        self.assertAlmostEqual(model.temperature, 1.0)
        self.assertAlmostEqual(model.top_p, 0.95)
        self.assertEqual(model.top_k, 64)
        self.assertEqual(model.context(14.56), 0)
        self.assertEqual(model.context(22.5, False), 32768)
        self.assertEqual(model.context(39, True), 262144)
        self.assertEqual(model.context(79, True), 1048576)
        args = cli.build_parser().parse_args(model.args(262144, True))
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["model_file"], "Muse-Glimmer-1.5-30B-Cyber-Q3_K_M.gguf")
        self.assertEqual(opts["mmproj_file"], "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf")
        self.assertEqual(opts["quant"], "Q3_K_M")
        self.assertEqual(opts["context_limit"], 1048576)
        self.assertEqual(opts["kv_kib"], 52)
        self.assertEqual(opts["top_k"], 64)
        self.assertEqual(opts["llama_tag"], "b13489")
        self.assertAlmostEqual(opts["download_gib"], 16.26 + 1.91, places=2)
        # Quant nativa visible tambien al elegir Q6_K, con su etiqueta real.
        q6 = [m for m in models.catalog("Q6_K")
              if m.repo == "sergiogmn/Muse-Glimmer-1.5-30B-Cyber-GGUF"]
        self.assertEqual(len(q6), 1)
        self.assertEqual(q6[0].file, "Muse-Glimmer-1.5-30B-Cyber-Q3_K_M.gguf")
        self.assertEqual(q6[0].quant, "Q3_K_M")
        self.assertIn("Q3_K_M", q6[0].name)

    def test_catalog_sizes_kv_license_and_offload_are_consistent(self):
        catalog = [m for m in models.catalog("Q4_K_M") if m.repo.endswith("-GGUF")]
        rows = {m.repo: m for m in catalog
                if m.repo != "Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF"}
        cyber = rows["sergiogmn/Qwen4-35B-A3B-Cyber-GGUF"]
        official = rows["ggml-org/Qwen4-35B-A3B-GGUF"]
        uncensored = rows["benthecarman/Qwen4-35B-A3B-uncensored-GGUF"]
        self.assertEqual({cyber.kv, official.kv, uncensored.kv}, {80})
        self.assertAlmostEqual(official.size, 30.63, places=2)
        self.assertEqual(len(official.files), 3)
        self.assertEqual(official.file, "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
        self.assertEqual(official.projection, "mmproj-Qwen4-35B-A3B-Q8_0.gguf")
        self.assertAlmostEqual(official.projection_gib, 0.57, places=2)
        self.assertIn("35B total", official.quant_label)
        self.assertNotIn("56B", official.quant_label)
        flash = rows["ggml-org/Qwen3.8-Flash-Next-GGUF"]
        self.assertAlmostEqual(flash.size, 77.42, places=2)
        self.assertEqual(flash.kv, 96)
        self.assertTrue(flash.requires_offload)
        self.assertEqual(flash.license, "qwen-community-1.0")
        flash_unc = rows["mradermacher/Qwen3.8-Flash-Next-Uncensored-GGUF"]
        self.assertAlmostEqual(flash_unc.size, 74.92, places=2)
        self.assertEqual(flash_unc.kv, 96)
        self.assertTrue(flash_unc.requires_offload)
        self.assertEqual(flash.compatibility("NVIDIA RTX PRO 6000", 95, "12.0")[0], "incompatible")
        self.assertEqual(flash.compatibility("NVIDIA RTX PRO 6000", 95, "12.0")[1], "requires-offload")
        self.assertEqual(flash.context(95), 0)
        qwen9 = rows["unsloth/Qwen3.5-9B-GGUF"]
        qwen4 = rows["unsloth/Qwen3.5-4B-GGUF"]
        self.assertEqual((qwen9.kv, qwen9.limit, qwen4.kv, qwen4.limit),
                         (32, 262144, 32, 262144))
        self.assertAlmostEqual(qwen9.size, 5.29, places=2)
        self.assertAlmostEqual(qwen9.projection_gib, 0.86, places=2)
        self.assertEqual(qwen9.projection, "mmproj-BF16.gguf")
        self.assertEqual(qwen9.license, "apache-2.0")
        self.assertAlmostEqual(qwen4.size, 2.55, places=2)
        self.assertAlmostEqual(qwen4.projection_gib, 0.63, places=2)
        nemotron_rows = [m for m in catalog
                         if m.repo == "Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF"]
        self.assertEqual(len(nemotron_rows), 2)
        nemotron = next(m for m in nemotron_rows if m.file == "cascade-3-Q4_K_M.gguf")
        self.assertAlmostEqual(nemotron.size, 22.83, places=2)
        # Fuente: nvidia/Nemotron-Labs-Cascade-3-30B-A3B config.json
        # (hybrid_override_pattern con 6 capas de atencion '*', num_key_value_heads=2,
        # head_dim=128, KV F16): 6 x 2 x 128 x 2 (K+V) x 2 B / 1024 = 6 KiB/token.
        # Las 23 capas Mamba no pagan KV por token.
        self.assertEqual((nemotron.kv, nemotron.kv_known, nemotron.limit),
                         (6, True, 1048576))
        self.assertEqual(nemotron.license, "openmdw-1.1")
        self.assertEqual(nemotron.category, "Reasoning")
        self.assertTrue(nemotron.reasoning)
        self.assertEqual(nemotron.file, "cascade-3-Q4_K_M.gguf")
        self.assertAlmostEqual(nemotron.temperature, 1.0)
        self.assertAlmostEqual(nemotron.top_p, 0.95)
        self.assertEqual(nemotron.top_k, 0)
        self.assertFalse(nemotron.requires_offload)
        self.assertEqual(nemotron.context(39), 1048576)
        self.assertEqual(nemotron.context(14.56), 0)
        args = cli.build_parser().parse_args(nemotron.args(8192, False))
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["model_file"], "cascade-3-Q4_K_M.gguf")
        self.assertEqual(opts["quant"], "Q4_K_M")
        self.assertEqual(opts["context_limit"], 1048576)
        self.assertEqual(opts["kv_kib"], 6)
        self.assertEqual(opts["top_k"], 0)
        self.assertTrue(opts["reasoning"])
        mixed = next(m for m in nemotron_rows
                     if m.file == "cascade-3-Q4_0-experts-Q8_0.gguf")
        self.assertAlmostEqual(mixed.size, 17.60, places=2)
        # Misma arquitectura que la variante Q4_K_M: 6 capas de atencion x 2 KV
        # x 128 x (K+V) x 2 B = 6 KiB/token (config publica de nvidia/Nemotron-Labs-Cascade-3-30B-A3B).
        self.assertEqual((mixed.kv, mixed.kv_known, mixed.limit), (6, True, 1048576))
        self.assertEqual(mixed.license, "openmdw-1.1")
        self.assertEqual(mixed.category, "Reasoning")
        self.assertTrue(mixed.reasoning)
        self.assertEqual(mixed.quant, "Q4_0-experts+Q8_0")
        self.assertEqual(mixed.quant_label.split(" · ", 1)[0], "Q4_0-experts+Q8_0")
        self.assertIn("community mixed precision", mixed.quant_label)
        self.assertIn("experimental", mixed.quant_label)
        self.assertIn("Q4_0-experts+Q8_0", mixed.name)
        self.assertAlmostEqual(mixed.temperature, 1.0)
        self.assertAlmostEqual(mixed.top_p, 0.95)
        self.assertEqual(mixed.top_k, 0)
        self.assertFalse(mixed.requires_offload)
        self.assertEqual(mixed.context(39), 1048576)
        self.assertEqual(mixed.context(14.56), 0)
        mixed_args = cli.build_parser().parse_args(mixed.args(8192, False))
        mixed_opts = cli.resolve_up_options(mixed_args, {})
        self.assertEqual(mixed_opts["model_file"], "cascade-3-Q4_0-experts-Q8_0.gguf")
        self.assertEqual(mixed_opts["quant"], "Q4_0-experts+Q8_0")
        self.assertEqual(mixed_opts["context_limit"], 1048576)
        self.assertEqual(mixed_opts["kv_kib"], 6)
        self.assertEqual(mixed_opts["top_k"], 0)
        self.assertTrue(mixed_opts["reasoning"])
        # La cuantizacion nativa tambien aparece al elegir Q6_K con su etiqueta real.
        native = [m for m in models.catalog("Q6_K")
                  if m.repo == "Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF"]
        self.assertEqual(len(native), 2)
        native_by_file = {m.file: m for m in native}
        self.assertEqual(set(native_by_file),
                         {"cascade-3-Q4_K_M.gguf", "cascade-3-Q4_0-experts-Q8_0.gguf"})
        self.assertEqual(native_by_file["cascade-3-Q4_K_M.gguf"].quant, "Q4_K_M")
        self.assertIn("Q4_K_M", native_by_file["cascade-3-Q4_K_M.gguf"].name)
        native_mixed = native_by_file["cascade-3-Q4_0-experts-Q8_0.gguf"]
        self.assertEqual(native_mixed.quant, "Q4_0-experts+Q8_0")
        self.assertIn("Q4_0-experts+Q8_0", native_mixed.name)
        self.assertAlmostEqual(native_mixed.size, 17.60, places=2)
        # El tamano del mmproj entra en memoria y descarga solo con vision activa.
        self.assertGreater(cyber.memory(8192, True) - cyber.memory(8192, False), 0.8)
        self.assertIsInstance(cyber._projection_memory(), float)
        with_vision = cli.build_parser().parse_args(cyber.args(8192, True))
        without_vision = cli.build_parser().parse_args(cyber.args(8192, False))
        self.assertAlmostEqual(cli.resolve_up_options(with_vision, {})["download_gib"],
                               30.63 + 0.84, places=2)
        self.assertLess(cli.resolve_up_options(without_vision, {})["download_gib"],
                        30.63 + 0.84)

    def test_corrupt_catalog_falls_back_to_bundled(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "catalog.json"
            bad.write_text("{not json", encoding="utf-8")
            models._catalog_rows.cache_clear()
            bundled = list(models.catalog("Q4_K_M"))
            self.assertTrue(bundled)
            with self.assertWarns(RuntimeWarning):
                synced = list(models.catalog("Q4_K_M", bad))
            self.assertEqual([m.repo for m in synced], [m.repo for m in bundled])
            # Una fila mala se salta con aviso; el resto del catalogo sincronizado
            # se sigue usando en vez de caer en silencio al empaquetado.
            bad.write_text(json.dumps([["ok", "org/x-GGUF", "General", 1, 2, 48, 8192],
                                       ["broken"]]), encoding="utf-8")
            models._catalog_rows.cache_clear()
            with self.assertWarns(RuntimeWarning):
                names = [m.repo for m in models.catalog("Q4_K_M", bad)]
            self.assertIn("org/x-GGUF", names)
            self.assertNotIn("sergiogmn/Qwen4-35B-A3B-Cyber-GGUF", names)
            st_bad = Path(folder) / "catalog_safetensors.json"
            st_bad.write_text("[{bad", encoding="utf-8")
            with self.assertWarns(RuntimeWarning):
                self.assertTrue(any(m.format == "safetensors"
                                    for m in models.catalog("Q4_K_M", bad)))

    def test_gguf_metadata_derives_kv_and_context(self):
        import struct
        def gguf_string(text):
            raw = text.encode("utf-8")
            return struct.pack("<Q", len(raw)) + raw
        meta = b"GGUF" + struct.pack("<IQQ", 3, 0, 6)
        meta += gguf_string("general.architecture") + struct.pack("<I", 8) + gguf_string("qwen3")
        for key, value in (("block_count", 36), ("context_length", 40960)):
            meta += gguf_string("qwen3." + key) + struct.pack("<II", 4, value)
        meta += gguf_string("qwen3.attention.head_count") + struct.pack("<II", 4, 32)
        meta += gguf_string("qwen3.attention.head_count_kv") + struct.pack("<II", 4, 8)
        meta += gguf_string("qwen3.attention.key_length") + struct.pack("<II", 4, 128)
        parsed = models._parse_gguf_metadata(meta)
        kv, limit, known = models._gguf_profile(parsed)
        self.assertTrue(known)
        self.assertEqual(kv, 144)  # 36 x 8 x 128 x 2 (K+V) x 2 B
        self.assertEqual(limit, 40960)
        self.assertEqual(models._gguf_profile({}), (models.UNKNOWN_KV_KIB, 8192, False))
        config = {"num_hidden_layers": 80, "num_attention_heads": 64,
                  "num_key_value_heads": 8, "head_dim": 128, "torch_dtype": "bfloat16"}
        self.assertEqual(models.kv_kib_from_config(config), 320)
        self.assertIsNone(models.kv_kib_from_config({}))

    def test_external_gguf_uses_metadata_and_keeps_mmproj(self):
        siblings = [{"rfilename": "model-Q4_K_M.gguf", "size": 5 * 2**30},
                    {"rfilename": "mmproj-model-BF16.gguf", "size": 2**30}]
        with patch.object(models, "_gguf_metadata", return_value={
                "general.architecture": "qwen3", "qwen3.block_count": 36,
                "qwen3.context_length": 40960, "qwen3.attention.head_count": 32,
                "qwen3.attention.head_count_kv": 8, "qwen3.attention.key_length": 128}):
            with patch.object(models, "hf_json", return_value={"siblings": siblings}):
                found = models.search("org/model-GGUF")
        self.assertEqual(len(found), 1)
        model = found[0]
        self.assertEqual((model.kv, model.limit, model.kv_known), (144, 40960, True))
        self.assertEqual(model.projection, "mmproj-model-BF16.gguf")
        self.assertTrue(model.vision)
        self.assertAlmostEqual(model.projection_gib, 1.0)
        self.assertAlmostEqual(model.download_gib, 5.0)
        self.assertAlmostEqual(model.memory(8192, True) - model.memory(8192, False), 1.0)
        args = cli.build_parser().parse_args(model.args(8192, True))
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["mmproj_file"], "mmproj-model-BF16.gguf")
        self.assertEqual(opts["download_gib"], 6.0)
        args_off = cli.build_parser().parse_args(model.args(8192, False))
        self.assertEqual(cli.resolve_up_options(args_off, {})["download_gib"], 5.0)

    def test_dflash_drafter_filtered_from_gguf_search(self):
        siblings = [
            {"rfilename": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "size": 2 * 2**20},
            {"rfilename": "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", "size": 2 * 2**20},
            {"rfilename": "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "size": 2 * 2**20},
            {"rfilename": "sub/dflash-draft.gguf", "size": 2 * 2**20},
        ]
        with patch.object(models, "hf_json", return_value={"siblings": siblings}):
            found = models.search("meta-models/Muse-Glimmer-1.5-30B-GGUF")
        self.assertEqual([m.file for m in found], ["Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"])

    def test_catalog_safetensors_bad_types_falls_back_and_has_manifest(self):
        bundled = list(models.safetensors_catalog())
        self.assertEqual(len(bundled), 1)
        model = bundled[0]
        self.assertEqual(len(model.file_sizes), len(model.files))
        self.assertEqual(len(model.file_hashes), len(model.files))
        self.assertEqual(model.file_sizes[0], 19998636842)
        self.assertEqual(len(model.file_hashes[0]), 64)
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "catalog_safetensors.json"
            rows = json.loads(Path("catalog_safetensors.json").read_text(encoding="utf-8"))
            rows[0]["kv_kib"] = "x"
            bad.write_text(json.dumps(rows), encoding="utf-8")
            fallback = list(models.safetensors_catalog(bad))
            self.assertEqual([m.repo for m in fallback], [model.repo])
            rows = json.loads(Path("catalog_safetensors.json").read_text(encoding="utf-8"))
            rows[0]["size_gib"] = float("inf")
            bad.write_text(json.dumps(rows), encoding="utf-8")
            self.assertEqual([m.repo for m in models.safetensors_catalog(bad)], [model.repo])
        args = cli.build_parser().parse_args(model.args(524288, True))
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["model_sizes"], list(model.file_sizes))
        self.assertEqual(opts["model_hashes"], list(model.file_hashes))

    def test_gguf_profile_per_file_and_array_kv_heads(self):
        import struct
        def gguf_string(text):
            raw = text.encode("utf-8")
            return struct.pack("<Q", len(raw)) + raw
        meta = b"GGUF" + struct.pack("<IQQ", 3, 0, 7)
        meta += gguf_string("general.architecture") + struct.pack("<I", 8) + gguf_string("qwen3")
        for key, value in (("block_count", 4), ("context_length", 32768)):
            meta += gguf_string("qwen3." + key) + struct.pack("<II", 4, value)
        meta += gguf_string("qwen3.attention.head_count") + struct.pack("<II", 4, 8)
        meta += gguf_string("qwen3.attention.head_count_kv") + struct.pack("<II", 4, 4)
        meta += gguf_string("qwen3.attention.head_count_kv") + struct.pack(
            "<IIQ", 9, 4, 4) + struct.pack("<4I", 0, 2, 2, 0)
        meta += gguf_string("qwen3.attention.key_length") + struct.pack("<II", 4, 128)
        parsed = models._parse_gguf_metadata(meta)
        # El parser guarda el ultimo valor de la clave repetida: la lista por capa.
        self.assertEqual(parsed["qwen3.attention.head_count_kv"], [0, 2, 2, 0])
        kv, limit, known = models._gguf_profile(parsed)
        self.assertTrue(known)
        self.assertEqual(limit, 32768)
        self.assertEqual(kv, 2)  # sum(0,2,2,0)=4 unidades x 128 x 2(K+V) x 2 B / 1024
        siblings = [
            {"rfilename": "small-Q4_K_M.gguf", "size": 2 * 2**30},
            {"rfilename": "big-Q4_K_M.gguf", "size": 8 * 2**30},
        ]
        profiles = {
            "small-Q4_K_M.gguf": {"general.architecture": "a", "a.block_count": 4,
                                  "a.context_length": 8192, "a.attention.head_count": 4,
                                  "a.attention.head_count_kv": 1, "a.attention.key_length": 128},
            "big-Q4_K_M.gguf": {"general.architecture": "b", "b.block_count": 40,
                                "b.context_length": 131072, "b.attention.head_count": 8,
                                "b.attention.head_count_kv": 4, "b.attention.key_length": 128},
        }
        with patch.object(models, "_gguf_metadata",
                          side_effect=lambda repo, fn: profiles[fn]):
            with patch.object(models, "hf_json", return_value={"siblings": siblings}):
                found = {m.file: m for m in models.search("org/mixed-GGUF")}
        self.assertEqual(found["small-Q4_K_M.gguf"].kv, 2)
        self.assertEqual(found["small-Q4_K_M.gguf"].limit, 8192)
        self.assertEqual(found["big-Q4_K_M.gguf"].kv, 80)
        self.assertEqual(found["big-Q4_K_M.gguf"].limit, 131072)

    def test_hf_headers_include_token_without_logging(self):
        with patch.dict(os.environ, {"HF_TOKEN": "hf_secreto12345"}):
            headers = models._hf_headers({"Range": "bytes=0-1"})
        self.assertEqual(headers["Authorization"], "Bearer hf_secreto12345")
        self.assertEqual(headers["Range"], "bytes=0-1")

    def test_hf_token_is_unredirected_and_redirects_stay_on_https_hf(self):
        captured = {}

        class Opener:
            def open(self, request, timeout=None):
                captured["request"] = request
                return io.BytesIO(b"{}")

        with patch.dict(os.environ, {"HF_TOKEN": "hf_secreto12345"}), \
                patch.object(models, "build_opener", return_value=Opener()) as builder:
            models._hf_open("https://huggingface.co/api/models/org/repo", 5).read()
        request = captured["request"]
        self.assertNotIn("Authorization", request.headers)
        self.assertEqual(request.unredirected_hdrs.get("Authorization"),
                         "Bearer hf_secreto12345")
        self.assertIsInstance(builder.call_args.args[0], models._SafeRedirectHandler)
        redirected = HTTPRedirectHandler().redirect_request(
            request, None, 302, "", {}, "https://cdn-lfs.huggingface.co/file")
        self.assertFalse(redirected.has_header("Authorization"))
        self.assertEqual(redirected.unredirected_hdrs, {})

        handler = models._SafeRedirectHandler(models.HF_TRUSTED_HOSTS)
        base = models.Request("https://huggingface.co/org/repo/resolve/main/x.gguf")
        self.assertIsNone(handler.redirect_request(
            base, None, 302, "", {}, "http://cdn-lfs.huggingface.co/x.gguf"))
        self.assertIsNone(handler.redirect_request(
            base, None, 302, "", {}, "https://evil.example/x.gguf"))
        self.assertIsNotNone(handler.redirect_request(
            base, None, 302, "", {}, "https://cdn-lfs.huggingface.co/x.gguf"))
        with self.assertRaises(ValueError):
            models._hf_open("http://huggingface.co/x", 5)
        with self.assertRaises(ValueError):
            models._hf_open("https://evil.example/x", 5)

    def test_gguf_metadata_uses_safe_hf_open_with_range(self):
        calls = []

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        def fake_open(url, timeout, headers=None):
            calls.append((url, timeout, headers))
            return Response(b"GGUF" + b"\0" * 20)

        with patch.dict(os.environ, {"BRIDGE_OFFLINE": ""}), \
                patch.object(models, "_hf_open", side_effect=fake_open):
            models._gguf_metadata.cache_clear()
            models._gguf_metadata("org/repo", "model.gguf")
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][0].startswith("https://huggingface.co/org/repo/resolve/main/"))
        self.assertEqual(calls[0][2], {"Range": f"bytes=0-{models.GGUF_RANGE_BYTES - 1}"})
        models._gguf_metadata.cache_clear()

    def test_kv_config_nested_fp8_and_vision_safetensors(self):
        nested = {"text_config": {"num_hidden_layers": 28, "num_attention_heads": 16,
                                   "num_key_value_heads": 8, "head_dim": 128,
                                   "torch_dtype": "fp8"},
                  "vision_config": {"hidden_size": 1152}}
        self.assertEqual(models.kv_kib_from_config(nested), 112)  # 2 bytes (KV bf16), no 1
        data = {
            "siblings": [
                {"rfilename": "model.safetensors", "size": 8 * 2**30,
                 "lfs": {"sha256": "c" * 64}},
                {"rfilename": "config.json", "size": 1000},
                {"rfilename": "tokenizer.json", "size": 2000},
            ],
            "config": {"architectures": ["Qwen2VLForConditionalGeneration"],
                       "model_type": "qwen2_vl", "max_position_embeddings": 32768,
                       "text_config": nested["text_config"],
                       "vision_config": {"hidden_size": 1152}},
        }
        with patch.object(models, "hf_json", return_value=data):
            model = models.search("org/qwen2vl")[0]
        self.assertTrue(model.vision)
        self.assertEqual(model.kv, 112)
        self.assertEqual(model.file_hashes[model.files.index("model.safetensors")], "c" * 64)
        self.assertGreater(model.memory(8192, True), model.memory(8192, False))
        args = cli.build_parser().parse_args(model.args(8192, True))
        self.assertIn("--vision", model.args(8192, True))
        self.assertTrue(args.vision)
