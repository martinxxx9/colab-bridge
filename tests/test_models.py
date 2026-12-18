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
            self.assertEqual(models.search("example"), ["a/b"])
        files = [{"rfilename": f"{i}.gguf", "size": size}
                 for i, size in enumerate([128, None, "invalid", 2**20])]
        with patch.object(models, "hf_json", return_value={"siblings": files}) as api:
            self.assertEqual([m.file for m in models.search("a/b")], ["3.gguf"])
            api.return_value = {"gated": "manual", "siblings": files}
            self.assertEqual(models.search("a/d"), [])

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

    def test_muse_glimmer_catalog_entry(self):
        q4 = [m for m in models.catalog("Q4_K_M")
              if m.repo == "meta-models/Muse-Glimmer-1.5-30B-GGUF"]
        self.assertEqual(len(q4), 1)
        model = q4[0]
        self.assertEqual(model.category, "General")
        self.assertEqual(model.file, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        self.assertEqual(model.projection, "")
        self.assertEqual(model.kv, 13)
        self.assertEqual(model.limit, 1048576)
        self.assertEqual(model.context(22.5), 131072)
        self.assertEqual(model.context(15), 0)
        args = cli.build_parser().parse_args(model.args(131072, True))
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["model_file"], "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        self.assertEqual(opts["mmproj_file"], "")
        q6 = [m for m in models.catalog("Q6_K")
              if m.repo == "meta-models/Muse-Glimmer-1.5-30B-GGUF"]
        self.assertEqual(q6, [])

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
