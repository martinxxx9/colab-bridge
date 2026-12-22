"""Pruebas offline de la auditoria 1.6.3 (catalogo, perfiles, actualizador y textos)."""
import ast
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import bridge
import galician
import models

ROOT = Path(__file__).resolve().parents[1]


def siblings(files):
    return {"siblings": [{"rfilename": name, "size": size} for name, size in files]}


class CatalogSearchAuditTests(unittest.TestCase):
    def _safetensors_data(self, files, config):
        data = siblings(files)
        data["config"] = config
        return data

    def test_malformed_architectures_in_config_do_not_crash_search(self):
        files = [("model.safetensors", 2 * 2**30),
                 ("config.json", 1000), ("tokenizer.json", 2000)]
        for bad in ("Qwen3ForCausalLM", {"a": 1}, 123):
            data = self._safetensors_data(
                files, {"architectures": bad, "model_type": "qwen3"})
            with self.subTest(bad=bad), \
                    mock.patch.object(models, "hf_json", return_value=data), \
                    mock.patch.object(models, "hf_file_json",
                                      side_effect=AssertionError("sin red")), \
                    mock.patch.dict(os.environ, {"BRIDGE_OFFLINE": "1"}):
                model = models.search("org/qwen3")[0]
            self.assertEqual(model.backend, "vllm")
            self.assertEqual(model.architecture, "qwen3")
            self.assertFalse(models.config_vision({"architectures": bad}))

    def test_single_root_shard_declaring_more_shards_is_rejected(self):
        files = [("model-00001-of-00002.safetensors", 4 * 2**30),
                 ("config.json", 1000), ("tokenizer.json", 2000)]
        config = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}
        data = self._safetensors_data(files, config)
        with mock.patch.object(models, "hf_json", return_value=data), \
                mock.patch.object(models, "hf_file_json",
                                  side_effect=AssertionError("sin red")), \
                mock.patch.dict(os.environ, {"BRIDGE_OFFLINE": "1"}):
            broken = models.search("org/incomplete")[0]
        self.assertEqual(broken.backend, "")
        self.assertIn("shard", broken.note.lower())
        # Un archivo unico que declara 1 de 1 si es un modelo completo.
        complete = self._safetensors_data(
            [("model-00001-of-00001.safetensors", 4 * 2**30),
             ("config.json", 1000), ("tokenizer.json", 2000)], config)
        with mock.patch.object(models, "hf_json", return_value=complete), \
                mock.patch.object(models, "hf_file_json",
                                  side_effect=AssertionError("sin red")), \
                mock.patch.dict(os.environ, {"BRIDGE_OFFLINE": "1"}):
            ok = models.search("org/complete")[0]
        self.assertEqual(ok.backend, "vllm")

    def test_safetensors_catalog_row_normalizes_null_architecture(self):
        row = {"name": "Test", "repo": "org/m", "files": ["a.safetensors"],
               "size_gib": 2, "kv_kib": 128, "architecture": None,
               "backend": "vllm"}
        self.assertTrue(models.valid_safetensors_row(row))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "catalog_safetensors.json"
            path.write_text(json.dumps([row]), encoding="utf-8")
            model = next(models.safetensors_catalog(path))
        self.assertEqual(model.architecture, "")
        args = model.args(8192, False)
        self.assertTrue(all(isinstance(value, str) for value in args))
        duplicate = dict(row, architecture="Qwen3ForCausalLM",
                         files=["a.safetensors", "a.safetensors"])
        self.assertFalse(models.valid_safetensors_row(duplicate))

    def test_invalid_api_shapes_return_empty_results(self):
        with mock.patch.object(models, "hf_json", return_value=None):
            self.assertEqual(models.search("consulta"), [])
            self.assertEqual(models.search("org/repo"), [])
        weird = {"siblings": None, "config": {"architectures": ["Qwen3ForCausalLM"],
                                              "model_type": "qwen3"}}
        with mock.patch.object(models, "hf_json", return_value=weird), \
                mock.patch.dict(os.environ, {"BRIDGE_OFFLINE": "1"}):
            self.assertEqual(models.search("org/repo"), [])

    def test_external_gguf_uses_metadata_for_sampling_and_reasoning(self):
        files = [("gpt-oss-20b-Q4_K_M.gguf", 12 * 2**30)]
        with mock.patch.object(models, "hf_json", return_value=siblings(files)), \
                mock.patch.object(models, "_gguf_metadata",
                                  return_value={"general.architecture": "gpt-oss"}):
            gpt = models.search("org/gpt-oss-20b-GGUF")[0]
        self.assertTrue(gpt.reasoning)
        self.assertEqual(gpt.reasoning_parser, "openai_gptoss")
        self.assertEqual(gpt.model_type, "gpt_oss")
        self.assertIn("--reasoning", gpt.args(8192, False))
        files = [("model-Q4_K_M.gguf", 8 * 2**30)]
        with mock.patch.object(models, "hf_json", return_value=siblings(files)), \
                mock.patch.object(models, "_gguf_metadata",
                                  return_value={"general.architecture": "qwen3"}):
            qwen = models.search("org/Qwen3-8B-GGUF")[0]
        self.assertFalse(qwen.reasoning)
        self.assertAlmostEqual(qwen.temperature, 0.6)
        self.assertAlmostEqual(qwen.top_p, 0.95)
        self.assertEqual(qwen.top_k, 20)
        self.assertIn("0.6", qwen.args(8192, False))
        # llama.cpp escribe qwen3moe; Hugging Face, qwen3_moe.
        with mock.patch.object(models, "hf_json", return_value=siblings(files)), \
                mock.patch.object(models, "_gguf_metadata",
                                  return_value={"general.architecture": "qwen3moe"}):
            moe = models.search("org/Qwen3-30B-A3B-GGUF")[0]
        self.assertEqual(moe.model_type, "qwen3_moe")
        self.assertAlmostEqual(moe.temperature, 0.6)
        # Un metadato de arquitectura con espacios no bloquea la CLI/agente.
        with mock.patch.object(models, "hf_json", return_value=siblings(files)), \
                mock.patch.object(models, "_gguf_metadata",
                                  return_value={"general.architecture": "bad arch"}):
            weird = models.search("org/weird-GGUF")[0]
        self.assertEqual(weird.model_type, "")
        self.assertNotIn("--model-type", weird.args(8192, False))


class TranslationsAuditTests(unittest.TestCase):
    def test_all_studio_spanish_texts_including_conditionals_have_galician(self):
        source = (ROOT / "studio.py").read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        missing = set()
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "t" and len(node.args) >= 2):
                continue
            if len(node.args) >= 3 and not (
                    isinstance(node.args[2], ast.Constant)
                    and node.args[2].value is None):
                continue
            stack = [node.args[1]]
            while stack:
                value = stack.pop()
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    if value.value not in galician.TEXT:
                        missing.add(value.value)
                elif isinstance(value, ast.IfExp):
                    stack.extend((value.body, value.orelse))
        self.assertEqual(missing, set())
        self.assertIn("Non queda ningunha VM activa en Colab.",
                      galician.TEXT[
                          "No queda ninguna VM activa en Colab. Puedes volver a buscar cuando quieras."])

    def test_client_guides_name_the_connection_page_in_every_language(self):
        for client in bridge.CLIENTS:
            self.assertNotIn("Sesión", bridge.client_text(client, "gl"), client)
        for client in ("API compatible with OpenAI", "Python", "curl"):
            self.assertIn("Conexión", bridge.client_text(client, "gl"), client)
        for client in ("API compatible with OpenAI", "Python", "curl"):
            self.assertIn("Connection", bridge.client_text(client, "en"), client)
            self.assertNotIn("Session", bridge.client_text(client, "en"), client)


class UpdaterAndPackagingAuditTests(unittest.TestCase):
    def test_inaccessible_version_folder_is_skipped_without_crashing(self):
        with mock.patch.object(Path, "is_dir", side_effect=PermissionError("denegado")):
            self.assertFalse(bridge._recognizable_install_dir(Path("instalacion")))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "1.0.0").mkdir()
            original = Path.is_dir

            def is_dir(path):
                if path.name == "1.0.0":
                    raise PermissionError("denegado")
                return original(path)

            with mock.patch.object(Path, "is_dir", is_dir):
                self.assertEqual(bridge._version_folders(root), [])

    def test_windows_package_includes_every_doc_linked_from_readme(self):
        source = (ROOT / "build_windows.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        app_files = set()
        for node in tree.body:
            if (isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "APP_FILES"
                            for target in node.targets)):
                app_files.update(ast.literal_eval(node.value))
            elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                  and isinstance(node.value.func, ast.Attribute)
                  and isinstance(node.value.func.value, ast.Name)
                  and node.value.func.value.id == "APP_FILES"
                  and node.value.func.attr == "extend"):
                app_files.update(ast.literal_eval(node.value.args[0]))
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        linked = set(re.findall(r"\]\((docs/[^)#]+)\)", readme))
        self.assertTrue(linked)
        missing = sorted(name for name in linked
                         if name not in app_files or not (ROOT / name).is_file())
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
