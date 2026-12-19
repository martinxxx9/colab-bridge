"""Pruebas offline de la parte 3 de la auditoría 1.5.0 (API, visión y rendimiento)."""
import json
import unittest
from unittest import mock

import colab_t3 as cli
import models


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


if __name__ == "__main__":
    unittest.main()
