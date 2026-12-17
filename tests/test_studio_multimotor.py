import os
import tempfile
import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

if find_spec("PySide6"):
    import studio


@unittest.skipUnless(find_spec("PySide6"), "PySide6 no instalado")
class MultimotorDesktop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, COLAB_T3_HOME=tmp.name, BRIDGE_OFFLINE="1")
        env.start()
        self.addCleanup(env.stop)
        self.w = studio.Studio()
        self.w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        self.w.poll = Mock()
        self.w.show()
        self.addCleanup(self.w.hide)

    def nemochonk_tile(self):
        return next(t for t in self.w.tiles if "NemoChonk" in t.title)

    def test_nemochonk_incompatible_on_a100_compatible_on_h100(self):
        w = self.w
        w.info = {"gpu_name": "NVIDIA A100-SXM4-80GB", "vram_gib": 79.6,
                  "free_gib": 79.6, "compute_capability": "8.0"}
        w.show_page(1)
        tile = self.nemochonk_tile()
        self.assertFalse(tile.isEnabled())
        self.assertIn("Safetensors", tile.detail)
        self.assertIn("fork Mistral", tile.detail)
        w.info = {"gpu_name": "NVIDIA H100 80GB HBM3", "vram_gib": 79.6,
                  "free_gib": 79.6, "compute_capability": "9.0"}
        w.show_page(1)
        tile = self.nemochonk_tile()
        self.assertTrue(tile.isEnabled())
        self.assertEqual(w.backend.currentData(), "auto")

    def test_backend_filter(self):
        w = self.w
        w.info = {"gpu_name": "NVIDIA H100", "vram_gib": 79.6,
                  "free_gib": 79.6, "compute_capability": "9.0"}
        w.show_page(1)
        index = w.backend.findData("vllm-mistral-fork")
        self.assertGreaterEqual(index, 0)
        w.backend.setCurrentIndex(index)
        self.assertEqual(len(w.tiles), 1)
        self.assertIn("NemoChonk", w.tiles[0].title)
        self.assertFalse(w.quant.isEnabled())


if __name__ == "__main__":
    unittest.main()
