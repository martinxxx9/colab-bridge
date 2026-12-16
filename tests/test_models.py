import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import models


class ModelTests(unittest.TestCase):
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
