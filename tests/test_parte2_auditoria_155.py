"""Pruebas offline de la parte 2 de la auditoría 1.5.5.

Descarga HF, supply chain, secretos/logs, estado/migración y restos de baseline.
"""

import contextlib
import importlib.util
import io
import json
import os
import re
import stat
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import backends  # noqa: E402
import colab_t3 as ct  # noqa: E402


def load_agent():
    spec = importlib.util.spec_from_file_location(
        "remote_agent_p2_155", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DownloadSamplingTests(unittest.TestCase):
    def test_foreign_and_stale_incompletes_are_ignored(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = tmp / "models" / "org" / "model"
        download = folder / ".cache" / "huggingface" / "download"
        download.mkdir(parents=True)
        expected = ["a.safetensors", "sub/b.json"]
        short_a = agent._hf_short_hash("a.safetensors.metadata")
        short_b = agent._hf_short_hash("b.json.metadata")
        # Incompleto esperado de a.safetensors (con uuid de proceso).
        (download / f"{short_a}.e5f60708.abcd1234.incomplete").write_bytes(b"x" * 500)
        # Incompleto de un archivo que no se esta descargando.
        foreign = agent._hf_short_hash("other.safetensors.metadata")
        (download / f"{foreign}.e5f60708.incomplete").write_bytes(b"z" * 9000)
        (download / "model.gguf.incomplete").write_bytes(b"z" * 9000)
        (download / "unrelated.incomplete").write_bytes(b"z" * 9000)
        # Incompleto esperado en subcarpeta (segun metadata_path).
        subdir = download / "sub"
        subdir.mkdir()
        (subdir / f"{short_b}.11223344.incomplete").write_bytes(b"y" * 300)
        self.assertEqual(
            agent._download_progress_bytes(folder, expected), 800)
        # Solo a.safetensors: no se cuela el de sub/b.json ni los ajenos.
        self.assertEqual(
            agent._download_progress_bytes(folder, ["a.safetensors"]), 500)

    def test_destination_and_incomplete_are_not_added_for_same_file(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = tmp / "models" / "org" / "model"
        folder.mkdir(parents=True)
        (folder / "a.safetensors").write_bytes(b"a" * 400)
        (folder / "a.safetensors.incomplete").write_bytes(b"b" * 700)
        (folder / "b.safetensors").write_bytes(b"c" * 1000)
        self.assertEqual(
            agent._download_progress_bytes(folder, ["a.safetensors", "b.safetensors"]),
            1700)

    def test_worker_only_counts_monotonic_growth_as_progress(self):
        agent = load_agent()
        values = iter([100, 200, 50, 60, 50, 60, 50, 60, 50, 60])
        seen = []

        def bytes_fn():
            return next(values, 50)

        worker = "import time\ntime.sleep(5)\n"
        with mock.patch.object(agent, "HF_STALL_TIMEOUT", 0.3), \
                mock.patch.object(agent, "HF_DOWNLOAD_DEADLINE", 5.0):
            with self.assertRaisesRegex(RuntimeError, "estancada"):
                agent._run_hf_download_worker(
                    "modelo", {"mode": "snapshot"}, bytes_fn,
                    progress=lambda now, current, started: seen.append(current),
                    interval=0.05, worker_code=worker)
        self.assertIn(200, seen)
        self.assertEqual(seen, sorted(seen))
        self.assertEqual(max(seen), 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
