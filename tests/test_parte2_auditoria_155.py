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


class SupplyChainTests(unittest.TestCase):
    def test_ensure_hf_hub_accepts_exact_pinned_versions(self):
        agent = load_agent()
        hub = types.ModuleType("huggingface_hub")
        hub.hf_hub_download = lambda **kwargs: ""
        xet = types.ModuleType("hf_xet")
        agent.run = mock.Mock(side_effect=AssertionError("no debe reinstalar"))
        versions = {"huggingface_hub": agent.HF_HUB_VERSION,
                    "hf-xet": agent.HF_XET_VERSION}
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub, "hf_xet": xet}), \
                mock.patch.object(agent, "_installed_dist_version",
                                  side_effect=lambda name: versions.get(name, "")):
            self.assertIs(agent.ensure_hf_hub(), hub)
        agent.run.assert_not_called()

    def test_ensure_hf_hub_reinstalls_and_fails_clear_if_pin_not_met(self):
        agent = load_agent()
        hub = types.ModuleType("huggingface_hub")
        hub.hf_hub_download = lambda **kwargs: ""
        hub.__version__ = "2.7.0"
        xet = types.ModuleType("hf_xet")
        xet.__version__ = "1.7.0"
        calls = []
        agent.run = lambda cmd, **kwargs: calls.append([str(c) for c in cmd])
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub, "hf_xet": xet}), \
                mock.patch.object(agent, "_installed_dist_version",
                                  side_effect=lambda name: "2.7.0" if name == "huggingface_hub" else "1.7.0"):
            with self.assertRaisesRegex(RuntimeError, "pins fijados"):
                agent.ensure_hf_hub()
        command = next(cmd for cmd in calls if "pip" in cmd)
        self.assertIn(f"huggingface_hub[hf_xet]=={agent.HF_HUB_VERSION}", command)
        self.assertIn(f"hf-xet=={agent.HF_XET_VERSION}", command)
        self.assertNotIn("-U", command)

    def test_opencode_subprocesses_do_not_inherit_hf_token(self):
        captured = []

        def fake_capture(cmd, timeout=None, env=None, cwd=None):
            captured.append(dict(env or {}))
            return SimpleNamespace(returncode=0, stdout="colab/m\n", stderr="")

        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_token_secreto123",
                                          "HUGGING_FACE_HUB_TOKEN": "hf_otro123",
                                          "OPENCODE_CONFIG_CONTENT": "{}",
                                          "OTRA": "1"}), \
                mock.patch.object(ct.shutil, "which", return_value="opencode"), \
                mock.patch.object(ct, "run_capture", side_effect=fake_capture):
            ct.verify_opencode_model("colab", "m")
            ct.reload_opencode_service()
        self.assertEqual(len(captured), 2)
        for env in captured:
            self.assertNotIn("HF_TOKEN", env)
            self.assertNotIn("HUGGING_FACE_HUB_TOKEN", env)
            self.assertNotIn("OPENCODE_CONFIG_CONTENT", env)
            self.assertEqual(env.get("OTRA"), "1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
