import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent


def load_agent():
    spec = importlib.util.spec_from_file_location("remote_agent_opt", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VmOptimizationTests(unittest.TestCase):
    def setUp(self):
        self.agent = load_agent()

    def test_sha256_uses_file_digest_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.bin"
            payload = b"colab-bridge-sha256-test" * 1024
            path.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()

            if hasattr(hashlib, "file_digest"):
                with mock.patch.object(
                    self.agent.hashlib, "file_digest", wraps=hashlib.file_digest
                ) as fd_mock:
                    self.assertEqual(self.agent.sha256_file(path), expected)
                    self.assertEqual(self.agent._sha256_file(path), expected)
                    self.assertEqual(fd_mock.call_count, 2)

            # Fallback path when file_digest is unavailable (Python < 3.11)
            real_sha256 = hashlib.sha256
            fake_hashlib = mock.Mock(spec=["sha256"])
            fake_hashlib.sha256.side_effect = real_sha256
            with mock.patch.object(self.agent, "hashlib", fake_hashlib):
                self.assertEqual(self.agent.sha256_file(path), expected)
                self.assertEqual(self.agent._sha256_file(path), expected)

    def test_safetensors_sidecar_hit_and_miss_and_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            p1 = folder / "a.safetensors"
            p2 = folder / "b.safetensors"
            d1 = b"A" * (1024 * 1024 + 10)
            d2 = b"B" * (1024 * 1024 + 20)
            p1.write_bytes(d1)
            p2.write_bytes(d2)
            files = ["a.safetensors", "b.safetensors"]
            sizes = [len(d1), len(d2)]
            hashes = [hashlib.sha256(d1).hexdigest(), hashlib.sha256(d2).hexdigest()]

            with mock.patch.object(
                self.agent, "_sha256_file", wraps=self.agent._sha256_file
            ) as hash_mock:
                # First check: hashes both files (in parallel) and writes sidecar
                self.assertTrue(self.agent.safetensors_cached(folder, files, sizes, hashes))
                self.assertEqual(hash_mock.call_count, 2)
                sidecar_path = folder / self.agent.VERIFIED_SIDECAR_NAME
                self.assertTrue(sidecar_path.is_file())
                if os.name != "nt":
                    self.assertEqual(sidecar_path.stat().st_mode & 0o777, 0o600)

                # Second check: sidecar hit, skips re-hashing
                self.assertTrue(self.agent.safetensors_cached(folder, files, sizes, hashes))
                self.assertEqual(hash_mock.call_count, 2)

                # Changing mtime forces re-hash of that file only
                st = p1.stat()
                os.utime(p1, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
                self.assertTrue(self.agent.safetensors_cached(folder, files, sizes, hashes))
                self.assertEqual(hash_mock.call_count, 3)

                # Corrupt sidecar triggers full re-hash cleanly
                sidecar_path.write_text("{not valid json", encoding="utf-8")
                self.assertTrue(self.agent.safetensors_cached(folder, files, sizes, hashes))
                self.assertEqual(hash_mock.call_count, 5)

                # Size mismatch fails immediately without writing bad entry
                self.assertFalse(self.agent.safetensors_cached(folder, files, [sizes[0] + 1, sizes[1]], hashes))

    def test_cached_gguf_ok_sidecar_hit_and_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            payload = b"GGUF" + b"\x00" * (1024 * 1024 + 32)
            path.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()

            with mock.patch.object(
                self.agent, "_sha256_file", wraps=self.agent._sha256_file
            ) as hash_mock:
                self.assertTrue(self.agent._cached_gguf_ok(path, len(payload), digest))
                self.assertEqual(hash_mock.call_count, 1)
                # Sidecar hit skips re-hashing
                self.assertTrue(self.agent._cached_gguf_ok(path, len(payload), digest))
                self.assertEqual(hash_mock.call_count, 1)
                # Mtime change invalidates sidecar entry
                st = path.stat()
                os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
                self.assertTrue(self.agent._cached_gguf_ok(path, len(payload), digest))
                self.assertEqual(hash_mock.call_count, 2)

    def test_pip_install_cmd_with_and_without_uv(self):
        with mock.patch.object(self.agent.shutil, "which", return_value="/usr/local/bin/uv"):
            cmd = self.agent._pip_install_cmd(
                ("pkg==1.0",), python_exe="/opt/venv/bin/python", extra_args=("--no-build-isolation",)
            )
            self.assertEqual(
                cmd,
                [
                    "/usr/local/bin/uv", "pip", "install",
                    "--python", "/opt/venv/bin/python",
                    "-q", "--no-build-isolation", "pkg==1.0",
                ],
            )

        with mock.patch.object(self.agent.shutil, "which", return_value=None):
            cmd = self.agent._pip_install_cmd(
                ("pkg==1.0",), python_exe="/opt/venv/bin/python"
            )
            self.assertEqual(
                cmd,
                [
                    "/opt/venv/bin/python", "-m", "pip", "install",
                    "-q", "--disable-pip-version-check", "pkg==1.0",
                ],
            )

    def test_backend_venv_dir_and_vllm_bin_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.agent.WORK = Path(tmp)
            v_dir = self.agent._backend_venv_dir("vllm")
            fork_dir = self.agent._backend_venv_dir("vllm-mistral-fork")
            self.assertEqual(v_dir, Path(tmp) / "venvs" / "vllm")
            self.assertEqual(fork_dir, Path(tmp) / "venvs" / "vllm-mistral-fork")
            self.assertNotEqual(v_dir, fork_dir)

            bin_name = "Scripts/vllm.exe" if os.name == "nt" else "bin/vllm"
            venv_bin = v_dir / bin_name
            venv_bin.parent.mkdir(parents=True, exist_ok=True)
            venv_bin.write_text("#!/bin/sh\n", encoding="utf-8")

            with mock.patch.object(self.agent.shutil, "which", return_value="/global/bin/vllm"):
                # Isolated venv binary wins for vllm
                self.assertEqual(self.agent._backend_vllm_bin("vllm"), str(venv_bin))
                # Backend without its own venv binary falls back to global which("vllm")
                self.assertEqual(self.agent._backend_vllm_bin("vllm-mistral-fork"), "/global/bin/vllm")

    def test_ensure_vllm_preserves_other_backend_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.agent.WORK = Path(tmp)
            fork_marker = Path(tmp) / ".backend-vllm-mistral-fork.json"
            fork_marker.write_text(json.dumps({"backend": "vllm-mistral-fork"}), encoding="utf-8")
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append([str(c) for c in cmd])
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch.object(self.agent.shutil, "which", side_effect=lambda name: "/usr/bin/vllm" if name == "vllm" else None), \
                    mock.patch.object(self.agent, "run", side_effect=fake_run), \
                    mock.patch.object(self.agent, "_vllm_version_status", return_value=("ok", "0.35.0")):
                self.agent.ensure_vllm("vllm")

            self.assertTrue(fork_marker.exists())
            self.assertTrue(any("venv" in c and "--system-site-packages" in c for c in calls))
            marker = json.loads((Path(tmp) / ".backend-vllm.json").read_text(encoding="utf-8"))
            self.assertEqual(marker["venv_dir"], str(Path(tmp) / "venvs" / "vllm"))


if __name__ == "__main__":
    unittest.main()
