"""Pruebas offline de la parte 3 de la auditoria 1.5.5."""
import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import colab_t3 as cli
import models


def load_agent():
    spec = importlib.util.spec_from_file_location(
        "remote_agent_155_p3",
        Path(__file__).resolve().parent.parent / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LlamaTagGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = load_agent()

    def test_known_llama_tags_match_agent_assets(self):
        self.assertEqual(set(cli.KNOWN_LLAMA_TAGS),
                         set(self.agent.LLAMA_ASSET_SHA256))

    def test_glimmer_with_old_state_tag_is_bumped_to_b13489(self):
        glimmer = next(
            m for m in models.catalog("Q4_K_M")
            if m.repo == "meta-models/Muse-Glimmer-1.5-30B-GGUF")
        args = cli.build_parser().parse_args(glimmer.args(131072, True))
        previous = {
            "session": cli.DEFAULT_SESSION,
            "repo": glimmer.repo,
            "model_file": glimmer.file,
            "mmproj_file": glimmer.projection,
            "llama_tag": "b13335",
        }
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            opts = cli.resolve_up_options(args, previous)
            # Tambien con el tag viejo explicito en linea de comandos.
            explicit = cli.build_parser().parse_args([
                "up", "--repo", glimmer.repo, "--model-file", glimmer.file,
                "--mmproj-file", glimmer.projection, "--llama-tag", "b13335"])
            opts_explicit = cli.resolve_up_options(explicit, {})
        self.assertEqual(opts["llama_tag"], "b13489")
        self.assertEqual(opts["mmproj_file"], glimmer.projection)
        self.assertEqual(opts_explicit["llama_tag"], "b13489")
        self.assertIn("b13489", out.getvalue())

    def test_old_tag_without_mmproj_is_still_allowed(self):
        args = cli.build_parser().parse_args([
            "up", "--no-mmproj", "--llama-tag", "b13335"])
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["llama_tag"], "b13335")

    def test_agent_rejects_mmproj_with_old_tag_before_bootstrap(self):
        base = {"format": "gguf", "backend": "llamacpp", "repo": "org/model",
                "model_file": "model.gguf", "mmproj_file": "mmproj.gguf",
                "alias": "model", "context": 4096, "output": 1024,
                "port": 8090, "llama_tag": "b13335"}
        with self.assertRaises(RuntimeError) as caught:
            self.agent.validate_bootstrap_params(dict(base))
        self.assertIn("b13489", str(caught.exception))
        self.agent.validate_bootstrap_params(dict(base, llama_tag="b13489"))
        self.agent.validate_bootstrap_params(dict(base, mmproj_file="", llama_tag="b13335"))


class UpStateTests(unittest.TestCase):
    def _run_up(self, smoke_side_effect, bootstrap_extra=None, args_extra=(),
                failure=None):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        bootstrap = {"ok": True, "reused": False, "gpu_name": "NVIDIA A100",
                     "vram_gib": 40.0, "driver": "1", "context": 8192, "output": 4096,
                     "alias": cli.DEFAULT_ALIAS, "served_model_id": cli.DEFAULT_ALIAS,
                     "port": 8090, "api_key": "k", "instance_id": "i", "config_hash": "h"}
        bootstrap.update(bootstrap_extra or {})
        args = cli.build_parser().parse_args([
            "up", "--session", "s", "--no-configure", "--tunnel", "ssh", *args_extra])
        patches = [
            mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab.exe")),
            mock.patch.object(cli, "get_sessions", return_value={"s": {"hardware": "A100"}}),
            mock.patch.object(cli, "ensure_ssh_identity", return_value=Path("key")),
            mock.patch.object(cli, "port_in_use", return_value=False),
            mock.patch.object(cli, "run_remote", return_value=(0, "", bootstrap)),
            mock.patch.object(cli, "open_ssh_tunnel",
                              return_value=("http://127.0.0.1:18080/v1", 123)),
            mock.patch.object(cli, "check_endpoint",
                              return_value={"ok": True, "health_status": 200,
                                            "models_status": 200,
                                            "models": [cli.DEFAULT_ALIAS], "detail": ""}),
            mock.patch.object(cli, "smoke_chat", side_effect=smoke_side_effect),
        ]
        if failure is not None:
            patches.append(mock.patch.object(cli, failure[0],
                                             side_effect=failure[1]))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.assertEqual(cli.cmd_up(args), 0)
        state = json.loads(cli.state_path().read_text(encoding="utf-8"))
        self.last_tmp = tmp
        return state


if __name__ == "__main__":
    unittest.main()
