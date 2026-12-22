"""Auditoria 1.6.3: proxys huerfanos, herencia de opciones de `up`, configure y status."""
import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import colab_t3 as ct  # noqa: E402


def _completed(stdout, returncode=0):
    return subprocess.CompletedProcess(["powershell"], returncode, stdout, None)


class OrphanProxyWindowsTests(unittest.TestCase):
    def pids(self, stdout, returncode=0):
        with mock.patch.object(ct.os, "name", "nt"), \
                mock.patch.object(ct, "run_capture",
                                  return_value=_completed(stdout, returncode)) as run:
            return ct._orphan_proxy_pids("s"), run.call_args.args[0][-1]

    def test_powershell_error_text_is_not_read_as_pids(self):
        # stderr llega mezclado en stdout; el mensaje trae numeros sueltos.
        error = ("No se puede llamar a un método en una expresión con valor NULL.\n"
                 "En línea: 1 Carácter: 48\n")
        self.assertEqual(self.pids(error, 1)[0], [])
        self.assertEqual(self.pids(error, 0)[0], [])

    def test_only_prefixed_lines_with_exit_zero_are_pids(self):
        out = "COLAT3_PID=321\nEn línea: 1 Carácter: 48\r\nCOLAT3_PID=654\r\n"
        self.assertEqual(self.pids(out)[0], [321, 654])
        self.assertEqual(self.pids(out, 1)[0], [])

    def test_script_skips_null_command_line_before_using_it(self):
        script = self.pids("")[1]
        guard = script.index("$_.CommandLine -and ")
        self.assertLess(guard, script.index(".Contains("))
        self.assertIn("'COLAT3_PID=' + $_.ProcessId", script)


class ChangeOfModelTests(unittest.TestCase):
    """`up` de otro modelo en la misma sesion no arrastra el manifiesto anterior."""

    def options(self, argv, previous):
        args = ct.build_parser().parse_args(["up", "--opencode-config", "x.json", *argv])
        with mock.patch.dict(os.environ, BRIDGE_OFFLINE="1"):
            return ct.resolve_up_options(args, previous)

    def split_gguf(self):
        return {"session": ct.DEFAULT_SESSION, "repo": "org/big-GGUF", "quant": "Q6_K",
                "format": "gguf", "backend": "llamacpp", "model_file": "big-1.gguf",
                "model_files": ["big-1.gguf", "big-2.gguf"]}

    def safetensors(self):
        return {"session": ct.DEFAULT_SESSION, "repo": "org/st", "format": "safetensors",
                "backend": "vllm", "architecture": "Qwen3ForCausalLM",
                "model_file": "model.safetensors",
                "model_files": ["model.safetensors", "config.json"]}

    def test_other_repo_does_not_inherit_split_shards(self):
        opts = self.options(["--repo", "org/small-GGUF", "--model-file", "small.gguf"],
                            self.split_gguf())
        self.assertEqual(opts["model_files"], [])
        self.assertEqual(opts["model_file"], "small.gguf")

    def test_gguf_after_safetensors(self):
        opts = self.options(["--repo", "org/small-GGUF", "--model-file", "small.gguf"],
                            self.safetensors())
        self.assertEqual((opts["format"], opts["backend"], opts["model_files"]),
                         ("gguf", "llamacpp", []))

    def test_safetensors_after_gguf_without_format_flags(self):
        opts = self.options(["--repo", "org/st", "--model-files", "model.safetensors",
                             "--architecture", "Qwen3ForCausalLM"], self.split_gguf())
        self.assertEqual(opts["format"], "safetensors")
        self.assertNotEqual(opts["backend"], "llamacpp")

    def test_other_file_of_same_repo_drops_old_shards(self):
        opts = self.options(["--model-file", "big-q4.gguf", "--quant", "Q4_K_M"],
                            self.split_gguf())
        self.assertEqual(opts["model_files"], [])
        previous = self.split_gguf() | {"repo": ct.DEFAULT_REPO}
        opts = self.options(["--quant", "Q4_K_M"], previous)
        self.assertEqual(opts["model_files"], [])
        self.assertIn("Q4_K_M", opts["model_file"])

    def test_retry_of_same_model_keeps_manifest(self):
        for argv in ([], ["--model-file", "big-1.gguf", "--quant", "Q6_K"]):
            opts = self.options(argv, self.split_gguf())
            self.assertEqual(opts["model_files"], ["big-1.gguf", "big-2.gguf"])
        opts = self.options([], self.safetensors())
        self.assertEqual((opts["format"], opts["backend"]), ("safetensors", "vllm"))


class ConfigureAndStatusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.dict(os.environ, COLAB_T3_HOME=self.tmp,
                                          BRIDGE_OFFLINE="1"))

    def test_configure_does_not_write_null_key_with_locked_keyring(self):
        state = {"tunnel_url": "http://127.0.0.1:8000/v1", "secure": True,
                 "api_key": None, "credential_error": "llavero bloqueado"}
        with mock.patch.object(ct, "load_state", return_value=state), \
                mock.patch.object(ct, "save_state") as save, \
                mock.patch.object(ct, "_save_opencode") as configure:
            with self.assertRaises(ct.ToolError):
                ct.cmd_configure(mock.Mock(opencode_config="x.json"))
        configure.assert_not_called()
        save.assert_not_called()

    def test_status_of_other_session_does_not_show_saved_endpoint(self):
        state = {"session": "uno", "tunnel_url": "http://127.0.0.1:8000/v1",
                 "api_key": "k", "alias": "m", "provider": "p"}
        output = io.StringIO()
        with mock.patch.object(ct, "load_state", return_value=state), \
                mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab")), \
                mock.patch.object(ct, "get_sessions", return_value={}), \
                mock.patch.object(ct, "check_endpoint") as check, \
                redirect_stdout(output):
            ct.cmd_status(mock.Mock(session="dos"))
        check.assert_not_called()
        self.assertNotIn(state["tunnel_url"], output.getvalue())


if __name__ == "__main__":
    unittest.main()
