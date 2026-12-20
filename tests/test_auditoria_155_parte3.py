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


class ContextSamplingSmokeTests(unittest.TestCase):
    def test_safetensors_vl_limit_reads_text_config(self):
        data = {
            "siblings": [
                {"rfilename": "model.safetensors", "size": 8 * 2**30},
                {"rfilename": "config.json", "size": 1000},
                {"rfilename": "tokenizer.json", "size": 2000},
            ],
            "config": {
                "architectures": ["Qwen3VLForConditionalGeneration"],
                "model_type": "qwen3_vl",
                "text_config": {"max_position_embeddings": 131072,
                                "num_hidden_layers": 36, "num_attention_heads": 32,
                                "num_key_value_heads": 8, "head_dim": 128},
            },
        }
        with mock.patch.object(models, "hf_json", return_value=data):
            model = models.search("org/vl")[0]
        self.assertEqual(model.limit, 131072)
        self.assertEqual(models._context_limit_from_config(
            {"text_config": {"max_model_len": 262144}}), 262144)
        self.assertEqual(models._context_limit_from_config(
            {"max_position_embeddings": 65536,
             "text_config": {"max_position_embeddings": 131072}}), 131072)

    def test_sampling_uses_exact_family_not_repo_substring(self):
        profile = models._sampling_profile
        self.assertEqual(profile("org/Qwen3-Coder-30B", "Qwen3-Coder-30B", "Coding",
                                 "Qwen3MoeForCausalLM", "qwen3_moe"),
                         {"temperature": 0.7, "top_p": 0.8, "top_k": 20})
        self.assertEqual(profile("org/Qwen3-8B", "Qwen3-8B", "General",
                                 "Qwen3ForCausalLM", "qwen3"),
                         {"temperature": 0.6, "top_p": 0.95, "top_k": 20})
        self.assertEqual(profile("org/Llama-3.3-70B", "Llama-3.3-70B", "General",
                                 "LlamaForCausalLM", "llama"),
                         {"temperature": 0.6, "top_p": 0.9, "top_k": 20})
        # Un Gemma en un repo con "qwen3-coder" o "nemotron" no hereda su sampling.
        self.assertEqual(profile("org/Qwen3-Coder-Nemotron", "Qwen3-Coder-Nemotron",
                                 "General", "Gemma3ForCausalLM", "gemma3"),
                         {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        self.assertEqual(profile("org/llama-3.3-qwen3", "llama-3.3-qwen3", "General",
                                 "Gemma3ForCausalLM", "gemma3"),
                         {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        # Gemma/Qwen con "coder" pegado sin token exacto tampoco hereda.
        self.assertEqual(profile("org/decoder", "decoder", "General",
                                 "Qwen3ForCausalLM", "qwen3"),
                         {"temperature": 0.6, "top_p": 0.95, "top_k": 20})

    def test_vision_smoke_accepts_phrases_but_rejects_wrong_or_negated(self):
        def check(answer):
            body = {"choices": [{"message": {"content": answer}}]}
            with mock.patch.object(cli, "http_json", return_value=(200, body, "")):
                return cli.smoke_vision("http://localhost", "k", "m")

        for answer in ("Red", "The main color of the square is red.",
                       "It is red.", "Rojo oscuro", "This image shows a red square.",
                       "The square is reddish."):
            with self.subTest(answer=answer):
                self.assertTrue(check(answer)[0], answer)
        for answer in ("Blue", "The main color is blue, not red.",
                       "The square is not red.", "No es rojo.",
                       "I cannot see the image.", "There is no red in the image.",
                       "Green and red.", ""):
            with self.subTest(answer=answer):
                self.assertFalse(check(answer)[0], answer)


class ValidationExactnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = load_agent()

    def _valid(self, **extra):
        params = {"format": "gguf", "backend": "llamacpp", "repo": "org/model",
                  "model_file": "model.gguf", "mmproj_file": "", "alias": "model",
                  "context": 4096, "output": 1024, "port": 8090,
                  "llama_tag": "b13489"}
        params.update(extra)
        return params

    def test_missing_repo_and_lax_types_are_rejected_before_anything_runs(self):
        validate = self.agent.validate_bootstrap_params
        validate(self._valid(load_timeout=600))
        bad = [
            {k: v for k, v in self._valid().items() if k != "repo"},
            self._valid(repo=""),
            self._valid(context=True),
            self._valid(context=4096.0),
            self._valid(context="4096"),
            self._valid(context_limit=False),
            self._valid(output=True),
            self._valid(output=1024.5),
            self._valid(output="1024"),
            self._valid(port=True),
            self._valid(port=8090.0),
            self._valid(port="8090"),
            self._valid(load_timeout=True),
            self._valid(load_timeout=600.0),
            self._valid(load_timeout="600"),
            self._valid(load_timeout=0),
            self._valid(load_timeout=-1),
            self._valid(load_timeout=self.agent.MAX_LOAD_TIMEOUT + 1),
            self._valid(kv_kib=True),
            self._valid(kv_kib="64"),
            self._valid(kv_window=1.0),
            self._valid(size_gib="30"),
            self._valid(size_gib=True),
            self._valid(alias=123),
        ]
        for case in bad:
            with self.subTest(case=case), self.assertRaises(RuntimeError):
                validate(case)

    def test_bad_load_timeout_fails_before_gpu_or_download(self):
        params = self._valid(load_timeout="900")
        with mock.patch.object(self.agent, "detect_gpu",
                               side_effect=AssertionError("no gpu")), \
                mock.patch.object(self.agent, "ensure_llama",
                                  side_effect=AssertionError("no descargar")):
            with self.assertRaises(RuntimeError):
                self.agent.action_bootstrap(params)

    def test_missing_repo_fails_before_gpu_or_download(self):
        params = {k: v for k, v in self._valid().items() if k != "repo"}
        with mock.patch.object(self.agent, "detect_gpu",
                               side_effect=AssertionError("no gpu")), \
                mock.patch.object(self.agent, "ensure_model",
                                  side_effect=AssertionError("no descargar")):
            with self.assertRaises(RuntimeError):
                self.agent.action_bootstrap(params)


class ParserExactnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = load_agent()

    def test_family_is_not_taken_from_repo_substring(self):
        parser = self.agent.tool_call_parser_for
        self.assertEqual(parser("Gemma3ForCausalLM", "gemma3", "org/llama-3-distill"), "")
        self.assertEqual(parser("GemmaForCausalLM", "gemma", "org/DeepSeek-R1"), "")
        self.assertEqual(parser("QwenForCausalLM", "qwen", "org/Qwen-7B"), "")
        self.assertEqual(parser("LlamaForCausalLM", "llama", "org/gemma-3"), "")
        self.assertEqual(parser("DeepseekV3ForCausalLM", "deepseek_v3", "org/llama-3-distill"),
                         "deepseek_v3")

    def test_cascade3_and_qwen35_have_no_invented_parser(self):
        parser = self.agent.tool_call_parser_for
        reasoning = self.agent.reasoning_parser_for
        for arch, kind, repo in (
                ("Qwen3_5ForCausalLM", "qwen3_5", "unsloth/Qwen3.5-9B-GGUF"),
                ("Qwen3_5MoeForCausalLM", "qwen3_5_moe", "org/Qwen3.5-Coder-30B"),
                ("NemotronHForCausalLM", "nemotron_h",
                 "Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF"),
                ("CascadeForCausalLM", "cascade3", "org/cascade-3-qwen3-thinking")):
            with self.subTest(arch=arch):
                self.assertEqual(parser(arch, kind, repo), "")
                self.assertEqual(reasoning("vllm", arch, kind, "", repo), "")
        # Incluso si el config declarase arquitectura Qwen3, el repo 3.5 no hereda.
        self.assertEqual(parser("Qwen3ForCausalLM", "qwen3",
                                "unsloth/Qwen3.5-9B-GGUF"), "")
        self.assertEqual(reasoning("vllm", "Qwen3ForCausalLM", "qwen3", "",
                                   "org/Qwen3.5-8B-Thinking"), "")
        cmd = self.agent.serve_command(
            "vllm", "/m", "m", 8090, "k", 8192,
            architecture="Qwen3_5ForCausalLM", model_type="qwen3_5",
            repo="org/Qwen3.5-9B")
        self.assertNotIn("--enable-auto-tool-choice", cmd)
        self.assertNotIn("--tool-call-parser", cmd)

    def test_reasoning_family_exact_with_repo_tiebreak(self):
        reasoning = self.agent.reasoning_parser_for
        self.assertEqual(reasoning("vllm", "Qwen3ForCausalLM", "qwen3", "",
                                   "org/Qwen3-8B-Thinking"), "qwen3")
        self.assertEqual(reasoning("vllm", "DeepseekV3ForCausalLM", "deepseek_v3", "",
                                   "org/DeepSeek-R1"), "deepseek_r1")
        self.assertEqual(reasoning("vllm", "Qwen2ForCausalLM", "qwen2", "",
                                   "org/QwQ-32B"), "deepseek_r1")
        self.assertEqual(reasoning("vllm", "MistralForCausalLM", "mistral", "",
                                   "org/Magistral-Small"), "mistral")
        self.assertEqual(reasoning("vllm", "Gemma3ForCausalLM", "gemma3", "",
                                   "org/DeepSeek-R1"), "")
        self.assertEqual(reasoning("vllm", "Gemma3ForCausalLM", "gemma3", "",
                                   "org/Qwen3-Thinking"), "")

    def test_dead_backends_serve_command_does_not_announce_tools_without_parser(self):
        import backends
        cmd = backends.serve_command(
            "vllm", model="/m", alias="m", port=8090, api_key="k", context=8192)
        self.assertNotIn("--enable-auto-tool-choice", cmd)
        self.assertNotIn("--tool-call-parser", cmd)
        fork = backends.serve_command(
            "vllm-mistral-fork", model="/m", alias="m", port=8090, api_key="k",
            context=8192)
        self.assertIn("--enable-auto-tool-choice", fork)
        self.assertEqual(fork[fork.index("--tool-call-parser") + 1], "mistral")


class GatedCliTests(unittest.TestCase):
    def test_gated_inferred_from_catalog_blocks_without_token(self):
        gated = models.Model("G", "org/gated-GGUF", "g.gguf", "General", 1, 48,
                             8192, gated=True)
        args = cli.build_parser().parse_args([
            "up", "--repo", "org/gated-GGUF", "--model-file", "g.gguf", "--no-mmproj"])
        with mock.patch.object(models, "catalog", return_value=[gated]):
            opts = cli.resolve_up_options(args, {})
        self.assertTrue(opts["gated"])
        self.assertTrue(opts["needs_hf_token"])

        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {
            "COLAB_T3_HOME": str(tmp / "state"),
            "HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""})
        env.start()
        self.addCleanup(env.stop)
        with mock.patch.object(cli, "load_state", return_value={}), \
                mock.patch.object(cli, "_infer_gated", return_value=True), \
                mock.patch.object(cli, "ensure_colab_cli",
                                  side_effect=AssertionError("no debe reservar")), \
                mock.patch.object(cli, "grab_gpu") as grab:
            with self.assertRaises(cli.ToolError) as caught:
                cli.cmd_up(args)
        self.assertIn("HF_TOKEN", str(caught.exception))
        grab.assert_not_called()

    def test_gated_inferred_from_api_for_external_repo(self):
        args = cli.build_parser().parse_args([
            "up", "--repo", "org/external", "--model-file", "x.gguf", "--no-mmproj"])
        with mock.patch.object(cli, "_catalog_model", return_value=None), \
                mock.patch.dict(os.environ, {"BRIDGE_OFFLINE": ""}), \
                mock.patch.object(models, "hf_json",
                                  return_value={"gated": "manual"}) as api:
            opts = cli.resolve_up_options(args, {})
        self.assertTrue(opts["gated"])
        self.assertTrue(opts["needs_hf_token"])
        api.assert_called_once_with("/org/external")

    def test_abort_before_bootstrap_cleans_remote_token_file(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {
            "COLAB_T3_HOME": str(tmp / "state"), "HF_TOKEN": "hf_pc_token_123"})
        env.start()
        self.addCleanup(env.stop)
        args = cli.build_parser().parse_args([
            "up", "--session", "s", "--no-configure", "--tunnel", "ssh",
            "--drive", "--needs-hf-token"])
        with mock.patch.object(cli, "load_state", return_value={}), \
                mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(cli, "get_sessions",
                                  return_value={"s": {"hardware": "A100"}}), \
                mock.patch.object(cli, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(cli, "port_in_use", return_value=False), \
                mock.patch.object(cli, "_upload_hf_token") as upload, \
                mock.patch.object(cli, "run_stream", return_value=(1, "")) as drive, \
                mock.patch.object(cli, "run_remote",
                                  return_value=(0, "", {"ok": True, "removed": True})) as remote:
            with self.assertRaises(cli.ToolError) as caught:
                cli.cmd_up(args)
        self.assertIn("Drive", str(caught.exception))
        upload.assert_called_once()
        drive.assert_called_once()
        remote.assert_called_once()
        self.assertEqual(remote.call_args.args[2], {"action": "cleanup_hf_token"})

    def test_agent_cleanup_action_removes_only_token_file(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        token = tmp / "token"
        token.write_text("hf_x\n", encoding="utf-8")
        other = tmp / "keep"
        other.write_text("keep", encoding="utf-8")
        with mock.patch.object(agent, "HF_TOKEN_FILE", token):
            result = agent.action_cleanup_hf_token({})
        self.assertTrue(result["removed"])
        self.assertFalse(token.exists())
        self.assertTrue(other.exists())

    def test_agent_token_file_requires_0600_on_posix(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bad = tmp / "bad-mode"
        bad.write_text("hf_file_secret\n", encoding="utf-8")
        bad.chmod(0o644)
        with mock.patch.object(agent.os, "name", "posix"):
            with self.assertRaisesRegex(RuntimeError, "0600"):
                agent._consume_hf_token_file(bad)
        self.assertFalse(bad.exists())
        if os.name != "nt":
            good = tmp / "good-mode"
            good.write_text("hf_file_secret\n", encoding="utf-8")
            good.chmod(0o600)
            with mock.patch.dict(os.environ, {
                    "HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""}):
                self.assertEqual(agent._consume_hf_token_file(good), "hf_file_secret")
            self.assertFalse(good.exists())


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
