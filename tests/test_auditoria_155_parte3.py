"""Pruebas offline de la parte 3 de la auditoria 1.5.5."""
import contextlib
import importlib.util
import io
import json
import os
import re
import stat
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
        # M5: limite documentado del catalogo GGUF sin arquitectura: solo
        # coinciden tokens exactos de familia, nunca substrings.
        default = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
        for repo, name in (
                ("org/notqwen3-coder", "notqwen3-coder"),
                ("org/qwen30-coder", "qwen30-coder"),
                ("org/qwen3x-coder", "qwen3x-coder"),
                ("org/not-cascade-30", "not-cascade-30"),
                ("org/nemotronish", "nemotronish"),
                ("org/llama-3.30", "llama-3.30")):
            with self.subTest(repo=repo):
                self.assertEqual(profile(repo, name, "General"), default)
        self.assertEqual(profile("org/Qwen3.5-9B", "Qwen3.5 9B", "General"),
                         {"temperature": 0.6, "top_p": 0.95, "top_k": 20})
        self.assertEqual(profile("org/Nemotron-Labs-Cascade-3-30B",
                                 "Nemotron Labs Cascade 3 30B", "General"),
                         {"temperature": 1.0, "top_p": 0.95, "top_k": 0})

    def test_vision_smoke_accepts_phrases_but_rejects_wrong_or_negated(self):
        def check(answer):
            body = {"choices": [{"message": {"content": answer}}]}
            with mock.patch.object(cli, "http_json", return_value=(200, body, "")):
                return cli.smoke_vision("http://localhost", "k", "m")

        for answer in ("Red", "The main color of the square is red.",
                       "It is red.", "Rojo oscuro", "This image shows a red square.",
                       "The square is reddish.", "It is not blue, it is red.",
                       "No es azul, es rojo."):
            with self.subTest(answer=answer):
                self.assertTrue(check(answer)[0], answer)
        for answer in ("Blue", "The main color is blue, not red.",
                       "The square is not red.", "No es rojo.",
                       "It is not ruby.", "I cannot see the image, but it might be red.",
                       "It might be red.", "Maybe red.",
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

    def test_vllm_requested_parser_without_metadata_rejected_before_gpu_or_download(self):
        params = {"format": "safetensors", "backend": "vllm", "repo": "org/manual",
                  "model_file": "a.safetensors", "model_files": ["a.safetensors"],
                  "mmproj_file": "", "alias": "m", "context": 4096, "output": 1024,
                  "port": 8090, "reasoning": True, "reasoning_parser": "qwen3"}
        with mock.patch.object(self.agent, "detect_gpu",
                               side_effect=AssertionError("no gpu")), \
                mock.patch.object(self.agent, "ensure_vllm",
                                  side_effect=AssertionError("no instalar")):
            with self.assertRaisesRegex(RuntimeError, "Parser"):
                self.agent.action_bootstrap(params)
        fork = dict(params, backend="vllm-mistral-fork", repo="org/native",
                    architecture="MistralNative", reasoning_parser="mistral")
        self.agent.validate_bootstrap_params(fork)
        with self.assertRaises(RuntimeError):
            self.agent.validate_bootstrap_params(dict(fork, reasoning_parser="qwen3"))
        self.assertEqual(self.agent.reasoning_parser_for(
            "vllm-mistral-fork", "MistralNative", "", "mistral", "org/native"),
            "mistral")
        with self.assertRaises(RuntimeError):
            self.agent.reasoning_parser_for(
                "vllm-mistral-fork", "MistralNative", "", "qwen3", "org/native")

    def test_missing_or_empty_port_is_normalized_before_expected_config(self):
        for raw in (None, ""):
            params = {k: v for k, v in self._valid().items() if k != "port"}
            if raw is not None:
                params["port"] = raw
            self.agent.validate_bootstrap_params(params)
            self.assertEqual(params["port"], 8090)
            cfg = self.agent.expected_config(params, 4096)
            self.assertEqual(cfg["port"], 8090)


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

    def test_deepseek_r1_distills_qwen_llama_keep_reasoning_and_drop_tools(self):
        parser = self.agent.tool_call_parser_for
        reasoning = self.agent.reasoning_parser_for
        for arch, kind, repo in (
                ("Qwen2ForCausalLM", "qwen2", "org/DeepSeek-R1-Distill-Qwen-32B"),
                ("LlamaForCausalLM", "llama", "org/DeepSeek-R1-Distill-Llama-70B"),
                ("LlamaForCausalLM", "llama", "org/DeepSeek-R1-Distill-Llama-8B")):
            with self.subTest(repo=repo):
                self.assertEqual(reasoning("vllm", arch, kind, "", repo), "deepseek_r1")
                self.assertEqual(parser(arch, kind, repo), "")
        self.assertEqual(models._reasoning_profile(
            "org/DeepSeek-R1-Distill-Qwen-32B", "DeepSeek-R1-Distill-Qwen-32B",
            "General", "Qwen2ForCausalLM", "qwen2", "vllm"),
            (True, "deepseek_r1"))
        self.assertEqual(models._reasoning_profile(
            "org/DeepSeek-R1-Distill-Llama-8B", "DeepSeek-R1-Distill-Llama-8B",
            "General", "LlamaForCausalLM", "llama", "vllm"),
            (True, "deepseek_r1"))

    def test_model_reasoning_profile_rejects_repo_substring_parsers(self):
        profile = models._reasoning_profile
        for repo, name, arch, kind in (
                ("org/Qwen3-Thinking", "Qwen3-Thinking",
                 "Gemma3ForCausalLM", "gemma3"),
                ("org/Qwen3.5-Thinking", "Qwen3.5-Thinking",
                 "Qwen3_5ForCausalLM", "qwen3_5"),
                ("org/qwen3-thinking", "qwen3-thinking",
                 "NemotronHForCausalLM", "nemotron_h")):
            with self.subTest(arch=arch):
                reasoning, parser = profile(repo, name, "General", arch, kind, "vllm")
                self.assertNotEqual(parser, "qwen3")
        self.assertEqual(profile("org/Qwen3-Thinking", "Qwen3-Thinking",
                                 "General", "Gemma3ForCausalLM", "gemma3", "vllm"),
                         (False, ""))
        self.assertEqual(profile("org/Qwen3.5-Thinking", "Qwen3.5-Thinking",
                                 "General", "Qwen3_5ForCausalLM", "qwen3_5", "vllm"),
                         (True, ""))
        self.assertEqual(profile("org/qwen3-thinking", "qwen3-thinking",
                                 "General", "NemotronHForCausalLM", "nemotron_h",
                                 "vllm"), (True, ""))
        # M5: sin arquitectura/model_type solo cuentan tokens exactos de familia.
        for repo in ("org/notqwen3-thinking", "org/qwen30-thinking",
                     "org/notcascade3-thinking", "org/notdeepseek-r1"):
            with self.subTest(repo=repo):
                self.assertEqual(profile(repo, repo.split("/")[1], "General",
                                         "", "", "llamacpp"), (False, ""))

    def test_requested_reasoning_parser_must_match_model_family(self):
        validate = self.agent.validate_bootstrap_params
        base = {"format": "safetensors", "backend": "vllm", "repo": "org/Qwen3-Thinking",
                "model_file": "a.safetensors", "model_files": ["a.safetensors"],
                "mmproj_file": "", "alias": "m", "context": 4096, "output": 1024,
                "port": 8090, "reasoning": True, "reasoning_parser": "qwen3",
                "architecture": "Gemma3ForCausalLM", "model_type": "gemma3"}
        with mock.patch.object(self.agent, "detect_gpu",
                               side_effect=AssertionError("no gpu")), \
                mock.patch.object(self.agent, "ensure_vllm",
                                  side_effect=AssertionError("no instalar")):
            with self.assertRaises(RuntimeError):
                self.agent.action_bootstrap(base)
        for arch, kind in (("", "qwen3_5"), ("NemotronHForCausalLM", "nemotron_h")):
            with self.subTest(kind=kind), self.assertRaises(RuntimeError):
                validate(dict(base, architecture=arch, model_type=kind))
        with self.assertRaises(RuntimeError):
            self.agent.reasoning_parser_for(
                "vllm", "Gemma3ForCausalLM", "gemma3", "qwen3", "org/Qwen3-Thinking")
        # NB2: tokens Qwen3.5/Cascade 3 en repo prevalecen sobre Qwen3 metadata.
        for repo in ("org/Qwen3.5-Thinking", "org/cascade-3-qwen3-thinking"):
            with self.subTest(repo=repo):
                self.assertEqual(models._reasoning_profile(
                    repo, repo.split("/")[1], "General",
                    "Qwen3ForCausalLM", "qwen3", "vllm"), (True, ""))
                self.assertEqual(self.agent.reasoning_parser_for(
                    "vllm", "Qwen3ForCausalLM", "qwen3", "", repo), "")
                with self.assertRaises(RuntimeError):
                    self.agent.reasoning_parser_for(
                        "vllm", "Qwen3ForCausalLM", "qwen3", "qwen3", repo)
                with self.assertRaises(RuntimeError):
                    validate(dict(base, repo=repo, architecture="Qwen3ForCausalLM",
                                  model_type="qwen3"))
        with self.assertRaises(RuntimeError):
            self.agent.serve_command(
                "vllm", "/m", "m", 8090, "k", 8192,
                architecture="Qwen3_5ForCausalLM", model_type="qwen3_5",
                repo="org/Qwen3.5-Thinking", reasoning_parser="qwen3")
        cmd = self.agent.serve_command(
            "vllm", "/m", "m", 8090, "k", 8192,
            architecture="Qwen3ForCausalLM", model_type="qwen3",
            repo="org/Qwen3-8B-Thinking", reasoning_parser="qwen3")
        self.assertEqual(cmd[cmd.index("--reasoning-parser") + 1], "qwen3")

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
    def test_architecture_and_model_type_not_inherited_when_repo_changes(self):
        previous = {
            "session": cli.DEFAULT_SESSION, "repo": "org/old",
            "architecture": "Qwen3ForCausalLM", "model_type": "qwen3",
            "format": "safetensors", "backend": "vllm",
            "model_files": ["a.safetensors"],
        }
        common = ["up", "--format", "safetensors", "--backend", "vllm",
                  "--model-files", "a.safetensors"]
        same = cli.resolve_up_options(cli.build_parser().parse_args(
            common + ["--repo", "org/old"]), previous)
        self.assertEqual(same["architecture"], "Qwen3ForCausalLM")
        self.assertEqual(same["model_type"], "qwen3")
        changed = cli.resolve_up_options(cli.build_parser().parse_args(
            common + ["--repo", "org/new"]), previous)
        self.assertEqual(changed["architecture"], "")
        self.assertEqual(changed["model_type"], "")
        explicit = cli.resolve_up_options(cli.build_parser().parse_args(
            common + ["--repo", "org/new", "--architecture", "LlamaForCausalLM",
                      "--model-type", "llama"]), previous)
        self.assertEqual(explicit["architecture"], "LlamaForCausalLM")
        self.assertEqual(explicit["model_type"], "llama")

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
        remote_token = cli.REMOTE_HF_TOKEN_UPLOAD + "." + "a" * 32
        with mock.patch.object(cli, "load_state", return_value={}), \
                mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(cli, "get_sessions",
                                  return_value={"s": {"hardware": "A100"}}), \
                mock.patch.object(cli, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(cli, "port_in_use", return_value=False), \
                mock.patch.object(cli, "_upload_hf_token",
                                  return_value=remote_token) as upload, \
                mock.patch.object(cli, "run_stream", return_value=(1, "")) as drive, \
                mock.patch.object(cli, "run_remote",
                                  return_value=(0, "", {"ok": True, "removed": True})) as remote:
            with self.assertRaises(cli.ToolError) as caught:
                cli.cmd_up(args)
        self.assertIn("Drive", str(caught.exception))
        upload.assert_called_once()
        drive.assert_called_once()
        remote.assert_called_once()
        self.assertEqual(remote.call_args.args[2],
                         {"action": "cleanup_hf_token", "hf_token_file": remote_token})

    def test_agent_cleanup_action_removes_only_owned_token_file(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        token = tmp / (".colab-t3-hf-token." + "b" * 32)
        token.write_text("hf_x\n", encoding="utf-8")
        foreign = tmp / (".colab-t3-hf-token." + "c" * 32)
        foreign.write_text("hf_foreign\n", encoding="utf-8")
        other = tmp / "keep"
        other.write_text("keep", encoding="utf-8")
        with mock.patch.object(agent, "HF_TOKEN_NAME_RE",
                               re.compile(re.escape(str(token)))):
            self.assertFalse(agent.action_cleanup_hf_token({})["removed"])
            self.assertTrue(token.exists())
            with self.assertRaises(RuntimeError):
                agent.action_cleanup_hf_token({"hf_token_file": str(foreign)})
            self.assertEqual(agent.action_cleanup_hf_token(
                {"hf_token_file": str(token)})["removed"], True)
        self.assertFalse(token.exists())
        self.assertTrue(foreign.exists())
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


class ModelTypeFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = load_agent()

    def _search_model(self, repo, config):
        data = {
            "siblings": [
                {"rfilename": "model.safetensors", "size": 8 * 2**30},
                {"rfilename": "config.json", "size": 1000},
                {"rfilename": "tokenizer.json", "size": 2000},
            ],
            "config": config,
        }
        with mock.patch.object(models, "hf_json", return_value=data), \
                mock.patch.object(models, "hf_file_json", return_value={}):
            return models.search(repo)[0]

    def test_model_type_only_qwen3_and_llama_travel_through_cli_and_agent(self):
        for model_type, repo, expected_parser in (
                ("qwen3", "org/plain", "hermes"),
                ("llama", "org/plain-Llama-3.1", "llama3_json")):
            with self.subTest(model_type=model_type):
                model = self._search_model(repo, {"model_type": model_type})
                self.assertEqual(model.model_type, model_type)
                self.assertEqual(model.backend, "vllm")
                args = cli.build_parser().parse_args(model.args(8192, False))
                self.assertEqual(args.model_type, model_type)
                opts = cli.resolve_up_options(args, {})
                self.assertEqual(opts["model_type"], model_type)
                self.assertEqual(opts["backend"], "vllm")
                state = cli._provisional_state(opts, {})
                self.assertEqual(state["model_type"], model_type)
                self.assertEqual(self.agent.tool_call_parser_for(
                    model.architecture if model.architecture != model_type else "",
                    model.model_type, model.repo), expected_parser)
        self.assertEqual(models._reasoning_profile(
            "org/plain", "plain", "General", "", "qwen3", "vllm"), (False, ""))
        self.assertEqual(models._reasoning_profile(
            "org/plain", "plain", "General", "", "llama", "vllm"), (False, ""))

    def test_qwen35_and_cascade3_excluded_by_metadata_with_opaque_repo(self):
        qwen35 = self._search_model("org/opaque", {"model_type": "qwen3_5"})
        self.assertEqual(qwen35.model_type, "qwen3_5")
        self.assertEqual(qwen35.reasoning_parser, "")
        cascade = self._search_model(
            "org/opaque", {"architectures": ["NemotronHForCausalLM"],
                           "model_type": "nemotron_h"})
        self.assertEqual(cascade.model_type, "nemotron_h")
        self.assertEqual(cascade.reasoning_parser, "")
        for arch, kind in ((qwen35.architecture, "qwen3_5"),
                           ("NemotronHForCausalLM", "nemotron_h")):
            with self.subTest(kind=kind):
                self.assertEqual(self.agent.tool_call_parser_for(arch, kind, "org/opaque"), "")
                self.assertEqual(self.agent.reasoning_parser_for(
                    "vllm", arch, kind, "", "org/opaque"), "")
        self.assertEqual(self.agent.reasoning_parser_for(
            "vllm", "", "qwen3_5", "", "org/Qwen3.5-Thinking"), "")
        self.assertEqual(self.agent.reasoning_parser_for(
            "vllm", "NemotronHForCausalLM", "nemotron_h", "",
            "org/qwen3-thinking"), "")

    def test_expected_config_hash_and_validation_include_model_type(self):
        base = {"format": "safetensors", "backend": "vllm", "repo": "org/model",
                "model_file": "a.safetensors", "model_files": ["a.safetensors"],
                "mmproj_file": "", "alias": "m", "context": 4096, "output": 1024,
                "port": 8090, "llama_tag": "b13489", "architecture": ""}
        self.agent.validate_bootstrap_params(dict(base, model_type="qwen3"))
        with self.assertRaises(RuntimeError):
            self.agent.validate_bootstrap_params(dict(base, model_type="../qwen3"))
        cfg = self.agent.expected_config(dict(base, model_type="qwen3"), 4096)
        without = self.agent.expected_config(base, 4096)
        self.assertEqual(cfg["model_type"], "qwen3")
        self.assertNotIn("model_type", without)  # compatibilidad con estados viejos
        self.assertNotEqual(self.agent.config_hash(cfg), self.agent.config_hash(without))
        cmd = self.agent.serve_command(
            "vllm", "/m", "m", 8090, "k", 4096, architecture="",
            model_type="qwen3", repo="org/plain")
        self.assertIn("--tool-call-parser", cmd)
        self.assertEqual(cmd[cmd.index("--tool-call-parser") + 1], "hermes")

    def test_gemma_profile_never_emits_qwen3_parser_in_model_args(self):
        for repo, config in (
                ("org/Qwen3-Thinking",
                 {"architectures": ["Gemma3ForCausalLM"], "model_type": "gemma3"}),
                ("org/Qwen3.5-Thinking", {"model_type": "qwen3_5"}),
                ("org/qwen3-thinking",
                 {"architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h"})):
            with self.subTest(repo=repo):
                model = self._search_model(repo, config)
                self.assertNotEqual(model.reasoning_parser, "qwen3")
                args = model.args(8192, False)
                self.assertNotIn("qwen3", args)
                if model.backend:
                    parsed = cli.build_parser().parse_args(args)
                    self.assertNotEqual(getattr(parsed, "reasoning_parser", None), "qwen3")


class TokenSecurityFlowTests(unittest.TestCase):
    def test_upload_hf_token_uses_unique_path_and_secures_before_return(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        captured = {}
        def fake_capture(cmd, **kwargs):
            captured["cmd"] = [str(c) for c in cmd]
            local = Path(captured["cmd"][captured["cmd"].index("upload") + 3])
            captured["local"] = local
            captured["content"] = local.read_text(encoding="utf-8")
            captured["env"] = kwargs.get("env") or {}
            return mock.Mock(returncode=0)
        with mock.patch.object(cli, "run_capture", side_effect=fake_capture), \
                mock.patch.object(cli, "_secure_remote_hf_token",
                                  return_value=True) as secure:
            path = cli._upload_hf_token(Path("colab.exe"), "sess", "hf_upload_secret_123")
        self.assertRegex(path, r"^/content/\.colab-t3-hf-token\.[0-9a-f]{32}$")
        self.assertNotEqual(path, cli.REMOTE_HF_TOKEN_FILE)
        self.assertEqual(captured["cmd"][-1], path)
        self.assertEqual(captured["content"], "hf_upload_secret_123\n")
        self.assertNotIn("hf_upload_secret_123", " ".join(captured["cmd"]))
        self.assertNotIn("hf_upload_secret_123", path)
        self.assertNotIn("HF_TOKEN", captured["env"])
        self.assertFalse(captured["local"].exists())
        secure.assert_called_once_with(Path("colab.exe"), "sess", path)

    def test_partial_upload_failure_cleans_only_unique_path(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        for mode in ("rc", "timeout"):
            with self.subTest(mode=mode):
                seen = {}
                def fake_capture(cmd, **kwargs):
                    seen["dest"] = str(cmd[-1])
                    seen["local"] = Path(cmd[cmd.index("upload") + 3])
                    if mode == "timeout":
                        raise __import__("subprocess").TimeoutExpired("colab", 60)
                    return mock.Mock(returncode=1)
                with mock.patch.object(cli, "run_capture", side_effect=fake_capture), \
                        mock.patch.object(cli, "_secure_remote_hf_token",
                                          return_value=True) as secure, \
                        mock.patch.object(cli, "_cleanup_remote_hf_token",
                                          return_value=True) as cleanup:
                    with self.assertRaises(cli.ToolError):
                        cli._upload_hf_token(Path("colab.exe"), "sess", "hf_secret_123")
                self.assertRegex(seen["dest"],
                                 r"^/content/\.colab-t3-hf-token\.[0-9a-f]{32}$")
                self.assertNotEqual(seen["dest"], cli.REMOTE_HF_TOKEN_FILE)
                secure.assert_not_called()
                cleanup.assert_called_once_with(
                    Path("colab.exe"), "sess", seen["dest"])
                self.assertFalse(seen["local"].exists())

    def test_secure_failure_cleans_unique_path_and_blocks_bootstrap(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        seen = {}
        def fake_capture(cmd, **kwargs):
            seen["dest"] = str(cmd[-1])
            return mock.Mock(returncode=0)
        with mock.patch.object(cli, "run_capture", side_effect=fake_capture), \
                mock.patch.object(cli, "_secure_remote_hf_token", return_value=False), \
                mock.patch.object(cli, "_cleanup_remote_hf_token",
                                  return_value=True) as cleanup:
            with self.assertRaises(cli.ToolError) as caught:
                cli._upload_hf_token(Path("colab.exe"), "sess", "hf_secret_123")
        self.assertIn("0600", str(caught.exception))
        cleanup.assert_called_once_with(Path("colab.exe"), "sess", seen["dest"])

    @unittest.skipIf(os.name == "nt", "permisos POSIX")
    def test_action_secure_hf_token_simulates_uploader_umask_and_consume_succeeds(self):
        agent = load_agent()
        self.addCleanup(agent.set_hf_download_token, "")
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = tmp / (".colab-t3-hf-token." + "d" * 32)
        old_umask = os.umask(0o022)
        try:
            path.write_text("hf_file_secret\n", encoding="utf-8")
        finally:
            os.umask(old_umask)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o644)
        with mock.patch.object(agent, "HF_TOKEN_NAME_RE",
                               re.compile(re.escape(str(path)))):
            self.assertTrue(agent.action_secure_hf_token(
                {"hf_token_file": str(path)})["secured"])
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            with mock.patch.dict(os.environ, {
                    "HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""}):
                self.assertEqual(agent._consume_hf_token_file(path), "hf_file_secret")
        self.assertFalse(path.exists())

    def test_action_secure_rejects_fixed_or_foreign_paths(self):
        agent = load_agent()
        for bad in (str(agent.HF_TOKEN_FILE), "/content/other",
                    "/content/.colab-t3-hf-token.XYZ"):
            with self.subTest(path=bad), self.assertRaises(RuntimeError):
                agent.action_secure_hf_token({"hf_token_file": bad})

    def test_partial_upload_failure_warns_if_cleanup_unconfirmed(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        for cleanup_side_effect, expected in (
                (mock.Mock(return_value=False), "No se pudo confirmar el borrado"),
                (mock.Mock(side_effect=RuntimeError("boom")),
                 "No se pudo borrar el token HF temporal")):
            with self.subTest(expected=expected):
                out = io.StringIO()
                with mock.patch.object(cli, "run_capture",
                                       return_value=mock.Mock(returncode=1)), \
                        mock.patch.object(cli, "_cleanup_remote_hf_token",
                                          side_effect=cleanup_side_effect), \
                        contextlib.redirect_stdout(out):
                    with self.assertRaises(cli.ToolError):
                        cli._upload_hf_token(Path("colab.exe"), "sess", "hf_secret_123")
                self.assertIn(expected, out.getvalue())

    def test_secure_and_cleanup_actions_run_under_action_lock(self):
        agent = load_agent()
        events = []
        @contextlib.contextmanager
        def fake_lock():
            events.append("enter")
            yield
            events.append("exit")
        for action, func in (("secure_hf_token", "action_secure_hf_token"),
                             ("cleanup_hf_token", "action_cleanup_hf_token")):
            with self.subTest(action=action):
                events.clear()
                agent.PARAMS = {"action": action}
                with mock.patch.object(agent, "action_lock", side_effect=fake_lock) as lock, \
                        mock.patch.object(agent, func,
                                          return_value={"action": action, "ok": True}) as fn, \
                        contextlib.redirect_stdout(io.StringIO()):
                    agent.main()
                self.assertEqual(lock.call_count, 1)
                self.assertEqual(events, ["enter", "exit"])
                fn.assert_called_once()
        self.addCleanup(lambda: agent.__dict__.pop("PARAMS", None))


class UpStateTests(unittest.TestCase):
    def _run_up(self, smoke_side_effect, bootstrap_extra=None, args_extra=(),
                failure=None, parse_args=None):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        bootstrap = {"ok": True, "reused": False, "gpu_name": "NVIDIA A100",
                     "vram_gib": 40.0, "driver": "1", "context": 8192, "output": 4096,
                     "alias": cli.DEFAULT_ALIAS, "served_model_id": cli.DEFAULT_ALIAS,
                     "port": 8090, "api_key": "k", "instance_id": "i", "config_hash": "h"}
        bootstrap.update(bootstrap_extra or {})
        args = (parse_args if parse_args is not None else cli.build_parser().parse_args([
            "up", "--session", "s", "--no-configure", "--tunnel", "ssh", *args_extra]))
        self.remote_calls = []
        def fake_remote(_agent, _session, params, *a, **k):
            self.remote_calls.append(dict(params))
            result = dict(bootstrap)
            if params.get("alias"):
                result["alias"] = params["alias"]
                result["served_model_id"] = params["alias"]
            return (0, "", result)
        patches = [
            mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab.exe")),
            mock.patch.object(cli, "get_sessions", return_value={
                "s": {"hardware": "A100"}, cli.DEFAULT_SESSION: {"hardware": "A100"}}),
            mock.patch.object(cli, "ensure_ssh_identity", return_value=Path("key")),
            mock.patch.object(cli, "port_in_use", return_value=False),
            mock.patch.object(cli, "run_remote", side_effect=fake_remote),
            mock.patch.object(cli, "open_ssh_tunnel",
                              return_value=("http://127.0.0.1:18080/v1", 123)),
            mock.patch.object(cli, "check_endpoint",
                              return_value={"ok": True, "health_status": 200,
                                            "models_status": 200,
                                            "models": [cli.DEFAULT_ALIAS], "detail": ""}),
            mock.patch.object(cli, "smoke_chat", side_effect=smoke_side_effect),
            mock.patch.object(cli, "test_tools", return_value=True),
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


    def _run_model_args(self, model, context=8192, extra_args=()):
        cfg = Path(self.enterContext(tempfile.TemporaryDirectory())) / "opencode.jsonc"
        cfg.write_text("{}", encoding="utf-8")
        args = cli.build_parser().parse_args(
            model.args(context, False)
            + ["--opencode-config", str(cfg), "--no-configure", *extra_args])
        state = self._run_up(lambda *a, **_k: (True, "0.2s"), parse_args=args)
        return state, self.remote_calls[0]

    def test_nemochonk_full_flow_model_args_resolve_validate(self):
        model = next(m for m in models.catalog("Q4_K_M")
                     if m.format == "safetensors")
        state, params = self._run_model_args(model, context=524288)
        self.assertEqual(params["backend"], "vllm-mistral-fork")
        self.assertEqual(params["architecture"], "Mistral5NemoChonk")
        self.assertEqual(params["reasoning_parser"], "mistral")
        self.assertEqual(state["architecture"], "Mistral5NemoChonk")
        agent = load_agent()
        agent.validate_bootstrap_params(dict(params))
        self.assertEqual(agent.reasoning_parser_for(
            "vllm-mistral-fork", "Mistral5NemoChonk", "", "mistral",
            params["repo"]), "mistral")

    def test_mistral_native_external_full_flow_model_args_resolve_validate(self):
        data = {"siblings": [
            {"rfilename": "consolidated-00001-of-00001.safetensors",
             "size": 10 * 2**30},
            {"rfilename": "params.json", "size": 3908},
            {"rfilename": "tekken.json", "size": 33528416},
        ]}
        with mock.patch.object(models, "hf_json", return_value=data):
            model = models.search("mistralai/otro-nativo")[0]
        self.assertEqual(model.architecture, "MistralNative")
        state, params = self._run_model_args(model)
        self.assertEqual(params["backend"], "vllm-mistral-fork")
        self.assertEqual(params["architecture"], "MistralNative")
        self.assertEqual(params["reasoning_parser"], "mistral")
        self.assertEqual(state["architecture"], "MistralNative")
        agent = load_agent()
        agent.validate_bootstrap_params(dict(params))

    def test_qwen35_and_cascade_repo_override_full_flow(self):
        agent = load_agent()
        for repo in ("org/Qwen3.5-Thinking", "org/cascade-3-qwen3-thinking"):
            with self.subTest(repo=repo):
                data = {
                    "siblings": [
                        {"rfilename": "model.safetensors", "size": 8 * 2**30},
                        {"rfilename": "config.json", "size": 1000},
                        {"rfilename": "tokenizer.json", "size": 2000},
                    ],
                    "config": {"architectures": ["Qwen3ForCausalLM"],
                               "model_type": "qwen3"},
                }
                with mock.patch.object(models, "hf_json", return_value=data), \
                        mock.patch.object(models, "hf_file_json", return_value={}):
                    model = models.search(repo)[0]
                self.assertTrue(model.reasoning)
                self.assertEqual(model.reasoning_parser, "")
                state, params = self._run_model_args(model)
                self.assertEqual(params["architecture"], "Qwen3ForCausalLM")
                self.assertEqual(params["model_type"], "qwen3")
                self.assertEqual(params["reasoning_parser"], "")
                agent.validate_bootstrap_params(dict(params))

    def test_model_type_only_safetensors_reaches_params_state_and_expected_config(self):
        data = {
            "siblings": [
                {"rfilename": "model.safetensors", "size": 8 * 2**30},
                {"rfilename": "config.json", "size": 1000},
                {"rfilename": "tokenizer.json", "size": 2000},
            ],
            "config": {"model_type": "qwen3"},
        }
        with mock.patch.object(models, "hf_json", return_value=data), \
                mock.patch.object(models, "hf_file_json", return_value={}):
            model = models.search("org/plain")[0]
        cfg = Path(self.enterContext(tempfile.TemporaryDirectory())) / "opencode.jsonc"
        cfg.write_text("{}", encoding="utf-8")
        args = cli.build_parser().parse_args(
            model.args(8192, False) + ["--opencode-config", str(cfg), "--no-configure"])
        state = self._run_up(lambda *a, **_k: (True, "0.2s"), parse_args=args)
        params = self.remote_calls[0]
        self.assertEqual(params["model_type"], "qwen3")
        self.assertEqual(state["model_type"], "qwen3")
        agent = load_agent()
        agent.validate_bootstrap_params(dict(params))
        cfg = agent.expected_config(dict(params), 4096)
        self.assertEqual(cfg["model_type"], "qwen3")
        cmd = agent.serve_command(
            "vllm", "/m", "m", 8090, "k", 4096,
            architecture=cfg.get("architecture", ""),
            model_type=cfg["model_type"], repo=params["repo"])
        self.assertEqual(cmd[cmd.index("--tool-call-parser") + 1], "hermes")


if __name__ == "__main__":
    unittest.main()
