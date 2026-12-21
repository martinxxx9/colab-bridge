import contextlib
import importlib.util
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import backends
import colab_t3 as cli
import models

ROOT = Path(__file__).resolve().parent.parent


def load_agent():
    spec = importlib.util.spec_from_file_location("remote_agent_kv", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_gguf_model(**extra):
    base = dict(
        name="Test MoE",
        repo="org/Test-MoE-GGUF",
        file="test-moe-Q4_K_M.gguf",
        category="General",
        size=30.0,
        kv=128,
        limit=131072,
        quant="Q4_K_M",
        format="gguf",
        backend="llamacpp",
        requires_offload=False,
    )
    base.update(extra)
    return models.Model(**base)


def make_st_model(**extra):
    base = dict(
        name="Test ST",
        repo="org/Test-ST",
        file="model-00001-of-00002.safetensors",
        category="General",
        size=20.0,
        kv=128,
        limit=131072,
        format="safetensors",
        backend="vllm",
        architecture="Qwen3ForCausalLM",
        files=("model-00001-of-00002.safetensors", "config.json"),
    )
    base.update(extra)
    return models.Model(**base)


class KvCacheMemoryTests(unittest.TestCase):
    def setUp(self):
        self.agent = load_agent()

    def test_constants_parity(self):
        self.assertEqual(self.agent.KV_CACHE_FACTORS, backends.KV_CACHE_FACTORS)
        for key in ("auto", "f16", "q8_0", "fp8", "q4_0"):
            self.assertIn(key, backends.KV_CACHE_FACTORS)

    def test_backends_estimate_memory_scales_kv(self):
        ctx = 65536
        kv_kib = 128
        size = 20.0
        f16 = backends.estimate_memory_gib(size, kv_kib, ctx, "llamacpp", kv_cache="f16")
        auto = backends.estimate_memory_gib(size, kv_kib, ctx, "llamacpp", kv_cache="auto")
        q8 = backends.estimate_memory_gib(size, kv_kib, ctx, "llamacpp", kv_cache="q8_0")
        q4 = backends.estimate_memory_gib(size, kv_kib, ctx, "llamacpp", kv_cache="q4_0")
        fp8 = backends.estimate_memory_gib(size, kv_kib, ctx, "vllm", kv_cache="fp8")
        vllm_f16 = backends.estimate_memory_gib(size, kv_kib, ctx, "vllm", kv_cache="f16")
        self.assertAlmostEqual(f16, auto)
        self.assertLess(q4, q8)
        self.assertLess(q8, f16)
        self.assertLess(fp8, vllm_f16)
        raw_kv_gib = ctx * kv_kib / 1048576
        self.assertAlmostEqual(f16 - q8, raw_kv_gib * (1.0 - backends.KV_CACHE_FACTORS["q8_0"]), places=4)
        self.assertAlmostEqual(f16 - q4, raw_kv_gib * (1.0 - backends.KV_CACHE_FACTORS["q4_0"]), places=4)

    def test_models_memory_and_context_scale_with_kv_cache(self):
        gguf = make_gguf_model(size=10.0, kv=256, limit=131072)
        self.assertLess(gguf.memory(32768, kv_cache="q4_0"), gguf.memory(32768, kv_cache="q8_0"))
        self.assertLess(gguf.memory(32768, kv_cache="q8_0"), gguf.memory(32768, kv_cache="f16"))
        self.assertGreaterEqual(gguf.context(20.0, kv_cache="q4_0"), gguf.context(20.0, kv_cache="f16"))
        st = make_st_model(size=10.0, kv=256, limit=131072)
        self.assertLess(st.memory(32768, kv_cache="fp8"), st.memory(32768, kv_cache="f16"))

    def test_agent_estimate_for_params_scales_with_kv_cache(self):
        base = {"size_gib": 16.0, "kv_kib": 128, "backend": "llamacpp", "kv_known": True}
        f16 = self.agent._estimate_for_params(dict(base, kv_cache="f16"), 65536)
        q8 = self.agent._estimate_for_params(dict(base, kv_cache="q8_0"), 65536)
        q4 = self.agent._estimate_for_params(dict(base, kv_cache="q4_0"), 65536)
        self.assertLess(q4, q8)
        self.assertLess(q8, f16)


class ModelArgsAndOffloadTests(unittest.TestCase):
    def test_model_args_kv_cache_and_cpu_offload(self):
        gguf = make_gguf_model(requires_offload=False)
        default_args = gguf.args(8192, False)
        self.assertNotIn("--kv-cache", default_args)
        self.assertNotIn("--cpu-offload", default_args)

        q8_args = gguf.args(8192, False, kv_cache="q8_0")
        self.assertEqual(q8_args[q8_args.index("--kv-cache") + 1], "q8_0")
        self.assertNotIn("--cpu-offload", q8_args)

        q4_args = gguf.args(8192, False, kv_cache="q4_0")
        self.assertEqual(q4_args[q4_args.index("--kv-cache") + 1], "q4_0")

        # fp8 does not apply to GGUF
        self.assertNotIn("--kv-cache", gguf.args(8192, False, kv_cache="fp8"))

        offload_model = make_gguf_model(requires_offload=True, size=75.0)
        offload_args = offload_model.args(4096, False, kv_cache="q8_0")
        self.assertIn("--cpu-offload", offload_args)
        self.assertEqual(offload_args[offload_args.index("--kv-cache") + 1], "q8_0")

        st = make_st_model()
        self.assertNotIn("--kv-cache", st.args(8192, False))
        self.assertNotIn("--kv-cache", st.args(8192, False, kv_cache="q8_0"))
        fp8_args = st.args(8192, False, kv_cache="fp8")
        self.assertEqual(fp8_args[fp8_args.index("--kv-cache") + 1], "fp8")

    def test_requires_offload_compatibility_and_context(self):
        moe = make_gguf_model(size=75.0, kv=96, requires_offload=True)
        # Without RAM -> stays incompatible / context 0
        self.assertEqual(moe.compatibility("NVIDIA A100", 40.0, "8.0"), ("incompatible", "requires-offload"))
        self.assertEqual(moe.context(40.0), 0)
        # Insufficient RAM -> still incompatible
        self.assertEqual(moe.compatibility("NVIDIA A100", 40.0, "8.0", ram_gib=16.0),
                         ("incompatible", "requires-offload"))
        self.assertEqual(moe.context(40.0, ram_gib=16.0), 0)
        # Sufficient RAM (40*0.92 + 120*0.75 = 36.8 + 90 = 126.8 GiB > ~85 GiB) -> limited/cpu-offload
        self.assertEqual(moe.compatibility("NVIDIA A100", 40.0, "8.0", ram_gib=120.0),
                         ("limited", "cpu-offload"))
        self.assertGreaterEqual(moe.context(40.0, ram_gib=120.0), 4096)


class AgentCommandsTests(unittest.TestCase):
    def setUp(self):
        self.agent = load_agent()

    def test_gguf_command_kv_cache_and_n_cpu_moe(self):
        default_cmd = self.agent.gguf_command(
            "llama-server", ["/m.gguf"], None, 8192, 8090, "k", "m")
        self.assertNotIn("-ctk", default_cmd)
        self.assertNotIn("-ctv", default_cmd)
        self.assertNotIn("-fa", default_cmd)
        self.assertNotIn("--n-cpu-moe", default_cmd)

        q8_cmd = self.agent.gguf_command(
            "llama-server", ["/m.gguf"], None, 8192, 8090, "k", "m",
            kv_cache="q8_0", cpu_offload=True, n_cpu_moe=12)
        self.assertEqual(q8_cmd[q8_cmd.index("-ctk") + 1], "q8_0")
        self.assertEqual(q8_cmd[q8_cmd.index("-ctv") + 1], "q8_0")
        self.assertEqual(q8_cmd[q8_cmd.index("-fa") + 1], "on")
        self.assertEqual(q8_cmd[q8_cmd.index("-ngl") + 1], "99")
        self.assertEqual(q8_cmd[q8_cmd.index("--n-cpu-moe") + 1], "12")

        q4_cmd = self.agent.gguf_command(
            "llama-server", ["/m.gguf"], None, 8192, 8090, "k", "m", kv_cache="q4_0")
        self.assertEqual(q4_cmd[q4_cmd.index("-ctk") + 1], "q4_0")
        self.assertEqual(q4_cmd[q4_cmd.index("-ctv") + 1], "q4_0")
        self.assertEqual(q4_cmd[q4_cmd.index("-fa") + 1], "on")

    def test_serve_command_fp8_respects_compute_capability(self):
        # backends.serve_command
        b_cmd = backends.serve_command(
            "vllm", model="/m", alias="a", port=8090, api_key="k", context=8192, kv_cache="fp8")
        self.assertEqual(b_cmd[b_cmd.index("--kv-cache-dtype") + 1], "fp8")
        b_default = backends.serve_command(
            "vllm", model="/m", alias="a", port=8090, api_key="k", context=8192)
        self.assertNotIn("--kv-cache-dtype", b_default)

        # agent.serve_command on CC >= 8.9 (L4, H100)
        for cc in ("8.9", (9, 0), "10.0"):
            cmd = self.agent.serve_command(
                "vllm", "/m", "a", 8090, "k", 8192, kv_cache="fp8", compute_capability=cc)
            self.assertEqual(cmd[cmd.index("--kv-cache-dtype") + 1], "fp8", str(cc))

        # agent.serve_command on CC < 8.9 (A100, T4) logs notice and skips fp8
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd = self.agent.serve_command(
                "vllm", "/m", "a", 8090, "k", 8192, kv_cache="fp8", compute_capability="8.0")
        self.assertNotIn("--kv-cache-dtype", cmd)
        self.assertIn("fp8", buf.getvalue().lower())

        cmd_t4 = self.agent.serve_command(
            "vllm", "/m", "a", 8090, "k", 8192, kv_cache="fp8", compute_capability=(7, 5))
        self.assertNotIn("--kv-cache-dtype", cmd_t4)

    def test_expected_config_and_validation(self):
        base = {"repo": "o/m", "alias": "m", "model_file": "f.gguf",
                "mmproj_file": "", "port": 8090, "api_key": "k"}
        default_cfg = self.agent.expected_config(base, 8192)
        self.assertNotIn("kv_cache", default_cfg)
        self.assertNotIn("cpu_offload", default_cfg)

        auto_cfg = self.agent.expected_config(dict(base, kv_cache="auto", cpu_offload=False), 8192)
        self.assertNotIn("kv_cache", auto_cfg)
        self.assertNotIn("cpu_offload", auto_cfg)

        f16_cfg = self.agent.expected_config(dict(base, kv_cache="f16"), 8192)
        self.assertNotIn("kv_cache", f16_cfg)

        custom_cfg = self.agent.expected_config(dict(base, kv_cache="q8_0", cpu_offload=True), 8192)
        self.assertEqual(custom_cfg["kv_cache"], "q8_0")
        self.assertIs(custom_cfg["cpu_offload"], True)

        valid = dict(base, kv_cache="q4_0", cpu_offload=True)
        self.agent.validate_bootstrap_params(valid)
        with self.assertRaises(RuntimeError):
            self.agent.validate_bootstrap_params(dict(base, kv_cache="int2"))
        with self.assertRaises(RuntimeError):
            self.agent.validate_bootstrap_params(dict(base, cpu_offload="yes"))

    def test_estimate_n_cpu_moe_and_available_ram(self):
        self.assertEqual(self.agent.estimate_n_cpu_moe(30.0, 40.0, 30.0), 0)
        layers = self.agent.estimate_n_cpu_moe(80.0, 40.0, 75.0, block_count=48)
        self.assertGreaterEqual(layers, 1)
        self.assertLessEqual(layers, 48)
        with patch.object(Path, "read_text", return_value="MemTotal: 104857600 kB\nMemAvailable: 52428800 kB\n"):
            self.assertAlmostEqual(self.agent.available_ram_gib(), 50.0, places=2)


class CliParsingTests(unittest.TestCase):
    def test_up_parser_accepts_kv_cache_and_cpu_offload(self):
        parser = cli.build_parser()
        default_args = parser.parse_args(["up"])
        self.assertEqual(default_args.kv_cache, "auto")
        self.assertFalse(default_args.cpu_offload)
        args = parser.parse_args(["up", "--kv-cache", "q8_0", "--cpu-offload"])
        self.assertEqual(args.kv_cache, "q8_0")
        self.assertTrue(args.cpu_offload)


if __name__ == "__main__":
    unittest.main()
