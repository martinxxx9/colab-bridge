import contextlib
import importlib.util
import io
import json
import tempfile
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
        # Siempre explicito: lo que falta se hereda del `up` anterior.
        self.assertEqual(default_args[default_args.index("--kv-cache") + 1], "f16")
        self.assertIn("--no-cpu-offload", default_args)
        self.assertNotIn("--cpu-offload", default_args)

        q8_args = gguf.args(8192, False, kv_cache="q8_0")
        self.assertEqual(q8_args[q8_args.index("--kv-cache") + 1], "q8_0")
        self.assertNotIn("--cpu-offload", q8_args)

        q4_args = gguf.args(8192, False, kv_cache="q4_0")
        self.assertEqual(q4_args[q4_args.index("--kv-cache") + 1], "q4_0")

        # fp8 does not apply to GGUF
        fallback = gguf.args(8192, False, kv_cache="fp8")
        self.assertEqual(fallback[fallback.index("--kv-cache") + 1], "auto")

        offload_model = make_gguf_model(requires_offload=True, size=75.0)
        offload_args = offload_model.args(4096, False, kv_cache="q8_0")
        self.assertIn("--cpu-offload", offload_args)
        self.assertEqual(offload_args[offload_args.index("--kv-cache") + 1], "q8_0")

        st = make_st_model()
        for kv in ("f16", "q8_0"):
            st_args = st.args(8192, False, kv_cache=kv)
            self.assertEqual(st_args[st_args.index("--kv-cache") + 1], "auto")
            self.assertIn("--no-cpu-offload", st_args)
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


class BootstrapKvCacheTests(unittest.TestCase):
    """El contexto se calcula con la KV cache que lleva el comando lanzado."""

    A100 = ("NVIDIA A100-SXM4-40GB", 40960, "8.0")
    T4 = ("Tesla T4", 15360, "7.5")
    L4 = ("NVIDIA L4", 23034, "8.9")

    def launch(self, gpu, fmt, size, kv_cache):
        agent = load_agent()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name)
        name, vram, cc = gpu
        params = {"repo": "org/m", "alias": "m", "port": 8090, "format": fmt,
                  "mmproj_file": "", "size_gib": size, "kv_kib": 128, "kv_known": True,
                  "context": 0, "context_limit": 131072, "kv_cache": kv_cache}
        if fmt == "safetensors":
            params.update(backend="vllm", architecture="Qwen3ForCausalLM",
                          model_file="model.safetensors",
                          model_files=["model.safetensors", "config.json"])
        else:
            params.update(backend="llamacpp", model_file="m.gguf")
        stubs = {
            "WORK": work, "MODELS": work / "models", "STATE_PATH": work / "server.json",
            "SERVER_LOG": work / "server.log",
            "detect_gpu": lambda: {"name": name, "vram_mib": vram, "vram_free_mib": vram,
                                   "driver": "1", "compute_capability": cc},
            "vm_resources": dict,
            "check_backend_env": lambda *a: None,
            "port_in_use": lambda *a: False,
            "_check_model_disk_space": lambda *a: False,
            "stop_orphan_cloudflared": lambda *a: None,
            "find_other_bridge_server_pids": lambda *a: [],
            "ensure_vllm": lambda *a: None,
            "ensure_safetensors": lambda *a, **k: work,
            "engine_env": dict,
            "ensure_llama": lambda *a: ("llama-server", work, {}),
            "ensure_model": lambda *a: work / "m.gguf",
            "apply_gguf_limit": lambda p, context, output, cfg, **k: (context, output, cfg),
            "_api_key_file": lambda: work / ".api-key",
            "write_api_key_file": lambda *a: None,
        }
        buf = io.StringIO()
        with contextlib.ExitStack() as stack:
            for key, value in stubs.items():
                stack.enter_context(patch.object(agent, key, value))
            popen = stack.enter_context(
                patch.object(agent.subprocess, "Popen", side_effect=InterruptedError))
            stack.enter_context(contextlib.redirect_stdout(buf))
            with self.assertRaises(InterruptedError):
                agent.action_bootstrap(params)
        cmd = popen.call_args.args[0]
        flag = "--max-model-len" if fmt == "safetensors" else "-c"
        return cmd, int(cmd[cmd.index(flag) + 1]), buf.getvalue()

    def assert_f16_fits(self, gpu, fmt, size, kv_cache, expected):
        cmd, context, output = self.launch(gpu, fmt, size, kv_cache)
        self.assertNotIn("--kv-cache-dtype", cmd)
        self.assertNotIn("-ctk", cmd)
        needed = backends.estimate_memory_gib(
            size, 128, context, "vllm" if fmt == "safetensors" else "llamacpp")
        self.assertLessEqual(needed, gpu[1] / 1024 * backends.MEMORY_UTILIZATION,
                             f"contexto {context} en F16")
        self.assertEqual(context, expected)
        self.assertIn(f"Aviso: KV cache {kv_cache}", output)

    def test_unsupported_kv_cache_is_estimated_as_f16(self):
        for gpu, fmt, size, kv_cache, expected in (
                (self.A100, "safetensors", 20.0, "fp8", 65536),
                (self.T4, "safetensors", 6.0, "fp8", 32768),
                (("GPU rara", 40960, ""), "safetensors", 20.0, "fp8", 65536),
                (self.L4, "safetensors", 10.0, "q8_0", 32768),
                (self.A100, "safetensors", 20.0, "q4_0", 65536),
                (self.A100, "gguf", 20.0, "fp8", 65536)):
            with self.subTest(gpu=gpu[0], fmt=fmt, kv_cache=kv_cache):
                self.assert_f16_fits(gpu, fmt, size, kv_cache, expected)

    def test_supported_kv_cache_keeps_flag_and_larger_context(self):
        cmd, context, output = self.launch(self.L4, "safetensors", 10.0, "fp8")
        self.assertEqual(cmd[cmd.index("--kv-cache-dtype") + 1], "fp8")
        self.assertEqual(context, 65536)
        self.assertNotIn("Aviso: KV cache", output)
        cmd, context, output = self.launch(self.A100, "gguf", 20.0, "q8_0")
        self.assertEqual(cmd[cmd.index("-ctk") + 1], "q8_0")
        self.assertEqual(context, 131072)
        self.assertNotIn("Aviso: KV cache", output)


class HotSwapOffloadTests(unittest.TestCase):
    """--n-cpu-moe se calcula con la VRAM libre tras parar el servidor anterior."""

    def _bootstrap(self, ram_gib, second_measure):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.WORK, agent.MODELS = tmp, tmp / "models"
        agent.STATE_PATH, agent.API_KEY_FILE = tmp / "server.json", tmp / ".api-key"
        agent.STATE_PATH.write_text(json.dumps(
            {"pid": 4321, "config": {"port": 8090, "alias": "old", "backend": "vllm"}}),
            encoding="utf-8")
        flash = next(m for m in models.catalog("Q4_K_M")
                     if m.repo == "ggml-org/Qwen3.8-Flash-Next-GGUF")
        params = {"repo": flash.repo, "alias": "flash", "model_file": flash.file,
                  "mmproj_file": "", "port": 8090, "api_key": "k", "llama_tag": "b13335",
                  "context": 0, "output": 16384, "size_gib": flash.size, "kv_kib": flash.kv,
                  "context_limit": flash.limit, "cpu_offload": True}
        stopped = []

        def detect(*_args, **_kwargs):
            if stopped and isinstance(second_measure, Exception):
                raise second_measure
            free = second_measure if stopped else 6.4  # vLLM ocupa el 92 %
            return {"name": "NVIDIA H100 80GB HBM3", "vram_mib": int(79.6 * 1024),
                    "vram_free_mib": int(free * 1024), "driver": "1",
                    "compute_capability": "9.0"}

        class Launch(Exception):
            pass

        with patch.object(agent, "detect_gpu", side_effect=detect), \
                patch.object(agent, "available_ram_gib", return_value=ram_gib), \
                patch.object(agent, "pid_alive", return_value=True), \
                patch.object(agent, "pid_matches", return_value=True), \
                patch.object(agent, "port_in_use", return_value=False), \
                patch.object(agent, "_check_model_disk_space", return_value=False), \
                patch.object(agent, "stop_orphan_cloudflared"), \
                patch.object(agent, "stop_server", side_effect=stopped.append), \
                patch.object(agent, "find_other_bridge_server_pids", return_value=[]), \
                patch.object(agent, "ensure_llama", return_value=(tmp / "llama-server", tmp, {})), \
                patch.object(agent, "ensure_model", return_value=tmp / "m.gguf"), \
                patch.object(agent, "apply_gguf_limit",
                             side_effect=lambda _p, ctx, out, cfg, **_k: (ctx, out, cfg)), \
                patch.object(agent, "gguf_command", side_effect=Launch) as command, \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(Launch):
                agent.action_bootstrap(params)
        self.assertEqual(len(stopped), 1)
        return command.call_args.kwargs["n_cpu_moe"]

    def test_uses_vram_freed_by_previous_server(self):
        self.assertEqual(self._bootstrap(160.0, 79.1), 26)

    def test_no_false_ram_error_after_stopping_previous_server(self):
        self.assertEqual(self._bootstrap(78.0, 79.1), 26)

    def test_failed_measure_falls_back_to_total_vram(self):
        self.assertEqual(self._bootstrap(78.0, RuntimeError("nvidia-smi")), 26)

    def test_memory_still_in_use_is_respected(self):
        self.assertEqual(self._bootstrap(160.0, 34.6), 48)
        # 0 MiB libres es una medida valida, no un dato ausente.
        self.assertEqual(self._bootstrap(160.0, 0), 48)


class CliParsingTests(unittest.TestCase):
    def test_up_parser_accepts_kv_cache_and_cpu_offload(self):
        parser = cli.build_parser()
        default_args = parser.parse_args(["up"])
        self.assertIsNone(default_args.kv_cache)
        self.assertIsNone(default_args.cpu_offload)
        opts = cli.resolve_up_options(default_args, {})
        self.assertEqual(opts["kv_cache"], "auto")
        self.assertFalse(opts["cpu_offload"])
        args = parser.parse_args(["up", "--kv-cache", "q8_0", "--cpu-offload"])
        self.assertEqual(args.kv_cache, "q8_0")
        self.assertTrue(args.cpu_offload)


if __name__ == "__main__":
    unittest.main()
