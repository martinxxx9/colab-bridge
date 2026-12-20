"""Pruebas offline de la parte 4 de la auditoria 1.5.5 (estimaciones, cotas y limpieza)."""
import contextlib
import io
import importlib.util
import os
import sys
import tempfile
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

import backends
import bridge
import colab_t3 as cli
import models

ROOT = Path(__file__).resolve().parent.parent


def load_agent():
    spec = importlib.util.spec_from_file_location(
        "remote_agent_p4", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EstimatesAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = load_agent()

    def test_unknown_cli_kv_uses_conservative_512_and_marks_unknown(self):
        args = cli.build_parser().parse_args([
            "up", "--repo", "org/desconocido-GGUF", "--model-file", "x-Q4_K_M.gguf",
            "--size-gib", "30", "--no-mmproj"])
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["kv_kib"], models.UNKNOWN_KV_KIB)
        self.assertFalse(opts["kv_known"])
        state = cli._provisional_state(opts, {})
        self.assertFalse(state["kv_known"])
        # Un --kv-kib invalido tampoco se convierte en 128 "conocido".
        bad = cli.build_parser().parse_args([
            "up", "--repo", "org/desconocido-GGUF", "--model-file", "x-Q4_K_M.gguf",
            "--size-gib", "30", "--kv-kib", "0", "--no-mmproj"])
        bad_opts = cli.resolve_up_options(bad, {})
        self.assertEqual(bad_opts["kv_kib"], models.UNKNOWN_KV_KIB)
        self.assertFalse(bad_opts["kv_known"])

    def test_remote_unknown_kv_is_never_below_512(self):
        self.assertEqual(self.agent._known_kv_kib({"kv_kib": 128, "kv_known": False}), 512)
        self.assertEqual(self.agent._known_kv_kib({"kv_kib": 0}), 512)
        self.assertEqual(self.agent._known_kv_kib({"kv_kib": 128}), 128)

    def test_compatibility_and_context_share_092_budget(self):
        # Cabe al 100 % de 20 GiB, pero no con el presupuesto real 0.92.
        tight = models.Model("T", "org/t.gguf", "t.gguf", "General", 16.0, 64, 131072)
        self.assertGreater(tight.memory(4096), 20 * models.MEMORY_UTILIZATION)
        self.assertLess(tight.memory(4096), 20)
        state, reason = tight.compatibility("NVIDIA A100", 20, "8.0", context=4096)
        self.assertEqual((state, reason), ("incompatible", "vram"))
        self.assertEqual(tight.context(20), 0)
        # Si compatibility dice compatible, context() ofrece al menos 4096.
        roomy = models.Model("R", "org/r.gguf", "r.gguf", "General", 10.0, 64, 131072)
        state, _ = roomy.compatibility("NVIDIA A100", 20, "8.0", context=4096)
        self.assertEqual(state, "compatible")
        self.assertGreaterEqual(roomy.context(20), 4096)

    def test_models_compatibility_vision_uses_092_budget(self):
        vision = models.Model("V", "org/v.gguf", "v.gguf", "General", 15.0, 64,
                              131072, "mmproj.gguf", projection_gib=2.0)
        self.assertGreater(vision.memory(4096, True), 20 * models.MEMORY_UTILIZATION)
        state, reason = vision.compatibility("NVIDIA A100", 20, "8.0",
                                             context=4096, vision=True)
        self.assertIn(state, ("limited", "incompatible"))
        self.assertNotEqual((state, reason), ("compatible", ""))
        # Sin vision la vision se puede omitir; la UI pasa el checkbox real.
        self.assertEqual(vision.compatibility("NVIDIA A100", 20, "8.0", 4096),
                         ("compatible", ""))

    def test_compatibility_returns_tuple_without_vram_or_size(self):
        self.assertEqual(backends.compatibility("llamacpp", "NVIDIA A100", 0),
                         ("compatible", ""))
        self.assertEqual(backends.compatibility("llamacpp", "NVIDIA A100", 0, size_gib=10),
                         ("compatible", ""))
        self.assertEqual(backends.compatibility("llamacpp", "NVIDIA A100", 20,
                                                size_gib=0), ("compatible", ""))
        plain = models.Model("P", "org/p.gguf", "p.gguf", "General", 10.0, 64, 131072)
        self.assertEqual(plain.compatibility("NVIDIA A100", 0, "8.0", 4096),
                         ("compatible", ""))

    def test_compatibility_matches_context_for_sliding_kv(self):
        sliding = models.Model("S", "org/s.safetensors", "s.safetensors", "General",
                               15.0, 9, 32768, format="safetensors", backend="vllm",
                               kv_full=0, kv_sliding=288, kv_window=4096)
        self.assertGreater(sliding.memory(4096), 20 * models.MEMORY_UTILIZATION)
        self.assertEqual(sliding.context(20, False, 4096), 0)
        state, reason = sliding.compatibility("NVIDIA A100", 20, "8.0", 4096)
        self.assertEqual((state, reason), ("incompatible", "vram"))

    def test_legacy_state_without_kv_known_is_migrated_to_unknown(self):
        args = cli.build_parser().parse_args([
            "up", "--repo", "org/ext-GGUF", "--model-file", "ext.gguf", "--no-mmproj"])
        legacy = {"session": cli.DEFAULT_SESSION, "repo": "org/ext-GGUF", "kv_kib": 128}
        opts = cli.resolve_up_options(args, legacy)
        self.assertEqual(opts["kv_kib"], models.UNKNOWN_KV_KIB)
        self.assertFalse(opts["kv_known"])
        invalid = dict(legacy, kv_kib=-5, kv_known=True)
        bad_opts = cli.resolve_up_options(args, invalid)
        self.assertEqual(bad_opts["kv_kib"], models.UNKNOWN_KV_KIB)
        self.assertFalse(bad_opts["kv_known"])
        known = dict(legacy, kv_kib=999, kv_known=True)
        known_opts = cli.resolve_up_options(args, known)
        self.assertEqual((known_opts["kv_kib"], known_opts["kv_known"]), (999, True))

    def test_external_unknown_kv_keeps_flag_through_args_state_and_params(self):
        siblings = [{"rfilename": "ext-Q4_K_M.gguf", "size": 5 * 2**30}]
        with mock.patch.object(models, "hf_json", return_value={"siblings": siblings}), \
                mock.patch.object(models, "_gguf_metadata", return_value={}):
            model = models.search("org/ext-GGUF")[0]
        self.assertFalse(model.kv_known)
        model_args = model.args(8192, False)
        self.assertNotIn("--kv-kib", model_args)
        self.assertIn("--kv-unknown", model_args)
        parsed = cli.build_parser().parse_args(model_args)
        opts = cli.resolve_up_options(parsed, {})
        self.assertEqual(opts["kv_kib"], models.UNKNOWN_KV_KIB)
        self.assertFalse(opts["kv_known"])
        self.assertFalse(cli._provisional_state(opts, {})["kv_known"])
        params = self._capture_up_params(model_args)
        self.assertEqual(params["kv_kib"], models.UNKNOWN_KV_KIB)
        self.assertIs(params["kv_known"], False)
        # La senal explicita de KV desconocida manda sobre una KV conocida
        # heredada del mismo repo.
        previous = {"session": cli.DEFAULT_SESSION, "repo": "org/ext-GGUF",
                    "kv_kib": 999, "kv_known": True}
        same_repo = cli.resolve_up_options(parsed, previous)
        self.assertEqual(same_repo["kv_kib"], models.UNKNOWN_KV_KIB)
        self.assertFalse(same_repo["kv_known"])
        self.assertFalse(cli._provisional_state(same_repo, previous)["kv_known"])

    def _capture_up_params(self, model_args):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {
            "COLAB_T3_HOME": str(tmp / "state"), "BRIDGE_OFFLINE": "1"})
        env.start()
        self.addCleanup(env.stop)
        captured = {}
        bootstrap = {"ok": True, "reused": False, "gpu_name": "NVIDIA A100",
                     "vram_gib": 40.0, "driver": "1", "context": 8192, "output": 4096,
                     "alias": cli.DEFAULT_ALIAS, "served_model_id": cli.DEFAULT_ALIAS,
                     "port": 8090, "api_key": "k", "instance_id": "i", "config_hash": "h"}

        def fake_remote(_agent, _session, params, _colab, **kwargs):
            captured.update(params)
            return 0, "", bootstrap

        args = cli.build_parser().parse_args([
            *model_args, "--session", "s", "--no-configure", "--no-smoke", "--tunnel", "ssh"])
        with mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab.exe")), \
                mock.patch.object(cli, "get_sessions",
                                  return_value={"s": {"hardware": "A100"}}), \
                mock.patch.object(cli, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(cli, "port_in_use", return_value=False), \
                mock.patch.object(cli, "run_remote", side_effect=fake_remote), \
                mock.patch.object(cli, "open_ssh_tunnel",
                                  return_value=("http://127.0.0.1:18080/v1", 123)), \
                mock.patch.object(cli, "check_endpoint",
                                  return_value={"ok": True, "health_status": 200,
                                                "models_status": 200,
                                                "models": [cli.DEFAULT_ALIAS], "detail": ""}), \
                mock.patch.object(cli, "test_tools", return_value=True):
            self.assertEqual(cli.cmd_up(args), 0)
        return captured


class BoundedOutputAuditTests(unittest.TestCase):
    def test_run_capture_and_agent_run_bound_retained_output(self):
        code = "print('a' * 5000 + 'END')"
        with mock.patch.object(cli, "CAPTURE_OUTPUT_LIMIT", 200):
            result = cli.run_capture([sys.executable, "-c", code], timeout=20)
        self.assertEqual(result.returncode, 0)
        self.assertLessEqual(len(result.stdout), 200)
        self.assertTrue(result.stdout.rstrip().endswith("END"))
        agent = load_agent()
        with mock.patch.object(agent, "CAPTURE_OUTPUT_LIMIT", 200):
            result = agent.run([sys.executable, "-c", code], quiet=True, timeout=20)
        self.assertEqual(result.returncode, 0)
        self.assertLessEqual(len(result.stdout), 200)
        self.assertTrue(result.stdout.rstrip().endswith("END"))

    def test_run_stream_pending_without_newline_is_bounded_and_keeps_hiding(self):
        out = io.StringIO()
        code = ("import sys; sys.stdout.write('SECRET=' + 'x' * 50000); "
                "sys.stdout.write('\\nVISIBLE\\n')")
        with mock.patch.object(cli, "STREAM_PENDING_LIMIT", 200), \
                contextlib.redirect_stdout(out):
            rc, _captured = cli.run_stream(
                [sys.executable, "-c", code], echo=True, hide_prefixes=("SECRET=",))
        self.assertEqual(rc, 0)
        self.assertNotIn("SECRET", out.getvalue())
        self.assertNotIn("xxxx", out.getvalue())
        self.assertIn("VISIBLE", out.getvalue())
        out2 = io.StringIO()
        code2 = "import sys; sys.stdout.write('A' * 50000); sys.stdout.write('\\nVISIBLE\\n')"
        with mock.patch.object(cli, "STREAM_PENDING_LIMIT", 200), \
                contextlib.redirect_stdout(out2):
            rc, _captured = cli.run_stream(
                [sys.executable, "-c", code2], echo=True, hide_prefixes=("SECRET=",))
        self.assertEqual(rc, 0)
        self.assertIn("VISIBLE", out2.getvalue())
        self.assertIn("omitida", out2.getvalue())
        self.assertLess(len(out2.getvalue()), 500)

    def test_log_pump_keeps_draining_when_write_fails(self):
        agent = load_agent()
        with tempfile.TemporaryDirectory() as tmp:
            class Stream:
                def __init__(self):
                    self.chunks = [b"uno", b"dos"]
                    self.reads = 0
                    self.closed = False

                def read(self, size):
                    self.reads += 1
                    return self.chunks.pop(0) if self.chunks else b""

                def close(self):
                    self.closed = True

            stream = Stream()
            proc = mock.Mock(stdout=stream)
            # Un directorio como ruta de log hace fallar open/write.
            blocked = Path(tmp) / "log-como-directorio"
            blocked.mkdir()
            agent.start_log_pump(proc, blocked)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline and not stream.closed:
                time.sleep(0.02)
            self.assertTrue(stream.closed)
            self.assertFalse(stream.chunks)
            self.assertGreaterEqual(stream.reads, 3)


@unittest.skipUnless(find_spec("PySide6"), "PySide6 no instalado")
class UiLogBoundAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import studio
        cls.studio = studio
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def test_log_document_is_bounded_by_lines_and_chars(self):
        studio = self.studio
        with tempfile.TemporaryDirectory() as home, \
                mock.patch.dict(os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1"), \
                mock.patch.object(studio.cli, "load_state", return_value={}), \
                mock.patch.object(studio.Studio, "poll"), \
                mock.patch.object(studio.Studio, "background"):
            w = studio.Studio()
            w.setAttribute(studio.Qt.WA_DontShowOnScreen)
            w.show()
            self.addCleanup(w.hide)
            self.addCleanup(w.timer.stop)
            w.startup()
            with mock.patch.object(studio, "LOG_MAX_CHARS", 1200):
                w.append_log("\n".join(f"linea {i} " + "x" * 40 for i in range(200)) + "\n")
            text = w.log.toPlainText()
            self.assertLessEqual(len(text), 1300)
            self.assertIn("linea 199", text)
            w.append_log("\n".join(f"line {i}" for i in range(4000)) + "\n")
            self.assertLessEqual(w.log.document().blockCount(), studio.LOG_MAX_BLOCKS)
            self.assertIn("line 3999", w.log.toPlainText())

    def _window(self):
        studio = self.studio
        home = self.enterContext(tempfile.TemporaryDirectory())
        env = mock.patch.dict(os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1")
        env.start()
        self.addCleanup(env.stop)
        patches = [
            mock.patch.object(studio.cli, "load_state", return_value={}),
            mock.patch.object(studio.Studio, "poll"),
            mock.patch.object(studio.Studio, "background"),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        w = studio.Studio()
        w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        w.show()
        self.addCleanup(w.hide)
        self.addCleanup(w.timer.stop)
        w.startup()
        return w

    def test_ui_compatibility_passes_vision_and_handles_sliding_context(self):
        w = self._window()
        w.info = {"gpu_name": "NVIDIA A100", "compute_capability": "8.0", "free_gib": 20}
        w.show_page(1)
        w.vision.setChecked(True)
        vision = models.Model("V", "org/v.gguf", "v.gguf", "General", 15.0, 64,
                              131072, "mmproj.gguf", projection_gib=2.0)
        self.assertEqual(vision.context(20, True, 4096), 0)
        fields = dict(w.model_detail_fields(vision, 0))
        self.assertIn("Incompatible", fields[w.t("Compatibility", "Compatibilidad")])
        w.vision.setChecked(False)
        sliding = models.Model("S", "org/s.safetensors", "s.safetensors", "General",
                               15.0, 9, 32768, format="safetensors", backend="vllm",
                               kv_full=0, kv_sliding=288, kv_window=4096)
        self.assertEqual(sliding.context(20, False, 4096), 0)
        fields = dict(w.model_detail_fields(sliding, 4096))
        self.assertIn("Incompatible", fields[w.t("Compatibility", "Compatibilidad")])
        w.vision.setChecked(True)
        small = models.Model("S2", "org/s2.gguf", "s2.gguf", "General", 1.0, 16,
                             131072, "mmproj.gguf", projection_gib=0.1)
        with mock.patch.object(models.Model, "compatibility",
                               return_value=("compatible", "")) as compat:
            w.remote = [small]
            w.refresh()
            self.assertTrue(compat.call_args)
            self.assertIs(compat.call_args.kwargs.get("vision"), True)
        w.page = 1
        w.selected = (small, 4096)
        with mock.patch.object(models.Model, "compatibility",
                               return_value=("compatible", "")) as compat, \
                mock.patch.object(w, "run") as run:
            w.next()
            self.assertTrue(compat.call_args)
            self.assertIs(compat.call_args.kwargs.get("vision"), True)
            run.assert_called_once()


class ExternalsAuditTests(unittest.TestCase):
    def test_auxiliary_ggufs_filtered_and_mmproj_only_for_matching_model(self):
        siblings = [
            {"rfilename": "Qwen3-VL-8B-Q4_K_M.gguf", "size": 5 * 2**30},
            {"rfilename": "Qwen3-VL-32B-Q4_K_M.gguf", "size": 18 * 2**30},
            {"rfilename": "mmproj-Qwen3-VL-8B-BF16.gguf", "size": 2**30},
            {"rfilename": "imatrix-Qwen3-VL-8B.gguf", "size": 3 * 2**20},
            {"rfilename": "draft-Qwen3-VL-8B.gguf", "size": 2 * 2**20},
            {"rfilename": "vocab.gguf", "size": 2 * 2**20},
            {"rfilename": "model-imatrix-Q4_K_M.gguf", "size": 2 * 2**20},
            {"rfilename": "model-draft.gguf", "size": 2 * 2**20},
            {"rfilename": "draft/modelo.gguf", "size": 2 * 2**20},
            {"rfilename": "vocab/modelo.gguf", "size": 2 * 2**20},
            {"rfilename": "imatrix/modelo.gguf", "size": 2 * 2**20},
        ]
        with mock.patch.object(models, "hf_json", return_value={"siblings": siblings}), \
                mock.patch.object(models, "_gguf_metadata", return_value={}):
            found = models.search("org/vl-GGUF")
        self.assertEqual([m.file for m in found],
                         ["Qwen3-VL-8B-Q4_K_M.gguf", "Qwen3-VL-32B-Q4_K_M.gguf"])
        by_file = {m.file: m for m in found}
        self.assertEqual(by_file["Qwen3-VL-8B-Q4_K_M.gguf"].projection,
                         "mmproj-Qwen3-VL-8B-BF16.gguf")
        self.assertTrue(by_file["Qwen3-VL-8B-Q4_K_M.gguf"].vision)
        self.assertEqual(by_file["Qwen3-VL-32B-Q4_K_M.gguf"].projection, "")
        self.assertFalse(by_file["Qwen3-VL-32B-Q4_K_M.gguf"].vision)
        self.assertEqual(len(by_file["Qwen3-VL-8B-Q4_K_M.gguf"].file_sizes), 1)
        self.assertEqual(by_file["Qwen3-VL-8B-Q4_K_M.gguf"].file_sizes[0], 5 * 2**30)

    def test_multiple_safetensors_indices_warns_and_chooses_valid_one(self):
        siblings = [
            {"rfilename": "a.safetensors.index.json", "size": 1000},
            {"rfilename": "b.safetensors.index.json", "size": 1000},
            {"rfilename": "model-00001-of-00001.safetensors", "size": 4 * 2**30},
            {"rfilename": "config.json", "size": 1000},
            {"rfilename": "tokenizer.json", "size": 2000},
        ]
        data = {"siblings": siblings,
                "config": {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
                           "max_position_embeddings": 131072, "num_hidden_layers": 36,
                           "num_attention_heads": 32, "num_key_value_heads": 8,
                           "head_dim": 128}}
        indices = {
            "a.safetensors.index.json": {"weight_map": {"a": "missing.safetensors"}},
            "b.safetensors.index.json": {"weight_map": {
                "a": "model-00001-of-00001.safetensors"}},
        }

        def fetch(_repo, name):
            return indices[name]

        with mock.patch.object(models, "hf_json", return_value=data), \
                mock.patch.object(models, "hf_file_json", side_effect=fetch):
            model = models.search("org/dual")[0]
        self.assertEqual(model.backend, "vllm")
        self.assertIn("Varios índices Safetensors", model.note)
        self.assertIn("b.safetensors.index.json", model.note)
        self.assertIn("model-00001-of-00001.safetensors", model.files)

    def test_generic_mmproj_attaches_to_all_quantizations_of_same_family(self):
        siblings = [
            {"rfilename": "Qwen3.5-9B-Q4_K_M.gguf", "size": 6 * 2**30},
            {"rfilename": "Qwen3.5-9B-Q5_K_M.gguf", "size": 7 * 2**30},
            {"rfilename": "Qwen3.5-9B-Q8_0.gguf", "size": 10 * 2**30},
            {"rfilename": "mmproj-BF16.gguf", "size": 2**30},
            {"rfilename": "mmproj-F32.gguf", "size": 3 * 2**30},
        ]
        with mock.patch.object(models, "hf_json", return_value={"siblings": siblings}), \
                mock.patch.object(models, "_gguf_metadata", return_value={}):
            found = models.search("org/vision-GGUF")
        self.assertEqual(len(found), 3)
        for model in found:
            self.assertEqual(model.projection, "mmproj-BF16.gguf")
            self.assertTrue(model.vision)

    def test_generic_mmproj_handles_shards_and_variants_in_same_family(self):
        cases = (
            ("variante-i1", [
                {"rfilename": "Qwen3-VL-8B-Q4_K_M.gguf", "size": 5 * 2**30},
                {"rfilename": "Qwen3-VL-8B-i1-Q4_K_M.gguf", "size": 5 * 2**30},
                {"rfilename": "mmproj-BF16.gguf", "size": 2**30},
            ], ["Qwen3-VL-8B-Q4_K_M.gguf", "Qwen3-VL-8B-i1-Q4_K_M.gguf"]),
            ("shards-y-suelto", [
                {"rfilename": "Qwen3-VL-8B-Q4_K_M-00001-of-00002.gguf", "size": 3 * 2**30},
                {"rfilename": "Qwen3-VL-8B-Q4_K_M-00002-of-00002.gguf", "size": 3 * 2**30},
                {"rfilename": "Qwen3-VL-8B-Q8_0.gguf", "size": 9 * 2**30},
                {"rfilename": "mmproj-BF16.gguf", "size": 2**30},
            ], ["Qwen3-VL-8B-Q4_K_M-00001-of-00002.gguf", "Qwen3-VL-8B-Q8_0.gguf"]),
        )
        for label, siblings, expected_files in cases:
            with self.subTest(label=label):
                with mock.patch.object(models, "hf_json",
                                       return_value={"siblings": siblings}), \
                        mock.patch.object(models, "_gguf_metadata", return_value={}):
                    found = models.search("org/family-GGUF")
                self.assertEqual([m.file for m in found], expected_files)
                for model in found:
                    self.assertEqual(model.projection, "mmproj-BF16.gguf")
                    self.assertTrue(model.vision)

    def test_generic_mmproj_is_per_folder_and_ambiguous_families_are_skipped(self):
        siblings = [
            {"rfilename": "small/Qwen3.5-9B-Q4_K_M.gguf", "size": 6 * 2**30},
            {"rfilename": "small/mmproj-BF16.gguf", "size": 2**30},
            {"rfilename": "big/Llama-3.2-8B-Q4_K_M.gguf", "size": 5 * 2**30},
            {"rfilename": "big/mmproj-F16.gguf", "size": 2**30},
            {"rfilename": "mixed/Qwen3-VL-9B-Q4_K_M.gguf", "size": 6 * 2**30},
            {"rfilename": "mixed/Llama-3.2-11B-Vision-Q4_K_M.gguf", "size": 8 * 2**30},
            {"rfilename": "mixed/mmproj-BF16.gguf", "size": 2**30},
        ]
        with mock.patch.object(models, "hf_json", return_value={"siblings": siblings}), \
                mock.patch.object(models, "_gguf_metadata", return_value={}):
            found = models.search("org/multi-GGUF")
        by_file = {m.file: m for m in found}
        self.assertEqual(by_file["small/Qwen3.5-9B-Q4_K_M.gguf"].projection,
                         "small/mmproj-BF16.gguf")
        self.assertEqual(by_file["big/Llama-3.2-8B-Q4_K_M.gguf"].projection,
                         "big/mmproj-F16.gguf")
        self.assertEqual(by_file["mixed/Qwen3-VL-9B-Q4_K_M.gguf"].projection, "")
        self.assertEqual(by_file["mixed/Llama-3.2-11B-Vision-Q4_K_M.gguf"].projection, "")

    def test_drive_gguf_cache_reused_only_if_size_and_hash_match(self):
        import hashlib
        agent = load_agent()
        with tempfile.TemporaryDirectory() as tmp:
            agent.MODELS = Path(tmp) / "models"
            folder = agent.MODELS / "org/model"
            folder.mkdir(parents=True)
            cached = folder / "model.gguf"
            payload = b"GGUF" + b"\0" * (1024 * 1024 + 100)
            cached.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            hub = mock.Mock()
            with mock.patch.object(agent, "ensure_hf_hub", return_value=hub), \
                    mock.patch.object(agent, "_models_in_drive", return_value=True):
                path = agent.ensure_model("org/model", "model.gguf",
                                          len(payload), digest)
                self.assertEqual(path, cached)
                hub.hf_hub_download.assert_not_called()
                # Mismo tamano pero hash distinto: se descarta y la descarga
                # nueva vuelve a fallar la verificacion del manifiesto.
                cached.write_bytes(b"GGUF" + b"\1" * (len(payload) - 4))

                def fake_download(**_kwargs):
                    cached.write_bytes(b"GGUF" + b"\2" * (len(payload) - 4))
                    return str(cached)

                hub.hf_hub_download.side_effect = fake_download
                with mock.patch.object(agent, "_hf_sibling_expected",
                                       return_value=(len(payload), digest)):
                    with self.assertRaisesRegex(RuntimeError, "no coincide"):
                        agent.ensure_model("org/model", "model.gguf")
                hub.hf_hub_download.assert_called_once()
                self.assertFalse(cached.exists())

    def test_drive_truncated_gguf_is_discarded_and_redownloaded(self):
        import hashlib
        agent = load_agent()
        with tempfile.TemporaryDirectory() as tmp:
            agent.MODELS = Path(tmp) / "models"
            folder = agent.MODELS / "org/model"
            folder.mkdir(parents=True)
            cached = folder / "model.gguf"
            truncated = b"GGUF" + b"\0" * (1024 * 1024 + 100)
            cached.write_bytes(truncated)
            expected_size = len(truncated) + 4096
            downloaded = b"GGUF" + b"\1" * (expected_size - 4)
            expected_hash = hashlib.sha256(downloaded).hexdigest()
            hub = mock.Mock()

            def fake_download(**_kwargs):
                cached.write_bytes(downloaded)
                return str(cached)

            hub.hf_hub_download.side_effect = fake_download
            with mock.patch.object(agent, "ensure_hf_hub", return_value=hub), \
                    mock.patch.object(agent, "_models_in_drive", return_value=True), \
                    mock.patch.object(agent, "_hf_sibling_expected",
                                      return_value=(expected_size, expected_hash)):
                path = agent.ensure_model("org/model", "model.gguf")
            self.assertEqual(path, cached)
            self.assertEqual(cached.stat().st_size, expected_size)
            hub.hf_hub_download.assert_called_once()

    def test_new_download_is_verified_against_expected_manifest(self):
        import hashlib
        agent = load_agent()
        for label, downloaded in (
                ("truncado", b"GGUF" + b"\0" * (1024 * 1024 + 10)),
                ("hash", b"GGUF" + b"\1" * (2 * 1024 * 1024)),
                ("magic", b"NOPE" + b"\1" * (2 * 1024 * 1024))):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                agent.MODELS = Path(tmp) / "models"
                folder = agent.MODELS / "org/model"
                folder.mkdir(parents=True)
                path = folder / "model.gguf"
                expected_size = 2 * 1024 * 1024 + 4
                expected_hash = hashlib.sha256(
                    b"GGUF" + b"\0" * (expected_size - 4)).hexdigest()
                hub = mock.Mock()

                def fake_download(**_kwargs):
                    path.write_bytes(downloaded)
                    return str(path)

                hub.hf_hub_download.side_effect = fake_download
                with mock.patch.object(agent, "ensure_hf_hub", return_value=hub), \
                        mock.patch.object(agent, "_hf_sibling_expected",
                                          return_value=(expected_size, expected_hash)):
                    with self.assertRaisesRegex(RuntimeError, "no coincide"):
                        agent.ensure_model("org/model", "model.gguf")
                hub.hf_hub_download.assert_called_once()

    def test_new_download_matching_manifest_is_accepted_without_api(self):
        import hashlib
        agent = load_agent()
        with tempfile.TemporaryDirectory() as tmp:
            agent.MODELS = Path(tmp) / "models"
            folder = agent.MODELS / "org/model"
            folder.mkdir(parents=True)
            path = folder / "model.gguf"
            payload = b"GGUF" + b"\0" * (2 * 1024 * 1024)
            digest = hashlib.sha256(payload).hexdigest()
            hub = mock.Mock()

            def fake_download(**_kwargs):
                path.write_bytes(payload)
                return str(path)

            hub.hf_hub_download.side_effect = fake_download
            with mock.patch.object(agent, "ensure_hf_hub", return_value=hub), \
                    mock.patch.object(agent, "_hf_sibling_expected") as api:
                result = agent.ensure_model("org/model", "model.gguf",
                                            len(payload), digest)
            self.assertEqual(result, path)
            api.assert_not_called()

    def test_hash_only_manifest_is_verified_when_api_unavailable(self):
        import hashlib
        agent = load_agent()
        with tempfile.TemporaryDirectory() as tmp:
            agent.MODELS = Path(tmp) / "models"
            folder = agent.MODELS / "org/model"
            folder.mkdir(parents=True)
            path = folder / "model.gguf"
            good = b"GGUF" + b"\0" * (2 * 1024 * 1024)
            wrong = b"GGUF" + b"\1" * (2 * 1024 * 1024)
            digest = hashlib.sha256(good).hexdigest()
            hub = mock.Mock()

            def fake_download(**_kwargs):
                path.write_bytes(wrong)
                return str(path)

            hub.hf_hub_download.side_effect = fake_download
            with mock.patch.object(agent, "ensure_hf_hub", return_value=hub), \
                    mock.patch.object(agent, "_hf_sibling_expected",
                                      return_value=(None, "")):
                with self.assertRaisesRegex(RuntimeError, "no coincide"):
                    agent.ensure_model("org/model", "model.gguf", None, digest)
            self.assertFalse(path.exists())
            hub2 = mock.Mock()

            def fake_download_good(**_kwargs):
                path.write_bytes(good)
                return str(path)

            hub2.hf_hub_download.side_effect = fake_download_good
            with mock.patch.object(agent, "ensure_hf_hub", return_value=hub2), \
                    mock.patch.object(agent, "_hf_sibling_expected",
                                      return_value=(None, "")):
                self.assertEqual(agent.ensure_model("org/model", "model.gguf",
                                                    None, digest), path)

    def test_hf_expected_uses_unredirected_token_and_rejects_foreign_redirects(self):
        agent = load_agent()
        self.assertFalse(agent._host_allowed("http://huggingface.co/x", agent.HF_TRUSTED_HOSTS))
        self.assertFalse(agent._host_allowed("https://evil.example/x", agent.HF_TRUSTED_HOSTS))
        self.assertTrue(agent._host_allowed("https://huggingface.co/x", agent.HF_TRUSTED_HOSTS))
        handler = agent._HFRedirectHandler(agent.HF_TRUSTED_HOSTS)
        base = agent.urllib.request.Request("https://huggingface.co/api/models/org/model")
        self.assertIsNone(handler.redirect_request(
            base, None, 302, "", {}, "https://evil.example/x"))
        self.assertIsNone(handler.redirect_request(
            base, None, 302, "", {}, "http://huggingface.co/api/models/org/model"))
        self.assertIsNotNone(handler.redirect_request(
            base, None, 302, "", {}, "https://huggingface.co/api/models/other"))
        captured = {}

        class FakeOpener:
            def open(self, req, timeout=None):
                captured["request"] = req
                raise OSError("stop")

        env = mock.patch.dict(os.environ, {"HF_TOKEN": "hf_secreto12345",
                                           "BRIDGE_OFFLINE": ""})
        with env, mock.patch.object(agent.urllib.request, "build_opener",
                                    return_value=FakeOpener()):
            self.assertEqual(agent._hf_sibling_expected("org/model", "m.gguf"), (None, ""))
        request = captured["request"]
        self.assertNotIn("Authorization", request.headers)
        self.assertEqual(request.unredirected_hdrs.get("Authorization"),
                         "Bearer hf_secreto12345")


class HttpDeadlineAuditTests(unittest.TestCase):
    def _server(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path.startswith("/hop/"):
                    remaining = int(self.path.rsplit("/", 1)[-1])
                    time.sleep(0.2)
                    if remaining > 0:
                        self.send_response(302)
                        self.send_header("Location", f"/hop/{remaining - 1}")
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    try:
                        self.wfile.write(b"{}")
                    except OSError:
                        pass
                    return
                self.send_response(404)
                self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        import threading
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_deadline_covers_redirects_and_headers_in_both_http_clients(self):
        base = self._server()
        agent = load_agent()
        for client in (cli, agent):
            with self.subTest(client=client.__name__):
                started = time.monotonic()
                status, _body, raw = client.http_json(base + "/hop/4", None, timeout=0.4)
                elapsed = time.monotonic() - started
                self.assertIsNone(status)
                self.assertEqual(raw, "tiempo total agotado")
                self.assertLess(elapsed, 0.65)

    def test_remote_http_open_sets_deadline_remaining_before_headers(self):
        # La conexion recibe el tiempo restante, no el timeout completo de cada salto.
        base = self._server()
        seen = []
        agent = load_agent()
        original_agent = agent._BoundedHTTPConnection.connect

        def spy_agent(self):
            result = original_agent(self)
            seen.append(self.timeout)
            return result

        with mock.patch.object(agent._BoundedHTTPConnection, "connect", spy_agent):
            status, _body, raw = agent.http_json(base + "/hop/1", None, timeout=0.35)
        self.assertIsNone(status)
        self.assertEqual(raw, "tiempo total agotado")
        self.assertGreaterEqual(len(seen), 2)
        self.assertTrue(all(0 < value <= 0.35 for value in seen))
        # El segundo salto usa el tiempo restante, no el timeout inicial completo.
        self.assertLess(seen[-1], seen[0])

    def test_open_with_deadline_translates_expired_socket_errors_only(self):
        for client in (cli, load_agent()):
            with self.subTest(client=client.__name__):
                class ExpiredOpener:
                    def open(self, req, timeout=None):
                        state = client._OPEN_STATE.state
                        with state["lock"]:
                            state["expired"] = True
                        raise OSError(9, "Bad file descriptor")

                class EarlyErrorOpener:
                    def open(self, req, timeout=None):
                        raise OSError("fallo real de red")

                with self.assertRaisesRegex(TimeoutError, "tiempo total agotado"):
                    client._open_with_deadline(ExpiredOpener(), object(),
                                               time.monotonic() + 5)
                with self.assertRaisesRegex(OSError, "fallo real de red"):
                    client._open_with_deadline(EarlyErrorOpener(), object(),
                                               time.monotonic() + 5)

                class EarlyTimeoutOpener:
                    def open(self, req, timeout=None):
                        raise TimeoutError("tope de operacion")

                with self.assertRaisesRegex(TimeoutError, "tope de operacion"):
                    client._open_with_deadline(EarlyTimeoutOpener(), object(),
                                               time.monotonic() + 5)
                # El tope inicial no se amplifica por redondeo de monotonic.
                seen_timeout = []

                class CaptureOpener:
                    def open(self, req, timeout=None):
                        seen_timeout.append(timeout)
                        raise OSError("fallo real de red")

                with self.assertRaisesRegex(OSError, "fallo real de red"):
                    client._open_with_deadline(CaptureOpener(), object(),
                                               time.monotonic() + 0.35 + 1e-16, 0.35)
                self.assertTrue(seen_timeout)
                self.assertTrue(all(0 < value <= 0.35 for value in seen_timeout))

    def test_latest_reads_with_cap_and_rejects_unexpected_json(self):
        with mock.patch.object(bridge, "urlopen", return_value=io.BytesIO(
                b"x" * (bridge.RELEASE_MAX_BYTES + 1))):
            with self.assertRaisesRegex(ValueError, "demasiado grande"):
                bridge.latest("1.5.5")
        for payload in (b"not json", b"[]", b'{"assets": []}', b'{"tag_name": 7}'):
            with self.subTest(payload=payload):
                with mock.patch.object(bridge, "urlopen", return_value=io.BytesIO(payload)):
                    with self.assertRaisesRegex(ValueError, "no valida"):
                        bridge.latest("1.5.5")


class DestinationCleanupAuditTests(unittest.TestCase):
    def _write_install(self, folder, version, manifest=True):
        import hashlib
        import json
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for relative in bridge.REQUIRED_INSTALL_FILES:
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if relative == "colab_t3.py":
                path.write_text(f'VERSION = "{version}"\n', encoding="utf-8")
            elif relative.endswith(".json"):
                path.write_text("[]\n", encoding="utf-8")
            else:
                path.write_bytes(("fixture-" + relative).encode("utf-8"))
        if manifest:
            files = {}
            for relative in bridge.REQUIRED_INSTALL_FILES:
                data = (folder / relative).read_bytes()
                files[relative] = {"size": len(data),
                                   "sha256": hashlib.sha256(data).hexdigest()}
            (folder / bridge.MANIFEST_NAME).write_text(
                json.dumps({"schema": 1, "files": files}), encoding="utf-8")
        return folder

    def test_unrecognized_destination_is_preserved_and_install_fails(self):
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root:
            home, root = Path(home), Path(root)
            extracted = self._write_install(home / "ColabBridge-x" / "Colab-Bridge", "2.0.0")
            bridge._mark_staging(extracted.parent)
            destination = root / "2.0.0" / "Colab-Bridge"
            destination.mkdir(parents=True)
            notes = destination / "notas-usuario.txt"
            notes.write_text("no borrar", encoding="utf-8")
            with mock.patch.object(bridge, "download", return_value=extracted):
                with self.assertRaisesRegex(ValueError, "no se reconoce"):
                    bridge.install({"tag_name": "v2.0.0"}, root=root)
            self.assertEqual(notes.read_text(encoding="utf-8"), "no borrar")
            self.assertEqual(list(home.iterdir()), [])

    def test_marked_staging_and_recognized_install_destinations_are_replaced(self):
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root:
            home, root = Path(home), Path(root)
            extracted = self._write_install(home / "ColabBridge-x" / "Colab-Bridge", "2.0.0")
            bridge._mark_staging(extracted.parent)
            marked = root / "2.0.0" / "Colab-Bridge"
            marked.mkdir(parents=True)
            bridge._mark_staging(marked)
            with mock.patch.object(bridge, "download", return_value=extracted):
                executable = bridge.install({"tag_name": "v2.0.0"}, root=root)
            self.assertTrue(executable.is_file())
            self.assertFalse((marked / bridge.STAGING_MARKER).exists())
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root:
            home, root = Path(home), Path(root)
            extracted = self._write_install(home / "ColabBridge-x" / "Colab-Bridge", "2.0.0")
            bridge._mark_staging(extracted.parent)
            broken = self._write_install(root / "2.0.0" / "Colab-Bridge", "2.0.0")
            (broken / "runtime" / "pythonw.exe").unlink()
            self.assertFalse(bridge._valid_install(broken, "2.0.0"))
            with mock.patch.object(bridge, "download", return_value=extracted):
                executable = bridge.install({"tag_name": "v2.0.0"}, root=root)
            self.assertTrue(executable.is_file())
            self.assertTrue((executable.parent / "runtime" / "pythonw.exe").is_file())


if __name__ == "__main__":
    unittest.main()
