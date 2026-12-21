import io
import json
import os
import sys
import tempfile
import time
import types
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import bridge
import colab_t3 as cli
import galician

if find_spec("PySide6"):
    import studio

    REAL_POLL = studio.Studio.poll  # setUp lo sustituye por un mock


class FakeKeyring:
    def __init__(self):
        self.store = {}

    def set_password(self, service, account, secret):
        self.store[(service, account)] = secret

    def get_password(self, service, account):
        return self.store.get((service, account))

    def delete_password(self, service, account):
        if (service, account) not in self.store:
            err_cls = type("PasswordDeleteError", (Exception,), {})
            raise err_cls("not found")
        del self.store[(service, account)]


class ClientConfigSnippetTests(unittest.TestCase):
    def test_cline_snippet_is_valid_json_with_real_limits(self):
        raw = bridge.client_config_snippet(
            "Cline",
            base_url="http://127.0.0.1:18080/v1",
            api_key="sk-test-123",
            model="qwen-test",
            context=65536,
            output=8192,
            vision=True,
            tools=True,
        )
        data = json.loads(raw)
        self.assertEqual(data["apiProvider"], "openai")
        self.assertEqual(data["openAiBaseUrl"], "http://127.0.0.1:18080/v1")
        self.assertEqual(data["openAiApiKey"], "sk-test-123")
        self.assertEqual(data["openAiModelId"], "qwen-test")
        self.assertEqual(data["openAiModelInfo"], {
            "maxTokens": 8192,
            "contextWindow": 65536,
            "supportsImages": True,
            "supportsPromptCache": False,
        })

    def test_continue_snippet_contains_yaml_fields_and_capabilities(self):
        raw = bridge.client_config_snippet(
            "Continue",
            base_url="http://127.0.0.1:18080/v1",
            api_key="sk-cont",
            model='model: "v1"',
            context=32768,
            output=4096,
            vision=True,
            tools=False,
        )
        self.assertIn("models:", raw)
        self.assertIn("provider: openai", raw)
        self.assertIn('apiBase: "http://127.0.0.1:18080/v1"', raw)
        self.assertIn('apiKey: "sk-cont"', raw)
        self.assertIn("contextLength: 32768", raw)
        self.assertIn("maxTokens: 4096", raw)
        self.assertIn("image_input", raw)
        self.assertNotIn("tool_use", raw)
        # Model id with quotes/colon is JSON-quoted so YAML stays valid.
        self.assertIn('model: "model: \\"v1\\""', raw)

    def test_open_webui_snippet_contains_env_keys_and_limits(self):
        raw = bridge.client_config_snippet(
            "Open WebUI",
            base_url="http://127.0.0.1:18080/v1",
            api_key="sk-webui",
            model="llama-test",
            context=16384,
            output=2048,
            vision=False,
            tools=True,
        )
        data = json.loads(raw)
        self.assertEqual(data["OPENAI_API_BASE_URL"], "http://127.0.0.1:18080/v1")
        self.assertEqual(data["OPENAI_API_KEY"], "sk-webui")
        self.assertEqual(data["model"], "llama-test")
        self.assertEqual(data["recommended_limits"]["contextLength"], 16384)
        self.assertEqual(data["recommended_limits"]["maxTokens"], 2048)
        self.assertFalse(data["recommended_limits"]["vision"])
        self.assertTrue(data["recommended_limits"]["tools"])

    def test_other_clients_return_empty_string(self):
        for name in ("T3 Code", "OpenCode", "Python", "curl", "Unknown"):
            self.assertEqual(
                bridge.client_config_snippet(
                    name, base_url="http://127.0.0.1:18080/v1", api_key="k", model="m"
                ),
                "",
            )

    def test_invalid_limits_clamp_to_zero(self):
        data = json.loads(bridge.client_config_snippet(
            "Cline",
            base_url="http://127.0.0.1:18080/v1",
            api_key="k",
            model="m",
            context="bad",
            output=-5,
        ))
        self.assertEqual(data["openAiModelInfo"]["contextWindow"], 0)
        self.assertEqual(data["openAiModelInfo"]["maxTokens"], 0)


class HfTokenKeyringTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeKeyring()
        fake_mod = types.SimpleNamespace(
            set_password=self.fake.set_password,
            get_password=self.fake.get_password,
            delete_password=self.fake.delete_password,
        )
        self.enterContext(patch.dict(sys.modules, {"keyring": fake_mod}))
        self.enterContext(patch.dict(os.environ, {}, clear=False))
        os.environ.pop("HF_TOKEN", None)
        os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
        os.environ.pop("BRIDGE_NO_KEYRING", None)

    def test_save_load_clear_roundtrip(self):
        self.assertEqual(cli.HF_TOKEN_ACCOUNT, "hf_token")
        self.assertTrue(cli.save_hf_token("hf_validToken123"))
        self.assertEqual(
            self.fake.store[(cli.KEYRING_SERVICE, cli.HF_TOKEN_ACCOUNT)],
            "hf_validToken123",
        )
        self.assertEqual(cli.load_hf_token(), "hf_validToken123")
        self.assertEqual(cli._local_hf_token(), "hf_validToken123")
        self.assertTrue(cli.clear_hf_token())
        self.assertEqual(cli.load_hf_token(), "")
        self.assertEqual(cli._local_hf_token(), "")
        # Deleting when already absent succeeds cleanly.
        self.assertTrue(cli.clear_hf_token())

    def test_validation_rejects_bad_tokens(self):
        for bad in ("", "   ", "hf bad space", "hf_line\nbreak", "hf_\x07ctrl", "a" * 513):
            with self.assertRaises(cli.ToolError):
                cli.save_hf_token(bad)
        # Stored invalid value is ignored on load.
        self.fake.store[(cli.KEYRING_SERVICE, cli.HF_TOKEN_ACCOUNT)] = "bad token"
        self.assertEqual(cli.load_hf_token(), "")

    def test_env_takes_precedence_over_keyring(self):
        cli.save_hf_token("hf_from_keyring")
        with patch.dict(os.environ, {"HF_TOKEN": "hf_from_env"}):
            self.assertEqual(cli._local_hf_token(), "hf_from_env")
        with patch.dict(os.environ, {"HUGGING_FACE_HUB_TOKEN": "hf_from_hub_env"}):
            self.assertEqual(cli._local_hf_token(), "hf_from_hub_env")

    def test_no_keyring_env_skips_keyring_fallback(self):
        cli.save_hf_token("hf_secret")
        with patch.dict(os.environ, {"BRIDGE_NO_KEYRING": "1"}):
            self.assertEqual(cli.load_hf_token(), "")
            self.assertEqual(cli._local_hf_token(), "")
            self.assertFalse(cli.clear_hf_token())
            with self.assertRaises(cli.ToolError):
                cli.save_hf_token("hf_another")

    def test_keyring_error_returns_empty_without_crashing(self):
        def boom(*_args):
            raise RuntimeError("locked")

        broken_mod = types.SimpleNamespace(
            set_password=boom, get_password=boom, delete_password=boom
        )
        with patch.dict(sys.modules, {"keyring": broken_mod}):
            self.assertEqual(cli.load_hf_token(), "")
            self.assertEqual(cli._local_hf_token(), "")
            self.assertFalse(cli.clear_hf_token())
            with self.assertRaises(cli.ToolError):
                cli.save_hf_token("hf_abc")


class GalicianParityTests(unittest.TestCase):
    def test_new_block3_strings_exist_in_galician(self):
        required = [
            "Copiar config",
            "Configuración copiada durante 45 s. Puede permanecer en el historial del portapapeles.",
            "Token de Hugging Face…",
            "Token de Hugging Face",
            "Guardar",
            "Borrar",
            "Configurado mediante variable de entorno (HF_TOKEN / HUGGING_FACE_HUB_TOKEN).",
            "Configurado en el llavero del sistema.",
            "No hay ningún token guardado.",
            "El token se guarda en el llavero del sistema y nunca se muestra en texto plano.",
            "Introduce un token de Hugging Face válido.",
            "Token guardado en el llavero del sistema.",
            "Token eliminado del llavero del sistema.",
            "No se pudo eliminar el token del llavero.",
            "Probar velocidad",
            "Midiendo velocidad…",
            "Error al medir la velocidad.",
            "Cambiar modelo manteniendo la VM y la GPU activas (hot-swap).",
            "Liberar automáticamente al estar inactivo",
            "Desactivado",
            "Sin prueba de velocidad aún",
            "Modelo gated: define HF_TOKEN o guárdalo en Opciones → Token de Hugging Face…",
            "Modelo gated (token HF configurado)",
        ]
        for key in required:
            self.assertIn(key, galician.TEXT, f"Missing GL translation for: {key!r}")
            self.assertTrue(galician.TEXT[key].strip())


@unittest.skipUnless(find_spec("PySide6"), "PySide6 not installed")
class StudioBlock3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1"))
        self.state = self.enterContext(patch.object(studio.cli, "load_state", return_value={}))
        self.enterContext(patch.object(studio.Studio, "poll"))
        self.enterContext(patch.object(studio.Studio, "background"))

    def window(self, active=False, client="T3 Code"):
        if active:
            self.state.return_value = {
                "active": True,
                "tunnel_mode": "ssh",
                "tunnel_url": "http://127.0.0.1:18080/v1",
                "session": "test",
                "api_key": "fixture-key",
                "display_name": "Test model",
                "resolved_model_id": "test-model-id",
                "alias": "test-alias",
                "repo": "a/b",
                "model_file": "b.gguf",
                "context": 16384,
                "output": 4096,
                "vision_ok": True,
                "tools_ok": True,
                "client": client,
            }
        w = studio.Studio()
        w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        w.client = client
        w.api_only = client not in ("T3 Code", "OpenCode")
        w.show()
        self.addCleanup(w.hide)
        self.addCleanup(w.timer.stop)
        w.startup()
        if active:
            w.result("state", self.state.return_value)
            w.pending = True
            w.info = {"gpu_name": "T4", "vram_gib": 15.0, "free_gib": 10.0, "utilization": 0}
            w.show_page(2)
        return w

    def test_benchmark_helpers_parse_and_summarize(self):
        self.assertEqual(
            studio._chat_completions_url("http://127.0.0.1:18080/v1"),
            "http://127.0.0.1:18080/v1/chat/completions",
        )
        self.assertEqual(
            studio._chat_completions_url("http://127.0.0.1:18080"),
            "http://127.0.0.1:18080/v1/chat/completions",
        )
        self.assertIsNone(studio.parse_benchmark_sse_line(""))
        self.assertIsNone(studio.parse_benchmark_sse_line(": keep-alive"))
        self.assertIsNone(studio.parse_benchmark_sse_line("data: [DONE]"))
        self.assertIsNone(studio.parse_benchmark_sse_line("data: {bad"))
        parsed = studio.parse_benchmark_sse_line(
            'data: {"choices":[{"delta":{"content":"1 "}}]}'
        )
        self.assertEqual(parsed["choices"][0]["delta"]["content"], "1 ")

        metrics = studio.summarize_benchmark(0.25, 1.25, completion_tokens=20, chunk_tokens=10)
        self.assertEqual(metrics["ttft_ms"], 250.0)
        self.assertEqual(metrics["prefill_s"], 0.25)
        self.assertEqual(metrics["total_s"], 1.25)
        self.assertEqual(metrics["decode_tok_s"], 20.0)
        self.assertEqual(metrics["tokens"], 20)
        text = studio.format_benchmark_result(metrics, "en")
        self.assertIn("TTFT 250 ms", text)
        self.assertIn("20.0 tok/s", text)
        self.assertIn("1.25 s", text)

    def test_run_streaming_benchmark_parses_sse_response(self):
        lines = [
            b": ping\n",
            b'data: {"choices":[{"delta":{"content":"1"}}]}\n',
            b'data: {"choices":[{"delta":{"content":" 2"}}]}\n',
            b'data: {"choices":[],"usage":{"completion_tokens":4}}\n',
            b"data: [DONE]\n",
        ]

        class FakeResp(io.BytesIO):
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                self.close()

        ticks = iter([10.0, 10.0, 10.0, 10.2, 10.2, 10.5, 10.5, 10.5, 10.5, 10.6])
        fake_resp = FakeResp(b"".join(lines))

        def fake_open(_opener, _req, _deadline, _timeout):
            return fake_resp

        with patch.object(studio.cli, "_open_with_deadline", side_effect=fake_open), \
             patch.object(studio.time, "monotonic", side_effect=lambda: next(ticks, 10.6)):
            metrics = studio.run_streaming_benchmark(
                "http://127.0.0.1:18080/v1", "sk-test", "m-test"
            )
        self.assertEqual(metrics["tokens"], 4)
        self.assertIsNotNone(metrics["ttft_ms"])
        self.assertIsNotNone(metrics["decode_tok_s"])

    def test_copy_config_button_for_supported_clients_only(self):
        w_cline = self.window(active=True, client="Cline")
        labels = [b.text() for b in w_cline.findChildren(studio.QPushButton)]
        self.assertTrue(any("Copy config" in t for t in labels))
        w_cline.copy_client_config()
        copied = json.loads(studio.QApplication.clipboard().text())
        self.assertEqual(copied["apiProvider"], "openai")
        self.assertEqual(copied["openAiApiKey"], "fixture-key")
        self.assertEqual(copied["openAiModelInfo"]["contextWindow"], 16384)
        self.assertTrue(copied["openAiModelInfo"]["supportsImages"])

        w_t3 = self.window(active=True, client="T3 Code")
        labels_t3 = [b.text() for b in w_t3.findChildren(studio.QPushButton)]
        self.assertFalse(any("Copy config" in t for t in labels_t3))

    def test_change_model_preserves_active_vm(self):
        w = self.window(active=True)
        with patch.object(w, "run") as run_mock:
            w.change_model()
        self.assertEqual(w.page, 1)
        self.assertTrue(w.has_gpu())
        run_mock.assert_not_called()

    def test_benchmark_result_updates_dashboard(self):
        w = self.window(active=True)
        w.run_benchmark()
        self.assertEqual(w.background.call_args.args[0], "benchmark")
        self.assertFalse(w.benchmark_btn.isEnabled())
        w.result("benchmark", {
            "ttft_ms": 180.0,
            "decode_tok_s": 42.5,
            "prefill_s": 0.18,
            "total_s": 1.12,
            "tokens": 40,
        })
        self.assertTrue(w.benchmark_btn.isEnabled())
        self.assertIn("TTFT 180 ms", w.benchmark_label.text())
        self.assertIn("42.5 tok/s", w.benchmark_label.text())
        self.assertEqual(w.speed_num, "42.5")

    def test_idle_auto_shutdown_trigger_and_guards(self):
        w = self.window(active=True)
        w.set_idle_shutdown(30)
        self.assertEqual(int(w.prefs.value("idle_shutdown_min")), 30)
        base = w.last_activity_at
        with patch.object(w, "run") as run_mock:
            # Below threshold: does not release.
            self.assertFalse(w._check_idle_shutdown(base + 29 * 60))
            run_mock.assert_not_called()
            # Blocked while chat task is running.
            w.tasks.add("chat")
            self.assertFalse(w._check_idle_shutdown(base + 31 * 60))
            w.tasks.discard("chat")
            run_mock.assert_not_called()
            # Triggers once past threshold.
            w.gpu_read_at = base + 31 * 60
            self.assertTrue(w._check_idle_shutdown(base + 31 * 60))
            run_mock.assert_called_once_with(["down", "--session", w.session])
            # Does not re-trigger until activity resets it.
            self.assertFalse(w._check_idle_shutdown(base + 40 * 60))
            self.assertEqual(run_mock.call_count, 1)

        # Off disables auto-shutdown.
        w.set_idle_shutdown(0)
        with patch.object(w, "run") as run_mock:
            self.assertFalse(w._check_idle_shutdown(base + 120 * 60))
            run_mock.assert_not_called()

    def test_poll_gpu_utilization_resets_idle_timer(self):
        w = self.window(active=True)
        w.last_activity_at = time.monotonic() - 3600
        old_ts = w.last_activity_at
        w.metrics({
            "generation": w.poll_generation,
            "page": 2,
            "poll_serial": w.poll_serial,
            "status_ok": True,
            "online": True,
            "info": {"gpu_name": "T4", "vram_gib": 15.0, "free_gib": 10.0,
                     "temperature": 60, "utilization": 42},
        })
        self.assertGreater(w.last_activity_at, old_ts)

    def idle_window(self, page=2):
        """Studio con autoliberacion a 30 min, reloj simulado y `run` sin proceso."""
        w = self.window(active=True)
        w.timer.stop()
        w.show_page(page)
        clock = [time.monotonic()]
        fake = patch.object(studio.time, "monotonic", side_effect=lambda: clock[0])
        fake.start()
        self.addCleanup(fake.stop)
        w.set_idle_shutdown(30)
        w.next_poll = 0
        w.status = {"utilization": 0}
        w.started_jobs = []
        w.poll = types.MethodType(REAL_POLL, w)

        def fake_run(args):
            w.started_jobs.append(args[0])
            w.job = args[0]

        class InlineThread:
            def __init__(self, target=None, **_kwargs):
                self.target = target

            def start(self):
                self.target()

        def remote(*_args, **_kwargs):
            if w.status is None:
                raise cli.ToolError("status timeout")
            return 0, "", {"ok": True, "server_running": True, "gpu_name": "T4", **w.status}

        exe = types.SimpleNamespace(exists=lambda: True)
        captured = types.SimpleNamespace(returncode=1, stdout="")
        for patcher in (patch.object(w, "run", side_effect=fake_run),
                        patch.object(studio.threading, "Thread", InlineThread),
                        patch.object(cli, "colab_exe", return_value=exe),
                        patch.object(cli, "colab_command", return_value=["colab"]),
                        patch.object(cli, "colab_env", return_value={}),
                        patch.object(cli, "run_capture", return_value=captured),
                        patch.object(cli, "check_endpoint", return_value={"ok": True}),
                        patch.object(cli, "run_remote", side_effect=remote)):
            patcher.start()
            self.addCleanup(patcher.stop)

        def advance(minutes):
            for _ in range(int(minutes * 6)):
                clock[0] += 10
                w.tick()

        w.advance = advance
        return w

    def test_idle_counts_external_use_on_every_page(self):
        for page in (0, 1, 2):
            with self.subTest(page=page):
                w = self.idle_window(page)
                w.status = {"utilization": "80"}
                w.advance(90)
                self.assertEqual(w.started_jobs, [])
                w.status = {"utilization": "0"}
                w.advance(33)
                self.assertEqual(w.started_jobs, ["down"])
                self.doCleanups()
                self.setUp()

    def test_idle_failed_release_is_retried_after_a_delay(self):
        w = self.idle_window()
        w.advance(31)
        self.assertEqual(w.started_jobs, ["down"])
        w.done(1)
        w.advance(4)
        self.assertEqual(w.started_jobs, ["down"])
        w.advance(2)
        self.assertEqual(w.started_jobs, ["down", "down"])
        # Si vuelve el uso externo durante la espera, ya no se reintenta.
        w.status = {"utilization": 90}
        w.done(1)
        w.advance(60)
        self.assertEqual(w.started_jobs, ["down", "down"])

    def test_idle_cancelled_release_restarts_the_full_wait(self):
        w = self.idle_window()
        w.advance(31)
        w.cancelled = True
        w.done(1)
        w.cancelled = False
        w.advance(29)
        self.assertEqual(w.started_jobs, ["down"])
        w.advance(3)
        self.assertEqual(w.started_jobs, ["down", "down"])

    def test_idle_without_readings_waits_but_not_forever(self):
        for status in (None, {"utilization": None}, {"utilization": "[N/A]"}, {"utilization": "nan"}):
            with self.subTest(status=status):
                w = self.idle_window()
                w.status = status
                w.advance(44)
                self.assertEqual(w.started_jobs, [])
                w.advance(2)
                self.assertEqual(w.started_jobs, ["down"])
                self.doCleanups()
                self.setUp()

    def test_idle_recovered_reading_prevents_blind_release(self):
        w = self.idle_window()
        w.status = None
        w.advance(35)
        w.status = {"utilization": 70}
        w.advance(60)
        self.assertEqual(w.started_jobs, [])

    def test_idle_wait_starts_when_a_long_job_ends(self):
        w = self.idle_window()
        w.job = "up"
        w.advance(40)
        with patch.object(cli, "load_state", return_value=self.state.return_value):
            w.done(0)
        w.advance(5)
        self.assertEqual(w.started_jobs, [])
        w.advance(28)
        self.assertEqual(w.started_jobs, ["down"])

    def test_page_zero_only_polls_the_vm_when_auto_release_is_on(self):
        w = self.idle_window(0)
        w.set_idle_shutdown(0)
        w.advance(5)
        cli.run_remote.assert_not_called()

    def test_has_hf_token_uses_keyring_fallback(self):
        w = self.window()
        with patch.object(studio.cli, "_local_hf_token", return_value="hf_from_keyring"):
            self.assertTrue(w._has_hf_token())
        with patch.object(studio.cli, "_local_hf_token", return_value=""):
            self.assertFalse(w._has_hf_token())
        with patch.object(studio.cli, "_local_hf_token", side_effect=cli.ToolError("bad")):
            self.assertFalse(w._has_hf_token())


if __name__ == "__main__":
    unittest.main()
