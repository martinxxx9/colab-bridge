"""Auditoria 1.6.3: resultados de tareas, estados de sesion y panel de Studio."""
import os
import sys
import tempfile
import time
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if find_spec("PySide6"):
    import models
    import studio


@unittest.skipUnless(find_spec("PySide6"), "PySide6 no instalado")
class StudioSesionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.dict(os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1"))
        self.saved = {}
        self.load = self.enterContext(mock.patch.object(
            studio.cli, "load_state", side_effect=lambda *a, **k: dict(self.saved)))
        self.save = self.enterContext(mock.patch.object(studio.cli, "save_state"))
        self.enterContext(mock.patch.object(studio.Studio, "poll"))
        self.enterContext(mock.patch.object(studio.Studio, "background"))
        self.enterContext(mock.patch.object(studio, "notification_sound"))

    def window(self, page=0):
        w = studio.Studio()
        w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        w.show()
        self.addCleanup(w.hide)
        self.addCleanup(w.timer.stop)
        w.pending = False
        if page:
            w.info = {"gpu_name": "T4", "vram_gib": 15.0, "free_gib": 14.0}
            w.pending = True
            w.show_page(page)
        return w

    def finish(self, w, job, buffer=""):
        w.job, w.cancelled, w.buffer = job, False, buffer
        w.done(0)

    def test_reserve_ignores_start_time_of_a_previous_vm(self):
        w = self.window()
        self.saved = {"session": w.session, "session_started_at": time.time() - 9 * 3600}
        self.finish(w, "reserve", 'GPU_INFO={"gpu_name": "T4", "uptime_seconds": 120}\n')
        self.assertLess(time.monotonic() - w.started, 600)

    def test_reserve_keeps_start_time_of_the_reused_vm(self):
        w = self.window()
        self.saved = {"session": w.session, "session_started_at": time.time() - 3600}
        self.finish(w, "reserve", 'GPU_INFO={"gpu_name": "T4", "uptime_seconds": 3700}\n')
        self.assertGreater(time.monotonic() - w.started, 3500)

    def test_lost_vm_forgets_its_start_time_without_the_keyring(self):
        w = self.window(page=1)
        self.saved = {"session": w.session, "active": True, "secure": True,
                      "session_started_at": time.time() - 3600}
        w.session_started_at = self.saved["session_started_at"]
        w._mark_vm_lost()
        self.assertIsNone(w.session_started_at)
        self.assertNotIn("session_started_at", self.save.call_args.args[0])
        self.assertEqual(self.save.call_args.kwargs, {"persist_secret": False})
        for call in self.load.call_args_list:
            self.assertEqual(call.kwargs, {"resolve_credentials": False})

    def test_benchmark_finishing_after_leaving_the_dashboard(self):
        w = self.window(page=2)
        w.connection = {"tunnel_url": "http://127.0.0.1:1/v1", "alias": "m"}
        w.run_benchmark()
        w.change_model()
        w.result("benchmark", {"decode_tok_s": 12.0})
        w.tasks.add("benchmark")
        self.assertTrue(w._expire_task("benchmark"))

    def test_results_of_the_previous_model_are_dropped(self):
        w = self.window(page=2)
        w.connection = {"tunnel_url": "http://127.0.0.1:1/v1", "alias": "old",
                        "resolved_model_id": "old"}
        w.chat()
        self.addCleanup(w.chat_dialog.close)
        w.chat_question.setText("hola")
        w.chat_send.click()
        w.run_benchmark()
        self.finish(w, "up")
        w.result("chat", ("respuesta vieja", 9.0))
        w.result("benchmark", {"decode_tok_s": 12.0})
        self.assertEqual(w.transcript, [])
        self.assertIsNone(w._last_benchmark)
        self.assertNotIn("respuesta vieja", w.history.toPlainText())
        self.assertTrue(w.chat_send.isEnabled())
        self.assertTrue(w.benchmark_btn.isEnabled())

    def test_reconnect_with_new_url_refreshes_the_dashboard(self):
        self.saved = {"tunnel_url": "https://old.trycloudflare.com/v1"}
        w = self.window(page=2)
        self.saved = {"tunnel_url": "https://new.trycloudflare.com/v1"}
        self.finish(w, "reconnect")
        self.assertEqual(w.connection["tunnel_url"], self.saved["tunnel_url"])

    def test_language_change_keeps_the_server_down_retry(self):
        w = self.window(page=2)
        w._show_server_down({"server_running": False, "gpu_name": "T4"})
        w.set_language("es")
        self.assertFalse(w.alert.isHidden())
        self.assertFalse(w.alert_retry.isHidden())
        self.assertIn("detenido", w.server_label.text())

    def test_selection_hint_uses_the_chosen_kv_cache(self):
        w = self.window(page=1)
        w.kv_cache.setCurrentIndex(w.kv_cache.findData("q4_0"))
        model = models.Model("M", "a/b", "b.gguf", "Código", 5.0, 100, 131072)
        w.choose(0, model, 32768)
        self.assertIn(f"{model.memory(32768, True, kv_cache='q4_0'):.1f} GiB", w.hint.text())


if __name__ == "__main__":
    unittest.main()
