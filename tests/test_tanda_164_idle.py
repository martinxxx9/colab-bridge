"""Autoliberacion por inactividad: lecturas invalidas, uso externo a ciegas y entrada real."""
import json
import os
import tempfile
import threading
import time
import types
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import colab_t3 as cli

if find_spec("PySide6"):
    import studio
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QKeyEvent, QWheelEvent
    from PySide6.QtTest import QTest

KEY = "fixture-key"
INVALID = (101, "250", -1, "-5", float("nan"), "nan", "inf", None, "[N/A]", "—")


def slots(task=7, decoded=20, busy=False):
    """Respuesta de /slots con la forma de llama.cpp b13335/b13489."""
    return [{"id": 0, "n_ctx": 4096, "is_processing": False},
            {"id": 1, "n_ctx": 4096, "is_processing": busy, "id_task": task,
             "n_prompt_tokens": 50, "n_prompt_tokens_processed": 50, "n_prompt_tokens_cache": 0,
             "next_token": [{"has_next_token": busy, "n_decoded": decoded}]}]


def vllm_metrics(prompt=10.0, generated=20.0, http=1.0):
    labels = '{engine="0",model_name="m"}'
    return "\n".join((
        "# TYPE vllm:prompt_tokens_total counter",
        f"vllm:prompt_tokens_total{labels} {prompt}",
        f"vllm:prompt_tokens_created{labels} {time.time()}",
        f"vllm:generation_tokens_total{labels} {generated}",
        f'http_requests_total{{handler="/v1/models"}} {http}'))


@unittest.skipUnless(find_spec("PySide6"), "PySide6 not installed")
class IdleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1"))
        self.saved = {"active": True, "session": "test", "api_key": KEY, "backend": "llamacpp",
                      "tunnel_url": "http://127.0.0.1:18080/v1", "alias": "m",
                      "resolved_model_id": "m", "display_name": "M", "repo": "a/b",
                      "model_file": "b.gguf", "context": 4096, "output": 512}
        self.enterContext(patch.object(cli, "load_state", side_effect=lambda *a, **k: dict(self.saved)))
        self.enterContext(patch.object(studio.Studio, "poll"))
        # El servidor simulado: health y respuesta de /slots o /metrics.
        self.health, self.signal = 200, (200, slots(), "")
        self.requests = []

        def http_json(url, api_key=None, timeout=6, **_kwargs):
            self.assertLessEqual(timeout, 10)
            self.assertNotIn(KEY, url)
            self.requests.append(url.rsplit("/", 1)[-1])
            if url.endswith("/health"):
                return self.health, None, ""
            self.assertEqual(api_key, KEY)
            return self.signal() if callable(self.signal) else self.signal

        self.enterContext(patch.object(cli, "http_json", side_effect=http_json))

    def window(self):
        w = studio.Studio()
        w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        w.show()
        self.addCleanup(w.hide)
        with patch.object(w, "background"):
            w.startup()
        w.timer.stop()
        w.tasks.clear()
        w._state_loaded = True
        w.session = "test"
        w.pending = True
        w.info = {"gpu_name": "T4", "vram_gib": 15.0, "free_gib": 10.0}
        return w

    def idle_window(self, inline=True):
        """Ventana a 30 min, reloj simulado, sin lecturas de GPU y `run` anotado."""
        w = self.window()
        clock = self.clock = [time.monotonic()]
        self.enterContext(patch.object(studio.time, "monotonic", side_effect=lambda: clock[0]))
        w.set_idle_shutdown(30)
        w.started_jobs = []

        def run(args):
            w.started_jobs.append(args)
            w.job = args[0]

        self.enterContext(patch.object(w, "run", side_effect=run))
        self.reading = None
        if inline:
            def background(kind, fn):
                w.tasks.add(kind)
                w.result(kind, fn())
            self.enterContext(patch.object(w, "background", side_effect=background))
        return w

    def advance(self, w, minutes):
        for _ in range(int(minutes * 6)):
            self.clock[0] += 10
            if self.reading is not None:
                w._note_gpu_reading({"utilization": self.reading})
            w._check_idle_shutdown()

    # ------------------------------------------------------------ utilizacion
    def test_utilization_accepts_only_finite_percentages(self):
        for value in INVALID:
            self.assertIsNone(studio.valid_utilization(value), value)
        for value, expected in ((0, 0), ("0", 0), ("42", 42), (100, 100)):
            self.assertEqual(studio.valid_utilization(value), expected)

    def test_invalid_reading_is_neither_activity_nor_fresh(self):
        w = self.window()
        w.last_activity_at = 1.0
        for value in INVALID:
            w._note_gpu_reading({"utilization": value})
            self.assertEqual(w.last_activity_at, 1.0, value)
            self.assertIsNone(w.gpu_read_at, value)

    def test_invalid_readings_do_not_block_the_release(self):
        self.health = None
        for value in (101, 65535, -1, "nan"):
            with self.subTest(value=value):
                w = self.idle_window()
                self.reading = value
                self.advance(w, 44)
                self.assertEqual(w.started_jobs, [])
                self.advance(w, 2)
                self.assertEqual([job[0] for job in w.started_jobs], ["down"])
                self.doCleanups()
                self.setUp()

    def test_vm_menu_hides_an_invalid_utilization(self):
        w = self.window()
        w.update_vm({"utilization": "42"})
        self.assertIn("42 %", w.vm_rows["GPU"][0].text())
        for value in (900, -1, "nan"):
            w.update_vm({"utilization": value})
            self.assertNotIn("%", w.vm_rows["GPU"][0].text())

    # ------------------------------------------------------------- a ciegas
    def test_blind_with_recent_requests_is_not_released_until_they_stop(self):
        w = self.idle_window()
        for task in range(12):
            self.signal = (200, slots(task), "")
            self.advance(w, 20)
            self.assertEqual(w.started_jobs, [])
        self.advance(w, 80)
        self.assertEqual([job[0] for job in w.started_jobs], ["down"])

    def test_blind_long_generation_counts_as_use(self):
        w = self.idle_window()
        for step in range(12):
            self.signal = (200, slots(decoded=step, busy=True), "")
            self.advance(w, 10)
        self.assertEqual(w.started_jobs, [])

    def test_blind_stuck_slot_does_not_disable_the_release(self):
        w = self.idle_window()
        self.signal = (200, slots(busy=True), "")
        self.advance(w, 46)
        self.assertEqual([job[0] for job in w.started_jobs], ["down"])

    def test_blind_vllm_uses_token_counters(self):
        self.saved["backend"] = "vllm"
        polls = iter(range(10_000))
        self.signal = lambda: (200, None, vllm_metrics(http=next(polls)))
        w = self.idle_window()
        self.advance(w, 40)
        # Un cliente externo genera tokens: se conserva la GPU otra espera completa.
        self.signal = lambda: (200, None, vllm_metrics(generated=99.0, http=next(polls)))
        self.advance(w, 34)
        self.assertEqual(w.started_jobs, [])
        # Los contadores HTTP de los propios sondeos no cuentan como uso.
        self.advance(w, 18)
        self.assertEqual([job[0] for job in w.started_jobs], ["down"])
        self.assertNotIn("slots", self.requests)

    def test_blind_without_requests_is_released_after_the_grace(self):
        w = self.idle_window()
        self.advance(w, 29)
        self.assertEqual(self.requests, [])  # Solo se pregunta cerca de liberar.
        self.advance(w, 15)
        self.assertEqual(w.started_jobs, [])
        self.advance(w, 2)
        self.assertEqual([job[0] for job in w.started_jobs], ["down"])
        self.assertLessEqual(self.requests.count("slots"), 4)

    def test_blind_without_response_is_released_after_the_grace(self):
        self.health = None
        w = self.idle_window()
        self.advance(w, 44)
        self.assertEqual(w.started_jobs, [])
        self.advance(w, 2)
        self.assertEqual([job[0] for job in w.started_jobs], ["down"])
        self.assertNotIn("slots", self.requests)

    def test_blind_unknown_signal_waits_longer_but_not_forever(self):
        for signal in ((501, {"error": {}}, ""), (401, None, ""), (None, None, "timeout"),
                       (200, {"error": 1}, ""), (200, [], "")):
            with self.subTest(signal=signal):
                w = self.idle_window()
                self.signal = signal
                self.advance(w, 88)
                self.assertEqual(w.started_jobs, [])
                self.advance(w, 3)
                self.assertEqual([job[0] for job in w.started_jobs], ["down"])
                self.doCleanups()
                self.setUp()

    def test_fresh_readings_never_query_the_endpoint(self):
        w = self.idle_window()
        self.reading = 0
        self.advance(w, 31)
        self.assertEqual([job[0] for job in w.started_jobs], ["down"])
        self.assertEqual(self.requests, [])

    def test_endpoint_of_another_session_is_not_queried(self):
        self.assertEqual(studio.endpoint_activity("other"), ("down", None))
        self.saved["tunnel_url"] = None
        self.assertEqual(studio.endpoint_activity("test"), ("down", None))
        self.assertEqual(self.requests, [])

    def test_mark_never_carries_the_key(self):
        verdict, mark = studio.endpoint_activity("test")
        self.assertEqual(verdict, "ok")
        self.assertNotIn(KEY, json.dumps(mark))

    def test_probe_from_a_previous_session_is_ignored(self):
        w = self.idle_window()
        jobs = []
        with patch.object(w, "background", side_effect=lambda kind, fn: jobs.append((kind, fn))):
            for change in (w._new_session_epoch, lambda: setattr(w, "session", "new")):
                w._idle_mark = ("old",)
                w._probe_idle_endpoint(self.clock[0])
                kind, read = jobs.pop()
                data = read()
                change()
                w._idle_mark = ("old",)
                before = w.last_activity_at
                self.clock[0] += 60
                w.result(kind, data)
                self.assertEqual(w.last_activity_at, before)
                self.assertEqual(w._idle_mark, ("old",))
                self.assertEqual(w._idle_verdict, "")
                w.session = "test"
        # Con la misma sesion, el mismo resultado si habria contado.
        w._idle_mark = ("old",)
        w._probe_idle_endpoint(self.clock[0])
        before = w.last_activity_at
        w._idle_mark = ("old",)
        self.clock[0] += 60
        w._note_idle_probe(((w.session, w._session_epoch, before), ("ok", ("new",))))
        self.assertGreater(w.last_activity_at, before)

    def test_probe_runs_off_the_ui_thread_and_blocks_the_release_meanwhile(self):
        w = self.idle_window(inline=False)
        release, seen = threading.Event(), []
        self.addCleanup(release.set)

        def signal():
            seen.append(threading.current_thread())
            release.wait(10)
            return 200, slots(), ""

        self.signal = signal
        self.clock[0] += 31 * 60
        w._check_idle_shutdown()
        thread = w.task_threads["idle-probe"]
        self.clock[0] += 16 * 60
        w._check_idle_shutdown()
        self.assertEqual(w.started_jobs, [])
        release.set()
        thread.join(10)
        self.assertEqual(seen, [thread])
        self.assertIsNot(thread, threading.current_thread())

    # -------------------------------------------------------- entrada del usuario
    def test_click_key_and_wheel_count_as_activity(self):
        w = self.window()
        window = w.windowHandle()
        corner = QPoint(2, 2)
        actions = {
            "click": lambda: QTest.mouseClick(window, studio.Qt.LeftButton, studio.Qt.NoModifier, corner),
            "key": lambda: QTest.keyClick(window, studio.Qt.Key_Shift),
            "wheel": lambda: QTest.wheelEvent(window, QPointF(corner), QPoint(0, 120)),
        }
        for name, action in actions.items():
            with self.subTest(name):
                w.last_activity_at = 1.0
                action()
                self.assertGreater(w.last_activity_at, 1.0)

    def test_input_in_an_app_dialog_counts(self):
        w = self.window()
        dialog = studio.QDialog(w)
        dialog.setAttribute(studio.Qt.WA_DontShowOnScreen)
        dialog.show()
        self.addCleanup(dialog.close)
        self.app.focusWindowChanged.emit(dialog.windowHandle())
        w.last_activity_at = 1.0
        QTest.mouseClick(dialog.windowHandle(), studio.Qt.LeftButton, studio.Qt.NoModifier, QPoint(2, 2))
        self.assertGreater(w.last_activity_at, 1.0)

    def test_timers_repaints_moves_and_synthetic_events_do_not_count(self):
        w = self.window()
        window = w.windowHandle()
        w.last_activity_at = 1.0
        fired = []
        studio.QTimer.singleShot(0, lambda: fired.append(w.tick()))
        QTest.mouseMove(window, QPoint(5, 5))
        w.repaint()
        self.app.sendEvent(window, QKeyEvent(studio.QEvent.Type.KeyPress, studio.Qt.Key_A,
                                             studio.Qt.NoModifier, "a"))
        self.app.sendEvent(window, QWheelEvent(
            QPointF(2, 2), QPointF(2, 2), QPoint(), QPoint(0, 120), studio.Qt.NoButton,
            studio.Qt.NoModifier, studio.Qt.NoScrollPhase, False))
        QTest.qWait(30)
        self.assertTrue(fired)
        self.assertEqual(w.last_activity_at, 1.0)

    def test_input_restarts_the_whole_wait(self):
        w = self.idle_window()
        self.advance(w, 40)
        w.eventFilter(None, types.SimpleNamespace(
            type=lambda: studio.QEvent.Type.KeyPress, spontaneous=lambda: True))
        self.advance(w, 44)
        self.assertEqual(w.started_jobs, [])
        self.advance(w, 2)
        self.assertEqual([job[0] for job in w.started_jobs], ["down"])


if __name__ == "__main__":
    unittest.main()
