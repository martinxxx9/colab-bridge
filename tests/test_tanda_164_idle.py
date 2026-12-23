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


def vllm_metrics(prompt=10.0, generated=20.0, http=1.0, running=0.0):
    labels = '{engine="0",model_name="m"}'
    return "\n".join((
        "# TYPE vllm:prompt_tokens_total counter",
        f"vllm:prompt_tokens_total{labels} {prompt}",
        f"vllm:prompt_tokens_created{labels} {time.time()}",
        f"vllm:generation_tokens_total{labels} {generated}",
        f"vllm:num_requests_running{labels} {running}",
        f'http_requests_total{{handler="/v1/models"}} {http}'))


@unittest.skipUnless(find_spec("PySide6"), "PySide6 not installed")
class IdleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])
        home = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.enterClassContext(patch.dict(os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1"))
        cls.enterClassContext(patch.object(studio.Studio, "poll"))
        # Una sola ventana para toda la clase: crear una por test encarece la suite.
        with patch.object(cli, "load_state", return_value={}), \
                patch.object(studio.Studio, "background"):
            cls.studio = w = studio.Studio()
            w.setAttribute(studio.Qt.WA_DontShowOnScreen)
            w.show()
            w.startup()
        w.timer.stop()
        cls.addClassCleanup(cls.destroy, w)

    @classmethod
    def destroy(cls, widget):
        widget.hide()
        widget.deleteLater()
        cls.app.sendPostedEvents(widget, studio.QEvent.Type.DeferredDelete)

    def setUp(self):
        self.saved = {"active": True, "session": "test", "api_key": KEY, "backend": "llamacpp",
                      "tunnel_url": "http://127.0.0.1:18080/v1", "alias": "m",
                      "resolved_model_id": "m", "display_name": "M", "repo": "a/b",
                      "model_file": "b.gguf", "context": 4096, "output": 512}
        self.enterContext(patch.object(cli, "load_state", side_effect=lambda *a, **k: dict(self.saved)))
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
        """La ventana compartida, como recien conectada a la sesion `test`."""
        w = self.studio
        w.job = None
        w.tasks.clear()
        w.task_started.clear()
        w._state_loaded = True
        w.session, w.pending = "test", True
        w.info = {"gpu_name": "T4", "vram_gib": 15.0, "free_gib": 10.0}
        w.gpu_read_at = None
        w.set_idle_shutdown(0)
        w._new_session_epoch()
        return w

    def idle_window(self, inline=True):
        """Ventana a 30 min, reloj simulado, sin lecturas de GPU y `run` anotado."""
        w = self.window()
        clock = self.clock = [time.monotonic()]
        self.enterContext(patch.object(studio.time, "monotonic", lambda: clock[0]))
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

    def advance(self, w, minutes, step=10.0):
        for _ in range(int(minutes * 60 / step)):
            self.clock[0] += step
            if self.reading is not None:
                w._note_gpu_reading({"utilization": self.reading})
            w._check_idle_shutdown()

    def serve_until(self, w, requests, end, step=1.002):
        """Avanza hasta el minuto `end` con una peticion corta en cada minuto dado.

        Devuelve el minuto en que se libero la GPU, o None.
        """
        start, begun = self.clock[0], w.last_activity_at
        self.assertEqual(start, begun)
        self.signal = lambda: (200, slots(sum(
            at * 60 <= self.clock[0] - start for at in requests)), "")
        while self.clock[0] - start < end * 60:
            self.clock[0] += step
            if w._check_idle_shutdown():
                return (self.clock[0] - start) / 60
        return None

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
        for value in (101, 65535, -1, "nan"):
            with self.subTest(value=value):
                self.health = None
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
        self.advance(w, 44)
        self.assertEqual(w.started_jobs, [])
        # Los contadores HTTP de los propios sondeos no cuentan como uso.
        self.advance(w, 8)
        self.assertEqual([job[0] for job in w.started_jobs], ["down"])
        self.assertNotIn("slots", self.requests)

    def test_blind_vllm_request_without_tokens_yet_counts(self):
        self.saved["backend"] = "vllm"
        self.signal = (200, None, vllm_metrics())
        w = self.idle_window()
        self.advance(w, 44)
        self.signal = (200, None, vllm_metrics(running=1.0))
        self.advance(w, 40)
        self.assertEqual(w.started_jobs, [])
        # Una peticion atascada, sin avanzar, no la retiene para siempre.
        self.advance(w, 12)
        self.assertEqual([job[0] for job in w.started_jobs], ["down"])

    def test_blind_without_requests_is_released_after_the_grace(self):
        w = self.idle_window()
        self.advance(w, 44)
        self.assertEqual(w.started_jobs, [])
        self.advance(w, 2)
        self.assertEqual([job[0] for job in w.started_jobs], ["down"])
        # Una consulta cada 5 min y la ultima con el margen ya vencido.
        self.assertLessEqual(self.requests.count("slots"), 11)

    def test_real_ticks_without_use_release_right_after_the_grace(self):
        w = self.idle_window()
        released = self.serve_until(w, [], 60)
        self.assertGreaterEqual(released, 45)
        self.assertLess(released, 45.2)

    def test_work_started_during_the_last_minutes_is_seen_with_real_ticks(self):
        for start in (41, 44.9):
            with self.subTest(start=start):
                w = self.idle_window()
                begin = self.clock[0]

                def signal(begin=begin, start=start):
                    elapsed = self.clock[0] - begin - start * 60
                    return 200, slots(8, int(elapsed), True) if elapsed >= 0 else slots(), ""

                self.signal = signal
                self.advance(w, 90, step=1.002)
                self.assertEqual(w.started_jobs, [])
                self.doCleanups()
                self.setUp()

    def test_request_before_the_idle_limit_is_remembered(self):
        for request in (110, 119.9):
            with self.subTest(request=request):
                w = self.idle_window()
                w.set_idle_shutdown(120)
                released = self.serve_until(w, [request], 300)
                self.assertGreaterEqual(released, request + 120 + 15)
                self.assertLess(released, request + 120 + 15 + 6)
                self.doCleanups()
                self.setUp()

    def test_request_every_25_minutes_keeps_a_30_minute_wait_alive(self):
        w = self.idle_window()
        requests = list(range(25, 301, 25))
        released = self.serve_until(w, requests, 400)
        self.assertGreaterEqual(released, 300 + 45)
        self.assertLess(released, 300 + 45 + 6)

    def test_first_sample_is_only_a_reference(self):
        w = self.idle_window()
        before = w.last_activity_at
        self.advance(w, 1)
        self.assertEqual(self.requests.count("slots"), 1)
        self.assertEqual(w.last_activity_at, before)

    def test_click_during_a_probe_does_not_forget_the_work(self):
        w = self.idle_window()
        self.advance(w, 1)
        self.signal = (200, slots(task=8), "")
        jobs = []
        with patch.object(w, "background", side_effect=lambda kind, fn: jobs.append(fn)):
            w._probe_idle_endpoint(self.clock[0])
        self.clock[0] += 1
        w.mark_activity()
        self.clock[0] += 5
        w.result("idle-probe", jobs[0]())
        self.assertEqual(w.last_activity_at, self.clock[0])

    def test_hung_probe_only_delays_the_release_a_bounded_time(self):
        w = self.idle_window(inline=False)
        stop, threads = threading.Event(), []
        self.addCleanup(self.app.processEvents)
        self.addCleanup(lambda: [thread.join(10) for thread in threads])
        self.addCleanup(stop.set)

        def signal():
            threads.append(threading.current_thread())
            stop.wait(30)
            return 200, slots(), ""

        self.signal = signal
        start = self.clock[0]
        while not w.started_jobs and self.clock[0] - start < 3 * 3600:
            self.clock[0] += 1.002
            w.tick()
        minutes = (self.clock[0] - start) / 60
        self.assertGreaterEqual(minutes, 45)
        self.assertLess(minutes, 48)
        self.assertGreater(len(threads), 1)

    def test_failed_release_is_retried_after_a_new_probe(self):
        w = self.idle_window()
        self.advance(w, 46)
        self.assertEqual(len(w.started_jobs), 1)
        w.done(1)
        self.signal = (200, slots(task=8), "")
        self.advance(w, 40)
        self.assertEqual(len(w.started_jobs), 1)
        self.advance(w, 12)
        self.assertEqual(len(w.started_jobs), 2)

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
        before = w.last_activity_at
        self.clock[0] += 60
        w._note_idle_probe(((w.session, w._session_epoch), ("ok", ("new",))))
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
        self.app.processEvents()  # Entrega el resultado: no debe llegar a otro test.
        self.assertNotIn("idle-probe", w.tasks)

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
        self.addCleanup(self.destroy, dialog)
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
