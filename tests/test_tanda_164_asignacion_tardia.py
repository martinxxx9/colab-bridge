"""Una VM que Colab asigna tarde, tras un fallo o una cancelacion, no queda oculta."""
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
    import shiboken6
    import studio
    from PySide6.QtCore import QCoreApplication, QEvent

RESERVE = ["reserve", "--gpu", "T4", "--max-wait", "3h"]
UP_NEW = ["up", "--gpu", "T4", "--test-tools"]
UP_EXISTING = ["up", "--existing", "--test-tools"]
OLD_GPU = {"gpu_name": "T4", "vram_gib": 15, "free_gib": 14, "server_running": False}


@unittest.skipUnless(find_spec("PySide6"), "PySide6 no instalado")
class AsignacionTardiaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.dict(os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1"))
        self.enterContext(mock.patch.object(studio.cli, "load_state",
                                            side_effect=lambda *a, **k: {}))
        self.enterContext(mock.patch.object(studio.cli, "save_state"))
        self.enterContext(mock.patch.object(studio.Studio, "poll"))
        self.background = self.enterContext(mock.patch.object(studio.Studio, "background"))
        self.enterContext(mock.patch.object(studio, "notification_sound"))
        self.enterContext(mock.patch.object(studio.threading, "Thread"))
        # Cada Studio() reaplica el estilo a todos los widgets vivos del proceso,
        # tambien los de otros archivos: segundos por ventana, y aqui no se mira el tema.
        self.enterContext(mock.patch.object(studio.Studio, "apply_theme"))

    def window(self):
        w = studio.Studio()
        self.addCleanup(self.destroy, w)
        w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        w.show()
        w.timer.stop()
        w.save_preference("reserved", False)
        w.pending = False
        return w

    def destroy(self, w):
        """Borra la ventana de verdad: oculta seguiria encareciendo el resto de la suite."""
        w.hide()
        w.deleteLater()
        QCoreApplication.sendPostedEvents(w, QEvent.DeferredDelete)
        self.assertFalse(shiboken6.isValid(w))

    def failed(self, w, args=RESERVE, cancelled=False):
        w.run(args)
        w.cancelled, w.buffer = cancelled, "ERROR: fallo"
        w.done(1)

    def recheck(self, w, answer):
        """Vence la espera, comprueba que se consulta y entrega la respuesta."""
        before = self.probes()
        w._check_unconfirmed_reservation(w._recheck_at + 1)
        self.assertEqual(self.probes(), before + 1)
        w.result("probe", answer)

    def finish(self, w):
        for _ in studio.RESERVATION_RECHECK_DELAYS:
            self.recheck(w, {})

    def probes(self):
        return sum(call.args[0] == "probe" for call in self.background.call_args_list)

    def reserved(self, w):
        return studio.pref_bool(w.prefs, "reserved", False)

    def assertUnconfirmed(self, w, args=RESERVE):
        self.assertFalse(w.alert.isHidden())
        self.assertFalse(w.alert_retry.isHidden())
        self.assertEqual(w._retry_args, args)
        self.assertTrue(self.reserved(w))
        self.assertGreater(w._recheck_at, 0)

    def assertFinished(self, w):
        self.assertTrue(w.alert.isHidden())
        self.assertTrue(w.alert_retry.isHidden())
        self.assertFalse(self.reserved(w))
        self.assertFalse(w.has_gpu())
        self.assertEqual(w._recheck_at, 0)
        before = self.probes()
        w._check_unconfirmed_reservation(time.monotonic() + 10 ** 6)
        self.assertEqual(self.probes(), before)

    def assertLateVm(self, w):
        self.assertTrue(w.pending)
        self.assertTrue(self.reserved(w))
        self.assertTrue(w.release.isEnabled())
        self.assertFalse(w.vm.isHidden())
        # En la lista de modelos el sondeo repinta la ayuda; el aviso se queda.
        shown = w.alert.text() + w.hint.text()
        self.assertIn(w.session, shown)
        self.assertIn("Release GPU", shown)
        self.assertEqual(w._recheck_at, 0)
        self.assertFalse(w._late_assignment)

    def test_first_negative_keeps_warning_and_retry(self):
        for cancelled in (False, True):
            with self.subTest(cancelled=cancelled):
                w = self.window()
                self.failed(w, cancelled=cancelled)
                w.result("probe", {})
                self.assertUnconfirmed(w)
                self.assertIn("might still be active", w.alert.text())
                self.assertIn("could still be assigned", w.hint.text())

    def test_series_backs_off_and_ends(self):
        w = self.window()
        self.failed(w)
        waits = []
        with mock.patch.object(studio.time, "monotonic", return_value=1000.0):
            w.result("probe", {})
            for _ in studio.RESERVATION_RECHECK_DELAYS:
                self.assertUnconfirmed(w)
                waits.append(w._recheck_at - 1000.0)
                w._probe_reason = "recheck"
                w.result("probe", {})
        self.assertEqual(tuple(waits), studio.RESERVATION_RECHECK_DELAYS)
        self.assertEqual(waits, sorted(set(waits)))
        self.assertGreaterEqual(sum(waits), 180)
        self.assertFinished(w)
        self.assertIn("No active Colab VM", w.hint.text())

    def test_vm_found_in_a_later_check_is_visible(self):
        for negatives in (1, 2):
            with self.subTest(negatives=negatives):
                w = self.window()
                self.failed(w, cancelled=True)
                w.result("probe", {})
                for _ in range(negatives - 1):
                    self.recheck(w, {})
                self.recheck(w, {w.session: {"hardware": "A100"}})
                self.assertLateVm(w)
                self.assertFalse(w.alert.isHidden())
                self.assertIn("Release GPU", w.alert.text())

    def test_up_that_reserves_starts_the_series(self):
        for cancelled in (False, True):
            with self.subTest(cancelled=cancelled):
                w = self.window()
                self.failed(w, UP_NEW, cancelled)
                w.result("probe", {})
                self.assertUnconfirmed(w, UP_NEW)
                self.recheck(w, {w.session: {}})
                self.assertLateVm(w)

    def test_up_on_existing_vm_does_not_start_the_series(self):
        w = self.window()
        self.failed(w, UP_EXISTING)
        self.assertEqual(w._recheck_at, 0)
        w.result("probe", {})
        self.assertFinished(w)

        w = self.window()
        w.info = dict(OLD_GPU)
        w.show_page(1)
        self.failed(w, UP_EXISTING)
        w.result("probe", {})
        self.assertEqual(w.page, 0)
        self.assertIsNone(w.info)
        self.assertFinished(w)

    def test_other_page_keeps_checking_and_shows_the_late_vm(self):
        w = self.window()
        w.info = dict(OLD_GPU)
        w.show_page(1)
        self.failed(w, UP_NEW)
        w.result("probe", {})
        self.assertEqual(w.page, 1)
        self.assertUnconfirmed(w, UP_NEW)
        self.recheck(w, {w.session: {}})
        self.assertEqual(w.page, 1)
        self.assertLateVm(w)
        self.assertFalse(w.alert.isHidden())
        # Los datos eran de la VM anterior: se leen de nuevo en el siguiente sondeo.
        self.assertFalse(w.info)
        self.assertEqual(w.next_poll, 0)

    def test_stale_info_on_gpu_page_keeps_checking(self):
        w = self.window()
        w.info = dict(OLD_GPU)
        self.failed(w)
        w.result("probe", None)
        self.assertUnconfirmed(w)
        self.recheck(w, {})
        self.assertUnconfirmed(w)
        self.finish(w)
        self.assertIsNone(w.info)
        self.assertFinished(w)

    def test_other_page_is_cleaned_after_the_last_negative(self):
        w = self.window()
        w.info = dict(OLD_GPU)
        w.show_page(1)
        self.failed(w, UP_NEW)
        w.result("probe", {})
        self.finish(w)
        self.assertEqual(w.page, 0)
        self.assertIsNone(w.info)
        self.assertFinished(w)

    def test_unanswered_checks_do_not_confirm(self):
        w = self.window()
        self.failed(w)
        w.result("probe", {})
        for _ in range(len(studio.RESERVATION_RECHECK_DELAYS) + 2):
            self.recheck(w, None)
            self.assertUnconfirmed(w)
        self.finish(w)
        self.assertFinished(w)

    def test_unanswered_checks_stop_without_forgetting_the_reservation(self):
        w = self.window()
        self.failed(w)
        w.result("probe", None)
        for _ in range(studio.RESERVATION_MAX_UNANSWERED):
            self.recheck(w, None)
        before = self.probes()
        w._check_unconfirmed_reservation(w._recheck_at + 1)
        self.assertEqual(self.probes(), before)
        self.assertEqual(w._recheck_at, 0)
        self.assertFalse(w.alert.isHidden())
        self.assertFalse(w.alert_retry.isHidden())
        self.assertTrue(self.reserved(w))

    def test_lost_first_check_is_repeated(self):
        w = self.window()
        self.failed(w)
        w.run(["login"])
        w.result("probe", {})  # llega con otro trabajo en curso: se ignora
        w._check_unconfirmed_reservation(w._recheck_at + 1)
        self.assertEqual(self.probes(), 1)
        w.done(0)
        self.recheck(w, {})
        self.assertUnconfirmed(w)

    def test_warning_returns_after_other_actions(self):
        w = self.window()
        self.failed(w)
        w.result("probe", {})
        w.show_page(0)
        self.assertTrue(w.alert.isHidden())
        w.tick()
        self.assertUnconfirmed(w)
        w.run(["status"])
        w.done(0)
        w.tick()
        self.assertUnconfirmed(w)

    def test_new_user_action_cancels_the_series(self):
        for args in (RESERVE, ["down", "--session", "x"]):
            with self.subTest(args=args):
                w = self.window()
                self.failed(w)
                w.result("probe", {})
                w.run(args)
                self.assertEqual((w._recheck_at, w._recheck_negatives, w._late_assignment),
                                 (0, 0, False))
                w.done(0 if args[0] == "down" else 1)
        w = self.window()
        self.failed(w)
        w.result("probe", {})
        w.close()
        self.assertFalse(w._late_assignment)
        self.assertEqual(w._recheck_at, 0)
        self.assertTrue(self.reserved(w))

    def test_changing_session_cancels_the_series(self):
        w = self.window()
        self.failed(w)
        w.result("probe", {})
        w.result("state", {"session": "otra"})
        self.assertEqual(w.session, "otra")
        self.assertFalse(w._late_assignment)

    def test_unrelated_error_survives_the_series(self):
        w = self.window()
        w.info = dict(OLD_GPU)
        w.show_page(1)
        self.failed(w, UP_NEW)
        w.result("probe", {})
        w.error("otro error", retry=["login"])
        self.finish(w)
        self.assertEqual(w.last_error, "otro error")
        self.assertEqual(w._retry_args, ["login"])
        self.assertFalse(w.alert.isHidden())
        self.assertFalse(self.reserved(w))

        w = self.window()
        self.failed(w)
        w.result("probe", {})
        w.error("otro error")
        self.recheck(w, {w.session: {}})
        self.assertEqual(w.last_error, "otro error")
        self.assertLateVm(w)

    def test_old_check_does_not_lose_the_new_vm(self):
        w = self.window()
        self.failed(w)
        w.result("probe", {})
        w.tasks.add("probe")
        generation = w.task_generations["probe"] = 7
        w.run(RESERVE)
        w.buffer = 'GPU_INFO={"gpu_name":"A100","vram_gib":40,"free_gib":39}\n'
        w.install_auto = False
        w.done(0)
        w._task_completed("probe", generation, {})
        w._check_unconfirmed_reservation(time.monotonic() + 10 ** 6)
        self.assertEqual(w.page, 1)
        self.assertEqual(w.info["gpu_name"], "A100")

    def poll_result(self, w, **data):
        return {"generation": w.poll_generation, "page": w.page, "info": {}, **data}

    def test_page_poll_does_not_close_the_series_but_detects_the_vm(self):
        w = self.window()
        w.info = dict(OLD_GPU)
        w.show_page(1)
        self.failed(w, UP_NEW)
        w.result("probe", {})
        w.metrics(self.poll_result(w, status_ok=False, session_exists=False))
        self.assertEqual(w.page, 1)
        self.assertUnconfirmed(w, UP_NEW)
        self.assertGreater(w.next_poll, time.monotonic())
        new = {"gpu_name": "A100", "vram_gib": 40, "free_gib": 39}
        w.tasks.add("probe")
        generation = w.task_generations["probe"] = 7
        w.metrics(self.poll_result(w, status_ok=True, info=new))
        self.assertLateVm(w)
        self.assertEqual(w.info, new)
        # La consulta que ya estaba en vuelo es anterior: no la marca perdida.
        w._task_completed("probe", generation, {})
        self.assertEqual(w.page, 1)
        self.assertEqual(w.info, new)

    def test_old_poll_does_not_lose_the_late_vm(self):
        # Con y sin negativa previa: la serie se cierra por dos caminos distintos.
        for first in ({}, None):
            with self.subTest(first=first):
                w = self.window()
                w.info = dict(OLD_GPU)
                w.show_page(1)
                self.failed(w, UP_NEW)
                w.result("probe", first)
                w.polling, w.poll_serial, w.poll_started = True, 5, time.monotonic()
                old = self.poll_result(w, poll_serial=5, status_ok=False, session_exists=False)
                self.recheck(w, {w.session: {}})
                self.assertFalse(w.polling)
                self.assertEqual(w.next_poll, 0)
                w.metrics(old)
                self.assertEqual(w.page, 1)
                self.assertTrue(w.pending)
                self.assertTrue(self.reserved(w))
                self.assertTrue(w.release.isEnabled())
                self.assertFalse(w.alert.isHidden())

    def test_poll_that_finds_the_vm_is_still_used(self):
        w = self.window()
        w.info = dict(OLD_GPU)
        w.show_page(1)
        self.failed(w, UP_NEW)
        w.result("probe", {})
        new = {"gpu_name": "A100", "vram_gib": 40, "free_gib": 39}
        w.polling, w.poll_serial, w.poll_started = True, 5, time.monotonic()
        w.metrics(self.poll_result(w, poll_serial=5, status_ok=True, info=new))
        self.assertLateVm(w)
        self.assertEqual(w.info, new)
        self.assertFalse(w.polling)
        self.assertGreater(w.next_poll, time.monotonic())
        # El siguiente sondeo ya es valido y se procesa con normalidad.
        w.metrics(self.poll_result(w, status_ok=False, session_exists=False))
        self.assertEqual(w.page, 0)
        self.assertFalse(w.has_gpu())

    def exhausted(self, args=RESERVE, page=0):
        w = self.window()
        if page:
            w.info = dict(OLD_GPU)
            w.show_page(page)
        self.failed(w, args)
        w.result("probe", None)
        for _ in range(studio.RESERVATION_MAX_UNANSWERED):
            self.recheck(w, None)
        w._check_unconfirmed_reservation(w._recheck_at + 1)
        self.assertEqual(w._recheck_at, 0)
        return w

    def test_status_or_login_checks_again_after_an_unanswered_series(self):
        for action in ("status", "login"):
            with self.subTest(action=action, vm=True):
                w = self.exhausted()
                before = self.probes()
                w.run([action])
                w.done(0)
                self.assertEqual(self.probes(), before + 1)
                w.result("probe", {w.session: {}})
                self.assertLateVm(w)
                self.assertFalse(w.alert.isHidden())
            with self.subTest(action=action, vm=False):
                w = self.exhausted()
                w.run([action])
                w.done(0)
                w.result("probe", {})
                w.tick()
                self.assertUnconfirmed(w)
                self.finish(w)
                self.assertFinished(w)

    def test_warning_returns_when_the_action_after_the_series_does_not_help(self):
        w = self.exhausted()
        w.show_page(0)
        w.tick()
        self.assertFalse(w.alert_retry.isHidden())
        w.run(["status"])
        w.done(0)
        w.result("probe", None)
        w.tick()
        self.assertUnconfirmed(w)

    def test_page_poll_after_an_unanswered_series(self):
        w = self.exhausted(UP_NEW, page=1)
        w.metrics(self.poll_result(w, status_ok=False, session_exists=False))
        self.assertEqual(w.page, 1)
        self.assertUnconfirmed(w, UP_NEW)
        w = self.exhausted(UP_NEW, page=1)
        w.metrics(self.poll_result(w, status_ok=True, info=dict(OLD_GPU)))
        self.assertLateVm(w)

    def test_status_does_not_probe_without_a_saved_reservation_or_with_gpu(self):
        w = self.window()
        w.run(["status"])
        w.done(0)
        w.set_reserved(True)
        w.run(["status"])
        w.done(0)
        self.assertEqual(self.probes(), 0)


if __name__ == "__main__":
    unittest.main()
