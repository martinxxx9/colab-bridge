"""Auditoría 1.6.3: huérfanos (PowerShell) y plazos de las tareas de arranque."""
import os
import sys
import tempfile
import time
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if find_spec("PySide6"):
    import studio


@unittest.skipUnless(find_spec("PySide6"), "PySide6 no instalado")
class OrphanTest(unittest.TestCase):
    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.dict(os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1"))

    def _windows_info(self, stdout, returncode=0):
        result = SimpleNamespace(stdout=stdout, returncode=returncode)
        # run_capture simulado: no se consulta la API Win32 ni se lanza nada.
        with mock.patch.object(studio.cli, "run_capture", return_value=result) as run, \
                mock.patch.object(studio, "os", SimpleNamespace(name="nt")):
            return studio._process_info(4242), run

    def test_powershell_error_output_is_not_process_data(self):
        error = ("Get-CimInstance : Acceso denegado\n"
                 "En línea: 1 Carácter: 6\n+ $p = Get-CimInstance Win32_Process\n")
        self.assertIsNone(self._windows_info(error, returncode=1)[0])
        self.assertIsNone(self._windows_info(error)[0])
        self.assertIsNone(self._windows_info("100\npython.exe x.py\n", returncode=1)[0])

    def test_powershell_output_is_requested_as_utf8(self):
        info, run = self._windows_info('100\n"C:\\Users\\José\\python.exe" x.py\n')
        self.assertEqual(info["created"], 100.0)
        self.assertIn("José", info["cmdline"])
        self.assertIn("[Console]::OutputEncoding", run.call_args.args[0][-1])

    def test_reap_keeps_record_written_while_checking(self):
        studio.write_job_pid(999, "reserve")

        def check(pid, data):
            studio.write_job_pid(1000, "up")
            return False

        with mock.patch.object(studio, "is_colab_job_pid", side_effect=check), \
                mock.patch.object(studio.cli, "kill_process_tree") as kill:
            self.assertFalse(studio.reap_orphan_job())
        kill.assert_not_called()
        self.assertIn('"pid": 1000', studio.job_pid_path().read_text(encoding="utf-8"))


@unittest.skipUnless(find_spec("PySide6"), "PySide6 no instalado")
class DeadlineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.dict(os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1"))
        self.enterContext(mock.patch.object(studio.Studio, "poll"))
        self.background = self.enterContext(mock.patch.object(studio.Studio, "background"))
        self.enterContext(mock.patch.object(studio.cli, "load_state", return_value={}))
        self.enterContext(mock.patch.object(studio, "notification_sound"))

    def _window(self):
        w = studio.Studio()
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.timer.stop)
        return w

    def _pending(self, w, kind, age):
        w.tasks = {kind}
        w.task_generations = {kind: 1}
        w.task_started = {kind: time.monotonic() - age}

    def test_slow_keyring_does_not_leave_ui_loading_forever(self):
        w = self._window()
        w._state_loaded = False
        self._pending(w, "state", 3600)
        w.tick()
        w._task_completed("state", 1, {"session": "guardada"})
        self.assertTrue(w._state_loaded)
        self.assertEqual(w.session, "guardada")

    def test_recover_deadline_covers_its_own_timeouts(self):
        # sessions 30 s + status 45 s y su margen local + endpoint.
        self.assertGreater(studio.task_deadline("recover"),
                           30 + 45 + studio.cli.LOCAL_TIMEOUT_GRACE + 6)

    def test_expired_recover_probes_and_reports(self):
        w = self._window()
        w.pending = True
        self._pending(w, "recover", studio.task_deadline("recover") + 1)
        self.background.reset_mock()
        w.tick()
        self.assertNotIn("recover", w.tasks)
        self.assertEqual(self.background.call_args.args[0], "probe")
        self.assertEqual(w._probe_reason, "recovery")
        self.assertFalse(w.alert.isHidden())
        # El resultado tardio del hilo viejo ya no cuenta.
        w._task_completed("recover", 1, ({}, {}, True))
        self.assertEqual(w.page, 0)


if __name__ == "__main__":
    unittest.main()
