import os
import tempfile
import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

if find_spec("PySide6"):
    import studio


@unittest.skipUnless(find_spec("PySide6"), "PySide6 not installed")
class DesktopRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1"))
        self.state = self.enterContext(patch.object(studio.cli, "load_state", return_value={}))
        self.enterContext(patch.object(studio.Studio, "poll"))
        self.enterContext(patch.object(studio.Studio, "background"))

    def window(self, active=False):
        if active:
            self.state.return_value = {"active": True, "tunnel_mode": "ssh", "session": "test",
                                           "api_key": "fixture", "display_name": "Test model",
                                           "repo": "a/b", "model_file": "b.gguf", "context": 8192}
        w = studio.Studio()
        w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        w.show()
        self.addCleanup(w.hide)
        self.addCleanup(w.timer.stop)
        w.startup()
        if active:
            w.result("state", self.state.return_value)
        return w

    def test_first_run_guide_only_once_per_profile(self):
        with patch.object(studio.QDialog, "exec", return_value=0) as opened:
            first = self.window()
            first.show_first_run_guide()
            opened.assert_called_once()
            picker = first.findChild(studio.QDialog).findChild(studio.Select)
            self.assertEqual(picker.currentData(), "__app__")
            first.hide()
            second = self.window()
            second.show_first_run_guide()
            opened.assert_called_once()
            second.help_btn.click()
            self.assertEqual(opened.call_count, 2)

    def test_chat_submission_history_and_errors(self):
        w = self.window()
        w.connection = {"resolved_model_id": "test", "tunnel_url": "http://127.0.0.1:1/v1"}
        w.transcript = [{"role": "user", "content": "<previous>"}]
        with patch.object(studio.QDialog, "exec", return_value=0):
            w.chat()
        self.assertIn("<previous>", w.history.toPlainText())
        question = w.chat_dialog.findChild(studio.QLineEdit)
        question.setText("test")
        w.chat_send.click()
        self.assertEqual(w.background.call_args.args[0], "chat")
        self.assertFalse(w.chat_send.isEnabled())
        w.result("chat", ("<reply>", None))
        self.assertIn("<reply>", w.history.toPlainText())
        w.result("chat", ValueError())
        self.assertIn("Chat error", w.history.toPlainText())
        self.assertTrue(w.chat_send.isEnabled())

    def test_recover_on_startup(self):
        w = self.window(active=True)
        self.assertEqual(w.background.call_args.args[0], "recover")
        w.controls()
        # El estado se carga en segundo plano tras mostrar la ventana; el mock de
        # background no ejecuta load_state en el hilo UI.
        self.state.assert_not_called()
        w.result("recover", (self.state.return_value, {"gpu_name": "T4"}, True))
        self.assertEqual(w.page, 2)
        self.assertTrue(w.release.isEnabled())

    def test_confirmed_absence_overrides_saved_session(self):
        w = self.window(active=True)
        w.result("recover", ValueError("unavailable"))
        self.assertEqual(w.background.call_args.args[0], "probe")
        w.result("probe", {})
        self.assertFalse(w.has_gpu())
        self.assertFalse(w.release.isEnabled())

    def test_recovery_after_release_is_ignored(self):
        w = self.window(active=True)
        with patch.object(studio.threading.Thread, "start"):
            w.run(["down"])
        w.done(0)
        w.result("recover", (self.state.return_value, {"gpu_name": "T4"}, True))
        self.assertEqual(w.page, 0)
        self.assertFalse(w.has_gpu())

    def test_stale_model_cannot_be_installed_during_search_or_after_failure(self):
        w = self.window()
        w.info = {"gpu_name": "T4", "free_gib": 14, "vram_gib": 15}
        w.show_page(1)
        self.assertIsNotNone(w.selected)
        w.query.setText("test")
        with patch.object(studio.threading.Thread, "start"):
            w.lookup()
        self.assertFalse(w.action.isEnabled())
        w.results(w.serial - 1, ["test/old"])
        self.assertFalse(w.tiles)
        w.results(w.serial, [])
        w.refresh()
        self.assertIsNone(w.selected)
        self.assertFalse(w.action.isEnabled())
        w.reset()
        self.assertIsNotNone(w.selected)

    def test_stop_after_completion_does_not_cancel_next_job(self):
        w = self.window()
        w.proc = Mock(pid=999)
        w.proc.poll.return_value = None
        w.job = "login"

        def finish(*args):
            w.done(0)
            return studio.QMessageBox.Yes

        with patch.object(studio.QMessageBox, "question", side_effect=finish):
            w.stop()
        self.assertFalse(w.cancelled)

    def test_spanish_compact_layout(self):
        w = self.window()
        w.set_language("es")
        w.resize(640, 780)
        for _ in range(3):
            self.app.processEvents()
        self.assertLessEqual(w.body.width(), w.scroll.viewport().width())

    def test_activity_clear_mid_url_and_complete_long_line(self):
        w = self.window()
        w.append_log("https://accounts.google.com/auth?")
        w.clear_log()
        w.append_log("fixture=value\n" + "x" * 17000 + "\nOK\n")
        text = w.log.toPlainText()
        self.assertNotIn("fixture", text)
        self.assertLess(len(text), 100)
        self.assertIn("OK", text)

    def test_obsolete_metrics_do_not_reconnect(self):
        w = self.window()
        w.page = 2
        w.polling = True
        with patch.object(w, "run") as run:
            for meta in ({"generation": -1}, {"page": 1}):
                w.metrics(dict(meta, online=False, info={"server_running": True}))
            run.assert_not_called()
        self.assertFalse(w.polling)
        self.assertEqual(w.next_poll, 0)

    def test_busy_close_and_vanished_process(self):
        w = self.window()
        w.job = "login"
        w.proc = Mock(pid=999)
        w.proc.poll.return_value = None
        event = Mock()
        with patch.object(studio.QMessageBox, "question", return_value=studio.QMessageBox.Yes), \
                patch.object(os, "name", "posix"), \
                patch.object(os, "killpg", create=True, side_effect=ProcessLookupError):
            w.closeEvent(event)
        event.ignore.assert_called_once()

    def test_second_instance_refused(self):
        lock_path = str(studio.cli.state_dir() / "studio.lock")
        first, second = studio.QLockFile(lock_path), studio.QLockFile(lock_path)
        self.assertTrue(first.tryLock(0))
        self.addCleanup(first.unlock)
        self.assertFalse(second.tryLock(0))
