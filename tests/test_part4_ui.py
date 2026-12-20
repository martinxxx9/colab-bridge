"""Part 4 UI, accessibility, preferences, cancellation and lifecycle tests."""
import os
import re
import stat
import tempfile
import time
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

if find_spec("PySide6"):
    from PySide6.QtCore import QRect, QSettings, Qt
    from PySide6.QtWidgets import QApplication
    import studio


def contrast(first, second):
    def luminance(value):
        value = value.lstrip("#")
        channels = [int(value[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    a, b = luminance(first), luminance(second)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


class UiRequirementTests(unittest.TestCase):
    def test_ui_suite_is_not_silently_skipped_in_ci(self):
        if os.getenv("BRIDGE_REQUIRE_QT") == "1":
            self.assertIsNotNone(find_spec("PySide6"),
                                 "PySide6 is required in CI so UI tests do not skip silently")


@unittest.skipUnless(find_spec("PySide6"), "PySide6 no instalado")
class Part4DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, COLAB_T3_HOME=tmp.name, BRIDGE_OFFLINE="1")
        env.start()
        self.addCleanup(env.stop)
        self.home = Path(tmp.name)
        sound = patch.object(studio, "notification_sound")
        self.notify_sound = sound.start()
        self.addCleanup(sound.stop)

    def make(self, prefs=None, poll=True, show=True, dont_show=True):
        if prefs:
            settings = QSettings(str(studio.cli.state_dir() / "studio.ini"), QSettings.IniFormat)
            for key, value in prefs.items():
                settings.setValue(key, value)
            settings.sync()
        w = studio.Studio()
        if dont_show:
            w.setAttribute(Qt.WA_DontShowOnScreen)
        if poll:
            w.poll = Mock()
        if show:
            w.show()
        self.addCleanup(self.cleanup_window, w)
        return w

    @staticmethod
    def cleanup_window(w):
        try:
            w.timer.stop()
            w._geometry_timer.stop()
            w._log_scroll_timer.stop()
            if getattr(w, "chat_dialog", None) is not None:
                w.chat_dialog.close()
            w._closing = True
            w.job = None
            w.hide()
            w.deleteLater()
        except Exception:
            pass

    def test_startup_is_deferred_and_state_handled_after_show(self):
        with patch.object(studio.cli, "load_state", return_value={}) as load, \
                patch.object(studio.Studio, "background") as background:
            w = self.make()
            load.assert_not_called()
            w.startup()
            kinds = [call.args[0] for call in background.call_args_list]
            self.assertEqual(kinds, ["state", "orphan", "catalog-warm"])
            self.assertTrue(w._startup_done)
            w.startup()
            self.assertEqual(background.call_count, 3)
            # Mientras carga el estado no se puede lanzar trabajo (carrera).
            self.assertFalse(w._state_loaded)
            self.assertFalse(w.action.isEnabled())
            self.assertFalse(w.login.isEnabled())
            w.run(["login"])
            self.assertIsNone(w.job)
            previous = {"active": True, "tunnel_mode": "ssh", "session": "s",
                        "api_key": "k", "display_name": "M", "repo": "a/b",
                        "model_file": "m.gguf", "context": 8192}
            w.result("state", previous)
            self.assertEqual(background.call_args.args[0], "recover")
            self.assertEqual(w.session, "s")
            self.assertTrue(w._state_loaded)

    def test_deferred_build_shows_placeholder_before_ui_construction(self):
        with patch.object(studio.Studio, "show_first_run_guide") as guide, \
                patch.object(studio.Studio, "background") as background:
            w = studio.Studio(defer=True)
            w.setAttribute(Qt.WA_DontShowOnScreen)
            w.show()
            self.app.processEvents()
            self.addCleanup(self.cleanup_window, w)
            self.assertFalse(w._ui_built)
            self.assertFalse(hasattr(w, "action"))
            w.build_ui()
            self.assertTrue(w._ui_built)
            self.assertTrue(hasattr(w, "action"))
            for _ in range(5):
                self.app.processEvents()
            self.assertEqual([call.args[0] for call in background.call_args_list],
                             ["state", "orphan", "catalog-warm"])
            guide.assert_called_once()

    def test_tick_countdown_is_announced_only_when_base_stage_changes(self):
        w = self.make()
        w.job = "reserve"
        w.stage = "Waiting for availability"
        w.since = time.monotonic()
        w.retry_deadline = time.monotonic() + 30
        with patch.object(studio, "announce") as announce:
            w.tick()
            w.tick()
            w.tick()
            self.assertEqual(announce.call_count, 1)
            w.stage = "Downloading model"
            w.tick()
            self.assertEqual(announce.call_count, 2)
        w.job = None


    def test_theme_is_applied_once_and_not_rewritten_on_startup(self):
        with patch.object(studio.Studio, "apply_theme", autospec=True) as apply:
            w = self.make()
        self.assertEqual(apply.call_count, 1)
        self.assertFalse(w.prefs.contains("dark"))

    def test_guide_marks_seen_on_close_and_update_does_not_stack(self):
        w = self.make(show=False)
        w.show()
        seen_inside = []

        def fake_exec(dialog):
            seen_inside.append(studio.pref_bool(w.prefs, "app_guide_seen", False))
            w.result("version", {"tag_name": "v9.9.9"})
            return 0

        with patch.object(studio.QDialog, "exec", fake_exec), \
                patch.object(studio.QMessageBox, "question", return_value=studio.QMessageBox.No) as question, \
                patch.object(studio.os, "name", "nt"), \
                patch.object(studio.QDesktopServices, "openUrl"):
            w.guide()
            self.assertEqual(seen_inside, [False])
            self.assertTrue(studio.pref_bool(w.prefs, "app_guide_seen", False))
            question.assert_not_called()
            for _ in range(10):
                self.app.processEvents()
            question.assert_called_once()

    def test_chat_is_non_modal(self):
        w = self.make()
        w.connection = {"resolved_model_id": "m"}
        with patch.object(studio.QDialog, "exec", side_effect=AssertionError("modal exec")):
            w.chat()
        self.assertFalse(w.chat_dialog.isModal())
        self.assertTrue(w.chat_dialog.isVisible())

    def test_error_is_copyable_complete_and_announced(self):
        w = self.make(show=False)
        w.show()
        long_error = "E" * 500
        w.error(long_error)
        self.assertEqual(w.last_error, long_error)
        self.assertLessEqual(len(w.alert.text()), 360)
        self.assertTrue(w.alert.text().endswith("…"))
        self.assertEqual(w.alert.toolTip(), long_error)
        self.assertEqual(w.alert.accessibleDescription(), long_error)
        self.assertIn(long_error, w.alert.accessibleName())
        self.assertFalse(w.alert_copy.isHidden())
        self.assertTrue(w.alert_retry.isHidden())
        w.alert_copy.click()
        self.assertEqual(QApplication.clipboard().text(), long_error)
        # Error con reintento: boton visible, copia/retry y foco no robado si hay campo enfocado.
        w.hide()
        w2 = self.make(dont_show=False)
        w2.activateWindow()
        w2.raise_()
        w2.info = {"gpu_name": "Tesla T4", "vram_gib": 15, "free_gib": 14.56}
        w2.show_page(1)
        for _ in range(3):
            self.app.processEvents()
        w2.query.setFocus()
        for _ in range(3):
            self.app.processEvents()
        w2.error("fallo con reintento", retry=["login"])
        self.assertFalse(w2.alert_retry.isHidden())
        self.assertIs(QApplication.focusWidget(), w2.query)
        with patch.object(w2, "run") as run:
            w2.alert_retry.click()
        run.assert_called_once_with(["login"])
        self.assertTrue(w2.alert.isHidden())
        self.assertIsNone(w2._retry_args)

    def test_chat_reuses_single_dialog_and_resets_history(self):
        w = self.make()
        w.connection = {"resolved_model_id": "m"}
        w.chat()
        dialog = w.chat_dialog
        w.history.appendPlainText("mensaje antiguo")
        dialog.close()
        with patch.object(studio.QDialog, "exec", side_effect=AssertionError("modal exec")):
            w.chat()
        self.assertIs(w.chat_dialog, dialog)
        self.assertEqual(len([child for child in w.findChildren(studio.QDialog)
                              if child is dialog]), 1)
        self.assertTrue(w.chat_question_label.buddy() is w.chat_question)
        w.transcript = [{"role": "user", "content": "x"}]
        w._reset_chat_history()
        self.assertEqual(w.history.toPlainText(), "")
        self.assertEqual(w.chat_question.text(), "")

    def test_connected_does_not_call_keyring_on_ui_thread(self):
        w = self.make()
        w.selected = (studio.models.Model("M", "a/b", "m.gguf", "General", 1, 16, 8192), 8192)
        raw = {"tunnel_url": "http://127.0.0.1:18080/v1", "resolved_model_id": "m",
               "alias": "m", "context": 8192, "display_name": "M", "credential": "s",
               "api_key": None}
        with patch.object(studio.cli, "load_state", return_value=raw) as load, \
                patch.object(studio.Studio, "background") as background:
            w.show_page(2)
        load.assert_called_once_with(resolve_credentials=False)
        self.assertEqual(background.call_args.args[0], "connection-key")
        w.result("connection-key", dict(raw, api_key="resolved"))
        self.assertEqual(w.connection["api_key"], "resolved")

    def test_check_icon_is_regenerated_when_empty_or_corrupt(self):
        folder = studio.cli.state_dir() / "ui"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "check.png"
        path.write_bytes(b"")
        generated = studio.check_icon_path()
        self.assertEqual(generated, path)
        self.assertGreater(path.stat().st_size, 0)
        self.assertFalse(studio.QImage(str(path)).isNull())
        path.write_bytes(b"not a png")
        studio.check_icon_path()
        self.assertGreater(path.stat().st_size, 0)
        self.assertFalse(studio.QImage(str(path)).isNull())

    def test_huggingface_network_failure_differs_from_empty_results(self):
        w = self.make()
        w.info = {"gpu_name": "Tesla T4", "vram_gib": 15, "free_gib": 14}
        w.show_page(1)
        w.results(w.serial, OSError("network down"))
        network_note = w.note.text()
        self.assertIn("Hugging Face", network_note)
        self.assertIn("network down", w.note.toolTip())
        w.show_page(1)
        w.results(w.serial, [])
        empty_note = w.note.text()
        self.assertIn("No complete", empty_note)
        self.assertNotEqual(network_note, empty_note)

    def test_language_change_preserves_search_filters_selection_and_focus(self):
        w = self.make(dont_show=False)
        w.info = {"gpu_name": "Tesla T4", "vram_gib": 15, "free_gib": 14.56}
        w.show_page(1)
        w.category.setCurrentIndex(w.category.findData("General"))
        w.context.setCurrentIndex(w.context.findText("8192"))
        self.app.processEvents()
        enabled = [i for i, tile in enumerate(w.tiles) if tile.isEnabled()]
        self.assertTrue(enabled)
        idx = enabled[-1]
        w.tiles[idx].click()
        selected_repo = w.selected[0].repo
        w.query.setText("qwen coder")
        w.query.setFocus()
        self.app.processEvents()
        category_data = w.category.currentData()
        w.set_language("es")
        for _ in range(3):
            self.app.processEvents()
        self.assertEqual(w.query.text(), "qwen coder")
        self.assertIsNotNone(w.selected)
        self.assertEqual(w.selected[0].repo, selected_repo)
        self.assertEqual(w.category.currentData(), category_data)
        self.assertEqual(w.context.currentText(), "8192")
        self.assertEqual(w.quant.currentText(), "Q4_K_M")
        self.assertIs(QApplication.focusWidget(), w.query)

    def test_user_selection_is_not_overwritten_by_filter_refresh(self):
        w = self.make()
        w.info = {"gpu_name": "Tesla T4", "vram_gib": 15, "free_gib": 14.56}
        w.show_page(1)
        enabled = [i for i, tile in enumerate(w.tiles) if tile.isEnabled()]
        self.assertGreater(len(enabled), 1)
        w.tiles[enabled[-1]].click()
        selected_repo = w.selected[0].repo
        w.vision.setChecked(False)
        self.assertIsNotNone(w.selected)
        self.assertEqual(w.selected[0].repo, selected_repo)
        w.fits_only.setChecked(True)
        self.assertIsNotNone(w.selected)
        self.assertEqual(w.selected[0].repo, selected_repo)
        chosen = next(tile for tile in w.tiles if getattr(tile, "model_ref", None) == (selected_repo, w.selected[0].file))
        self.assertTrue(chosen.isChecked())

    def test_install_revalidates_compatibility(self):
        w = self.make()
        w.info = {"gpu_name": "Tesla T4", "vram_gib": 15, "free_gib": 14.56}
        w.show_page(1)
        self.assertIsNotNone(w.selected)
        w.info["free_gib"] = 0.1
        with patch.object(w, "run") as run:
            w.next()
        run.assert_not_called()
        self.assertFalse(w.alert.isHidden())
        self.assertIn("no longer compatible", w.last_error)

    def test_contrast_focus_and_font_units(self):
        for name, palette in studio.PALETTES.items():
            for fg, bg in (("pill_hi_text", "pill_hi_bg"), ("on_accent", "primary"),
                           ("disabled_text", "disabled_bg"), ("tile_disabled", "disabled_bg"),
                           ("console_title", "panel2"), ("on_accent", "primary")):
                ratio = contrast(palette[fg], palette[bg])
                self.assertGreaterEqual(ratio, 4.5, f"{name} {fg}/{bg} = {ratio:.2f}")
        style = studio.build_style()
        self.assertIn(":focus", style)
        self.assertNotIn("* { outline: 0", style)
        self.assertNotIn("outline: 0", style)
        self.assertIsNone(re.search(r"font[^;]*\d+px", style))
        self.assertIn("QPushButton:focus", style)
        self.assertIn("QCheckBox:focus {", style)
        self.assertNotIn("QCheckBox::indicator:focus", style)
        self.assertIn("selection-background-color: $primary", studio._QSS.template)

    def test_checkbox_focus_is_visibly_rendered(self):
        w = self.make(dont_show=False)
        w.activateWindow()
        w.raise_()
        w.info = {"gpu_name": "Tesla T4", "vram_gib": 15, "free_gib": 14.56}
        w.show_page(1)
        for _ in range(3):
            self.app.processEvents()
        w.vision.clearFocus()
        self.app.processEvents()
        unfocused = w.vision.grab().toImage()
        w.vision.setFocus()
        for _ in range(2):
            self.app.processEvents()
        self.assertTrue(w.vision.hasFocus())
        focused = w.vision.grab().toImage()
        self.assertNotEqual(unfocused, focused)

    def test_window_clamps_to_available_screen(self):
        fake_screen = Mock()
        fake_screen.availableGeometry.return_value = QRect(0, 0, 910, 512)
        with patch.object(studio.QApplication, "primaryScreen", return_value=fake_screen):
            w = studio.Studio()
            self.addCleanup(self.cleanup_window, w)
        self.assertLessEqual(w.width(), 910)
        self.assertLessEqual(w.height(), 512)
        self.assertLessEqual(w.minimumHeight(), 432)
        w._screen_avail = QRect(0, 0, 500, 400)
        w.resize(900, 700)
        w.move(800, 700)
        w._clamp_geometry()
        self.assertLessEqual(w.width(), 500)
        self.assertLessEqual(w.height(), 400)
        self.assertGreaterEqual(w.x(), 0)
        self.assertGreaterEqual(w.y(), 0)
        self.assertLessEqual(w.frameGeometry().right(), 500)
        self.assertLessEqual(w.frameGeometry().bottom(), 400)

    def test_real_background_result_roundtrip(self):
        w = self.make()
        with patch.object(studio.bridge, "sync_catalog", return_value=7):
            w.sync(False)
            deadline = time.monotonic() + 3
            while "catalog" in w.tasks and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
        self.assertNotIn("catalog", w.tasks)
        self.assertIn("7", w.hint.text())

    def test_corrupt_ini_warns_and_future_wait_falls_back(self):
        ini = studio.cli.state_dir() / "studio.ini"
        ini.parent.mkdir(parents=True, exist_ok=True)
        ini.write_bytes(b"[broken\n\x00\xff\xfe bad =")
        w = self.make(show=False)
        w.show()
        self.assertFalse(w.alert.isHidden())
        self.assertIn("could not be saved", w.last_error)
        w2 = self.make(prefs={"wait": "24h"}, poll=False, show=False)
        self.assertEqual(w2.last_wait, "3h")

    def test_accessible_names_and_tile_badge(self):
        w = self.make()
        self.assertIs(w.auth_label.buddy(), w.auth)
        self.assertIs(w.wait_label.buddy(), w.wait)
        self.assertIs(w.conn_label.buddy(), w.destination)
        w.auth.setText("code")
        self.assertTrue(w.auth.accessibleName())
        self.assertTrue(w.progress.accessibleName())
        w.hint.setText("Custom status")
        self.assertEqual(w.hint.accessibleName(), "Custom status")
        w.info = {"gpu_name": "Tesla T4", "vram_gib": 15, "free_gib": 14, "compute_capability": "7.5"}
        w.show_page(1)
        self.assertTrue(w.query.accessibleName())
        self.assertIs(w.search_label.buddy(), w.query)
        self.assertTrue(w.filter_labels)
        for caption, field in w.filter_labels:
            self.assertIs(caption.buddy(), field)
            self.assertTrue(caption.text())
        disabled = [tile for tile in w.tiles if not tile.isEnabled()]
        self.assertTrue(disabled)
        self.assertIn(disabled[0].badge, disabled[0].accessibleName())
        with patch.object(studio.cli, "load_state", return_value={
                "tunnel_url": "http://127.0.0.1:18080/v1", "resolved_model_id": "m",
                "alias": "m", "context": 8192, "display_name": "M"}):
            w.show_page(2)
        self.assertTrue(w.gauge.accessibleName())
        w.update_vm({"utilization": "42", "vram_gib": 40, "free_gib": 20,
                     "ram_total": 8 << 30, "ram_used": 2 << 30,
                     "disk_total": 10 << 30, "disk_used": 2 << 30})
        for _caption, bar in w.vm_rows.values():
            self.assertTrue(bar.accessibleName())
            self.assertTrue(bar.accessibleDescription())

    def test_reduce_motion_registry_is_cached_between_frames(self):
        import sys
        import types
        studio._reduce_motion_registry.cache_clear()
        fake = types.ModuleType("winreg")
        fake.HKEY_CURRENT_USER = object()
        calls = []
        class Key:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
        def open_key(*args):
            calls.append(args)
            return Key()
        fake.OpenKey = open_key
        fake.QueryValueEx = lambda key, name: ("0", 1)
        with patch.dict(sys.modules, {"winreg": fake}), \
                patch.object(studio.os, "name", "nt"), \
                patch.dict(os.environ, {}, clear=False):
            os.environ.pop("BRIDGE_REDUCE_MOTION", None)
            self.assertTrue(studio.reduce_motion_enabled())
            self.assertTrue(studio.reduce_motion_enabled())
            self.assertEqual(len(calls), 1)
            with patch.dict(os.environ, BRIDGE_REDUCE_MOTION="0"):
                self.assertFalse(studio.reduce_motion_enabled())
            with patch.dict(os.environ, BRIDGE_REDUCE_MOTION="1"):
                self.assertTrue(studio.reduce_motion_enabled())
        studio._reduce_motion_registry.cache_clear()

    def test_preferences_validation_bool_and_persistence(self):
        w = self.make(prefs={"wait": "banana", "dark": "off", "ram": "no",
                             "drive": "off", "client": "OpenCode"})
        self.assertEqual(w.last_wait, "3h")
        self.assertEqual(w.wait.currentText(), "3h")
        self.assertFalse(w.dark)
        self.assertFalse(w.last_ram)
        self.assertFalse(w.use_drive)
        self.assertEqual(w.client, "OpenCode")
        self.assertEqual(w.destination.currentText(), "OpenCode")
        w.drive.setChecked(True)
        self.assertTrue(w.prefs.value("drive", False, type=bool))
        w.destination.setCurrentText("Cline")
        self.assertEqual(w.prefs.value("client"), "Cline")
        w.info = {"gpu_name": "Tesla T4", "vram_gib": 15, "free_gib": 14.56}
        w.show_page(1)
        w.quant.setCurrentText("Q6_K")
        w.context.setCurrentText("8192")
        w.backend.setCurrentIndex(w.backend.findData("vllm"))
        w.vision.setChecked(False)
        self.assertEqual(w.prefs.value("quant"), "Q6_K")
        self.assertEqual(w.prefs.value("context"), "8192")
        self.assertEqual(w.prefs.value("backend"), "vllm")
        self.assertFalse(w.prefs.value("vision", True, type=bool))
        w2 = self.make(poll=False, show=False)
        self.assertEqual(w2.prefs.value("client"), "Cline")
        self.assertTrue(studio.pref_bool(w2.prefs, "drive", False))
        w2.info = {"gpu_name": "Tesla T4", "vram_gib": 15, "free_gib": 14.56}
        w2.show_page(1)
        self.assertEqual(w2.quant.currentText(), "Q6_K")
        self.assertEqual(w2.context.currentText(), "8192")
        self.assertEqual(w2.backend.currentData(), "vllm")
        self.assertFalse(w2.vision.isChecked())

        class FakePrefs:
            def __init__(self, value):
                self.value_ = value
            def value(self, key, default=None):
                return self.value_
        for raw in ("no", "off", "0", "false", False):
            self.assertFalse(studio.pref_bool(FakePrefs(raw), "k", True))
        for raw in ("yes", "on", "1", "true", True):
            self.assertTrue(studio.pref_bool(FakePrefs(raw), "k", False))

    def test_readonly_preferences_warn_instead_of_silent_revert(self):
        w = self.make(show=False)
        w.show()
        w.save_preference("lang", "en")
        ini = studio.cli.state_dir() / "studio.ini"
        ini.chmod(stat.S_IREAD)
        try:
            w.set_language("es")
            self.assertFalse(w.alert.isHidden())
            self.assertIn("No se pudo guardar", w.last_error)
        finally:
            ini.chmod(stat.S_IWRITE | stat.S_IREAD)

    def test_geometry_is_persisted_and_restored(self):
        w = self.make(show=False)
        w.resize(800, 650)
        w._save_geometry()
        self.assertIsNotNone(w.prefs.value("geometry"))
        w2 = self.make(poll=False, show=False)
        self.assertAlmostEqual(w2.width(), 800, delta=40)
        self.assertAlmostEqual(w2.height(), 650, delta=40)

    def test_reduce_motion_log_batch_and_reflow_signature(self):
        with patch.dict(os.environ, BRIDGE_REDUCE_MOTION="1"):
            w = self.make()
            self.assertTrue(studio.reduce_motion_enabled())
            w.job = "reserve"
            w.since = time.monotonic()
            w.controls()
            self.app.processEvents()
            self.assertFalse(w.progress.frames.isActive())
            w.progress.grab()
            w.job = None
            w.controls()
        with patch.object(w.log, "ensureCursorVisible") as ensure:
            w._last_log_scroll = time.monotonic()
            w.append_log("\n".join(f"line {i}" for i in range(100)) + "\n")
            self.assertLessEqual(ensure.call_count, 1)
        self.assertIn("line 99", w.log.toPlainText())
        w.show_page(0)
        signature = w._grid_sig
        w.resize(700, 700)
        self.app.processEvents()
        self.assertEqual(w._grid_sig, signature)
        w.resize(980, 700)
        self.app.processEvents()
        self.assertNotEqual(w._grid_sig, signature)

    def test_orphan_pid_reaping_and_cancel_starting_state(self):
        studio.write_job_pid(999, "reserve", exe="C:/app/runtime/python.exe",
                             script="C:/app/colab_t3.py", created_at=1000.0)
        data = studio.json.loads(studio.job_pid_path().read_text(encoding="utf-8"))
        self.assertEqual(data["job"], "reserve")
        self.assertEqual(data["exe"], "C:/app/runtime/python.exe")
        self.assertEqual(data["script"], "C:/app/colab_t3.py")
        self.assertEqual(data["created_at"], 1000.0)
        with patch.object(studio, "is_colab_job_pid", return_value=True) as check, \
                patch.object(studio.cli, "kill_process_tree") as kill:
            self.assertTrue(studio.reap_orphan_job())
            kill.assert_called_once_with(999)
            self.assertEqual(check.call_args.args[1]["job"], "reserve")
        self.assertFalse(studio.job_pid_path().exists())
        studio.write_job_pid(999, "reserve")
        with patch.object(studio, "is_colab_job_pid", return_value=False), \
                patch.object(studio.cli, "kill_process_tree") as kill:
            self.assertFalse(studio.reap_orphan_job())
            kill.assert_not_called()
        self.assertFalse(studio.job_pid_path().exists())
        # Un job invalido/vacio no se mata.
        studio.job_pid_path().write_text(studio.json.dumps({"pid": 999, "job": ""}), encoding="utf-8")
        with patch.object(studio, "is_colab_job_pid", return_value=True) as check, \
                patch.object(studio.cli, "kill_process_tree") as kill:
            self.assertFalse(studio.reap_orphan_job())
            check.assert_not_called()
            kill.assert_not_called()

        w = self.make()
        with patch.object(studio.QMessageBox, "question", return_value=studio.QMessageBox.Yes):
            w.job = "reserve"
            w.starting = True
            w.proc = None
            w.stop()
        self.assertTrue(w.cancelled)
        self.assertTrue(w._cancel_requested)
        w.job = None
        w.starting = False

        captured = {}

        class FakeThread:
            def __init__(self, target=None, daemon=None):
                captured["target"] = target
            def start(self):
                pass

        w.cancelled = False
        with patch.object(studio.threading, "Thread", FakeThread), \
                patch.object(studio.subprocess, "Popen") as popen:
            w.run(["reserve", "--gpu", "G4"])
            with patch.object(studio.QMessageBox, "question", return_value=studio.QMessageBox.Yes):
                w.stop()
            captured["target"]()
            popen.assert_not_called()
        if w.job:
            w.done(1)

    def test_terminate_process_escalates_after_grace(self):
        with patch.object(studio.os, "name", "nt"), \
                patch.object(studio.cli, "run_capture") as run, \
                patch.object(studio.time, "monotonic", side_effect=[0, 0, 10]), \
                patch.object(studio.time, "sleep"):
            run.return_value = Mock(returncode=0)
            studio.terminate_process_gracefully(123, poll=lambda: None, grace=1)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(commands[0], ["taskkill", "/PID", "123", "/T"])
        self.assertEqual(commands[-1], ["taskkill", "/PID", "123", "/T", "/F"])

    def test_terminate_process_skips_grace_when_soft_taskkill_fails(self):
        with patch.object(studio.os, "name", "nt"), \
                patch.object(studio.cli, "run_capture",
                             side_effect=[Mock(returncode=1), Mock(returncode=0)]) as run, \
                patch.object(studio.time, "monotonic") as monotonic, \
                patch.object(studio.time, "sleep") as sleep:
            studio.terminate_process_gracefully(123, poll=lambda: None, grace=5)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(commands, [
            ["taskkill", "/PID", "123", "/T"],
            ["taskkill", "/PID", "123", "/T", "/F"],
        ])
        monotonic.assert_not_called()
        sleep.assert_not_called()

    def test_close_event_confirms_active_job_and_update(self):
        w = self.make()
        w.tasks = {"download"}
        event = Mock()
        with patch.object(studio.QMessageBox, "question", return_value=studio.QMessageBox.No):
            w.closeEvent(event)
        event.ignore.assert_called_once()
        self.assertFalse(w._closing)
        event = Mock()
        with patch.object(studio.QMessageBox, "question", return_value=studio.QMessageBox.Yes):
            w.closeEvent(event)
        event.accept.assert_called_once()
        self.assertTrue(w._closing)
        w._closing = False
        w.tasks = set()
        w.job = "reserve"
        w.starting = True
        w.proc = None
        event = Mock()
        with patch.object(studio.QMessageBox, "question", return_value=studio.QMessageBox.Yes):
            w.closeEvent(event)
        event.ignore.assert_called_once()
        self.assertTrue(w._closing)
        self.assertTrue(w.cancelled)
        self.assertTrue(w._cancel_requested)

    def test_orphan_pid_requires_exact_exe_script_and_start_time(self):
        exe = "C:/app/runtime/python.exe"
        script = "C:/app/colab_t3.py"
        self.assertTrue(studio._cmdline_contains(
            '"C:\\app\\runtime\\python.exe" -u "C:\\app\\colab_t3.py" --session s', exe))
        self.assertTrue(studio._cmdline_contains(
            '"C:\\app\\runtime\\python.exe" -u "C:\\app\\colab_t3.py"', script))
        self.assertFalse(studio._cmdline_contains(
            '"C:\\app\\runtime\\python.exe" -u "C:\\other\\colab_t3.py"', script))
        self.assertFalse(studio._cmdline_contains(
            '"C:\\app\\runtime\\python.exe" -u "C:\\app\\colab_t3.py.bak"', script))
        self.assertFalse(studio._cmdline_contains(
            '"C:\\other\\python.exe" -u "C:\\app\\colab_t3.py"', exe))

        info = {"cmdline": f'"{exe}" -u "{script}"', "args": None, "created": 1000.0}
        data = {"pid": 10, "job": "reserve", "exe": exe, "script": script, "created_at": 1005.0}
        with patch.object(studio, "_process_info", return_value=info):
            self.assertTrue(studio.is_colab_job_pid(10, data))
            self.assertFalse(studio.is_colab_job_pid(10, dict(data, created_at=1200.0)))
            self.assertFalse(studio.is_colab_job_pid(10, dict(data, script="C:/app/otro.py")))
            self.assertFalse(studio.is_colab_job_pid(10, dict(data, exe="C:/app/otro.exe")))
            self.assertFalse(studio.is_colab_job_pid(10, {"pid": 10, "job": "reserve"}))

    def test_posix_ps_fallback_finds_orphan_on_macos(self):
        # Sin /proc (macOS) se usa ps -o lstart= -o command=.
        ps_line = "Sat Dec 19 10:00:00 2026 /usr/bin/python3 -u /x/colab_t3.py --session s\n"
        with patch.object(studio.os, "name", "posix"), \
                patch.object(studio.Path, "exists", return_value=False), \
                patch.object(studio.cli, "run_capture", return_value=SimpleNamespace(stdout=ps_line)) as run:
            info = studio._process_info(4242)
        self.assertIsNotNone(info)
        self.assertIn("/x/colab_t3.py", info["cmdline"])
        self.assertIsNotNone(info["created"])
        self.assertIn("-o", run.call_args.args[0])
        data = {"pid": 4242, "job": "reserve", "exe": "/usr/bin/python3",
                "script": "/x/colab_t3.py", "created_at": info["created"] + 2}
        with patch.object(studio.os, "name", "posix"), \
                patch.object(studio, "_process_info", return_value=info):
            self.assertTrue(studio.is_colab_job_pid(4242, data))
        with patch.object(studio.os, "name", "posix"), \
                patch.object(studio, "_process_info", return_value=dict(info, created=info["created"] + 30)):
            self.assertFalse(studio.is_colab_job_pid(4242, data))

    def test_orphan_pid_posix_args_exact(self):
        info = {"cmdline": "/usr/bin/python3 -u /x/colab_t3.py", "args": ["/usr/bin/python3", "-u", "/x/colab_t3.py"],
                "created": 50.0}
        data = {"pid": 7, "job": "up", "exe": "/usr/bin/python3", "script": "/x/colab_t3.py", "created_at": 50.0}
        with patch.object(studio, "_process_info", return_value=info):
            self.assertTrue(studio.is_colab_job_pid(7, data))
            self.assertFalse(studio.is_colab_job_pid(7, dict(data, script="/x/otro.py")))

    def test_dynamic_categories_and_translated_notes_and_reasons(self):
        w = self.make()
        w.set_language("en")
        self.assertEqual(w.reason_label("unknown-architecture"), "Unknown architecture for vLLM")
        self.assertEqual(w.category_label("Programación"), "Coding")
        nemochonk = next(m for m in studio.models.catalog("Q4_K_M") if m.backend == "vllm-mistral-fork")
        self.assertIn("Official Mistral", w.note_label(nemochonk.note))
        w.set_language("gl")
        self.assertEqual(w.t("More models", "Más modelos"), "Máis modelos")
        self.assertEqual(w.reason_label("unknown-architecture"), "Arquitectura descoñecida para vLLM")
        self.assertIn("Fork oficial", w.note_label(nemochonk.note))
        w.set_language("en")
        audio = studio.models.Model("Audio Model", "org/audio", "a.gguf", "Audio", 1.0, 16, 8192)
        general = studio.models.Model("General Model", "org/gen", "g.gguf", "General", 1.0, 16, 8192)
        w.info = {"gpu_name": "Tesla T4", "vram_gib": 15, "free_gib": 14.56}
        with patch.object(studio.models, "catalog", return_value=[audio, general]):
            w.show_page(1)
            self.assertGreaterEqual(w.category.findData("Audio"), 0)
            w.category.setCurrentIndex(w.category.findData("Audio"))
            self.assertEqual([tile.title for tile in w.tiles], ["Audio Model"])
            self.assertEqual(w.selected[0].category, "Audio")


if __name__ == "__main__":
    unittest.main()
