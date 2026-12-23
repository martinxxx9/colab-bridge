import os
import tempfile
import time
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

import bridge
import colab_t3 as cli
import models


class Logic(unittest.TestCase):
    def test_hourly_balance(self):
        raw = "Current balance: 12.50 compute units\nUsage rate: 3.25/hr\nActive assignments: "
        self.assertEqual(bridge.usage(raw + "1", "es", compact=True), "12.50 unidades   ·   3.25 unidades/h")
        self.assertIn("3.25 units/h total", bridge.usage(raw + "2", compact=True))
        self.assertEqual(bridge.usage("balance: 0", compact=True), "0.00 units")


    def test_reserve_does_not_install(self):
        with patch.object(cli, "PORTABLE", True), patch.object(cli, "ensure_colab_cli"), \
             patch.object(cli, "get_sessions", side_effect=[{}, {"colab-bridge": {"hardware": "G4"}}]), \
             patch.object(cli, "grab_gpu"), patch.object(cli, "load_state", return_value={}), \
             patch.object(cli, "save_state") as save, patch.object(cli, "run_remote", return_value=(
                 0, "", {"ok": True, "gpu_name": "NVIDIA A100", "free_gib": 38})) as run:
            self.assertEqual(cli.main(["reserve", "--gpu", "G4"]), 0)
            self.assertEqual(run.call_args.args[2], {"action": "status"})
            save.assert_not_called()

    def test_no_second_vm(self):
        with patch.object(cli, "ensure_colab_cli"), patch.object(cli, "get_sessions", return_value={}), patch.object(cli, "grab_gpu") as grab:
            self.assertEqual(cli.main(["up", "--existing"]), 1)
            grab.assert_not_called()

    def test_portable(self):
        with patch.object(cli, "PORTABLE", True), patch.object(cli, "run_stream", side_effect=[
                (1, "Backend rejected accelerator"), (1, "HTTP 503"), (0, "ok")]) as run, \
             patch.object(cli.time, "sleep"):
            self.assertEqual(cli.portable_grab("test", "A100,H100,G4", 90, "3h", False), "G4")
            self.assertEqual(run.call_args.args[0][1:3], ["-m", "colab_cli.cli"])

    def test_portable_retry_delay_uses_sixty_second_base(self):
        with patch.object(cli, "PORTABLE", True), patch.object(cli, "emit"), \
             patch.object(cli, "colab_exe", return_value=Path("colab.exe")), \
             patch.object(cli, "colab_command", return_value=["colab"]), \
             patch.object(cli, "run_stream", side_effect=[(1, "HTTP 503"), (0, "ok")]), \
             patch.object(cli, "secrets") as secrets_mock, patch.object(cli, "time") as time_mock:
            # deadline=0+3h; primera ronda: remaining=10800; delay=60+randbelow; tras dormir sigue dentro del plazo.
            time_mock.monotonic.side_effect = [0, 0, 100, 100]
            secrets_mock.randbelow.return_value = 15
            self.assertEqual(cli.portable_grab("test", "A100", 60, "3h", False), "A100")
            time_mock.sleep.assert_called_once_with(75)
            secrets_mock.randbelow.assert_called_once_with(31)

    def test_gpu_failure_classification(self):
        self.assertEqual(cli._gpu_failure_kind("HTTP 400"), "quota")
        self.assertEqual(cli._gpu_failure_kind("[colab] Backend rejected accelerator 'A100'."), "quota")
        self.assertEqual(cli._gpu_failure_kind("HTTP 401"), "auth")
        self.assertEqual(cli._gpu_failure_kind("HTTP 403"), "auth")
        self.assertEqual(cli._gpu_failure_kind("HTTP 412"), "limit")
        self.assertEqual(cli._gpu_failure_kind("HTTP 503"), "capacity")
        self.assertEqual(cli._gpu_failure_kind("requests.exceptions.ReadTimeout"), "capacity")
        self.assertEqual(cli._gpu_failure_kind("error raro"), "other")

    def test_portable_auth_fails_fast_without_retry(self):
        with patch.object(cli, "emit"), \
             patch.object(cli, "colab_exe", return_value=Path("colab.exe")), \
             patch.object(cli, "colab_command", return_value=["colab"]), \
             patch.object(cli, "run_stream", return_value=(1, "HTTP 401")), \
             patch.object(cli, "time") as time_mock:
            time_mock.monotonic.return_value = 0
            with self.assertRaises(cli.ToolError) as error:
                cli.portable_grab("test", "A100,H100", 60, "3h", False)
            self.assertIn("login", str(error.exception))
            time_mock.sleep.assert_not_called()

    def test_portable_quota_exhausted_fails_fast(self):
        with patch.object(cli, "emit"), \
             patch.object(cli, "colab_exe", return_value=Path("colab.exe")), \
             patch.object(cli, "colab_command", return_value=["colab"]), \
             patch.object(cli, "run_stream", return_value=(1, "HTTP 400")), \
             patch.object(cli, "time") as time_mock:
            time_mock.monotonic.return_value = 0
            with self.assertRaises(cli.ToolError) as error:
                cli.portable_grab("test", "A100", 60, "3h", False)
            self.assertIn("Ninguna GPU", str(error.exception))
            time_mock.sleep.assert_not_called()

    def test_portable_backoff_grows_after_consecutive_rounds(self):
        with patch.object(cli, "emit"), \
             patch.object(cli, "colab_exe", return_value=Path("colab.exe")), \
             patch.object(cli, "colab_command", return_value=["colab"]), \
             patch.object(cli, "run_stream", side_effect=[
                 (1, "HTTP 503"), (1, "HTTP 412"), (0, "ok")]), \
             patch.object(cli, "secrets") as secrets_mock, patch.object(cli, "time") as time_mock:
            time_mock.monotonic.side_effect = [0, 0, 50, 200, 300]
            secrets_mock.randbelow.side_effect = [15, 0]
            self.assertEqual(cli.portable_grab("test", "A100", 60, "3h", False), "A100")
            self.assertEqual([call.args[0] for call in time_mock.sleep.call_args_list], [75, 120])
            self.assertEqual([call.args[0] for call in secrets_mock.randbelow.call_args_list], [31, 61])

    def test_portable_skips_high_mem_on_single_shape_gpus(self):
        cmds = []
        def fake_run(cmd, **_kw):
            cmds.append(list(cmd))
            return (0, "ok") if "G4" in cmd else (1, "HTTP 503")
        with patch.object(cli, "emit"), \
             patch.object(cli, "colab_exe", return_value=Path("colab.exe")), \
             patch.object(cli, "colab_command", side_effect=lambda exe, *a: [str(exe), *a]), \
             patch.object(cli, "run_stream", side_effect=fake_run), \
             patch.object(cli, "time") as time_mock:
            time_mock.monotonic.return_value = 0
            self.assertEqual(cli.portable_grab("test", "H100,G4", 60, "3h", True), "G4")
            self.assertEqual(len(cmds), 2)
            for cmd in cmds:
                self.assertNotIn("--high-mem", cmd)

    def test_portable_high_mem_falls_back_to_standard_on_400_and_503(self):
        cmds = []
        def fake_run(cmd, **_kw):
            cmds.append(list(cmd))
            if "--high-mem" in cmd:
                return (1, "HTTP 400 Backend rejected accelerator")
            return (0, "ok")
        with patch.object(cli, "emit"), \
             patch.object(cli, "colab_exe", return_value=Path("colab.exe")), \
             patch.object(cli, "colab_command", side_effect=lambda exe, *a: [str(exe), *a]), \
             patch.object(cli, "run_stream", side_effect=fake_run), \
             patch.object(cli, "time") as time_mock:
            time_mock.monotonic.return_value = 0
            self.assertEqual(cli.portable_grab("test", "A100", 60, "3h", True), "A100")
            self.assertEqual(len(cmds), 2)
            self.assertIn("--high-mem", cmds[0])
            self.assertNotIn("--high-mem", cmds[1])

    def test_portable_backoff_capped_at_max_grab_backoff(self):
        with patch.object(cli, "emit"), \
             patch.object(cli, "colab_exe", return_value=Path("colab.exe")), \
             patch.object(cli, "colab_command", return_value=["colab"]), \
             patch.object(cli, "run_stream", side_effect=[
                 (1, "HTTP 503"), (1, "HTTP 503"), (1, "HTTP 503"), (0, "ok")]), \
             patch.object(cli, "secrets") as secrets_mock, patch.object(cli, "time") as time_mock:
            time_mock.monotonic.side_effect = [0, 0, 100, 200, 400, 500, 700]
            secrets_mock.randbelow.return_value = 0
            self.assertEqual(cli.portable_grab("test", "A100", 60, "3h", False), "A100")
            self.assertEqual([call.args[0] for call in time_mock.sleep.call_args_list], [60, 120, 120])

    def test_expand_gpu_fallback_and_failure_detail(self):
        self.assertEqual(cli.expand_gpu_fallback("G4"), "G4,A100,H100")
        self.assertEqual(cli.expand_gpu_fallback("H100"), "H100,A100,G4")
        self.assertEqual(cli.expand_gpu_fallback("A100"), "A100,H100,G4")
        self.assertEqual(cli.expand_gpu_fallback("L4"), "L4,T4")
        self.assertEqual(cli.expand_gpu_fallback("T4"), "T4")
        self.assertEqual(cli._gpu_failure_detail("HTTP 503 Service Unavailable", used_high_mem=True), "HTTP 503, --high-mem")
        self.assertEqual(cli._gpu_failure_detail("Backend rejected accelerator 'G4'"), "HTTP 400")

    def test_fit(self):
        q = next(models.catalog("Q4_K_M"))
        # Presupuesto real 0.92: en 39 GiB caben 8192 con vision u 16384 sin ella.
        self.assertEqual(q.context(39, True), 8192)
        self.assertEqual(q.context(39, False), 16384)
        self.assertEqual(q.context(79, True), 131072)
        self.assertFalse(q.context(23, False))
        for cap in (14, 22, 39, 79, 94):
            self.assertTrue(any(m.context(cap) for m in models.catalog("Q4_K_M")))

    def test_options(self):
        for quant in ["Q4_K_M", "Q6_K"]:
            for m in models.catalog(quant):
                args = cli.build_parser().parse_args(m.args(8192, False))
                self.assertEqual(cli.resolve_up_options(args, {})["mmproj_file"], "")
                self.assertTrue(args.existing and args.test_tools)
                self.assertEqual(args.tunnel, "ssh")

    def test_hf(self):
        files = ["a.gguf", "../a.gguf", "mmproj.gguf", "name-00001-of-00002.gguf", "sub/b.gguf"]
        with patch.object(models, "hf_json", return_value={"siblings": [{"rfilename": f, "size": 5 * 2**20} for f in files]}):
            self.assertEqual([m.file for m in models.search("https://huggingface.co/b/a")], ["a.gguf", "sub/b.gguf"])

    def test_speed_requires_multiple_tokens(self):
        with patch.object(cli, "emit") as output:
            cli.report_speed({"timings": {"predicted_n": 1, "predicted_per_second": 0.0}})
            output.assert_not_called()
            cli.report_speed({"timings": {"predicted_n": 20, "predicted_per_second": 31.52}})
            output.assert_called_once_with("SPEED=31.5")

    def test_tool_probe(self):
        response = {"choices": [{"message": {"tool_calls": [{"function": {"name": "eco", "arguments": '{"valor":7}'}}]}}]}
        with patch.object(cli, "http_json", side_effect=[(200, response, ""), (200, {}, "")]):
            self.assertTrue(cli.test_tools("http://localhost", "fake", "m"))
            self.assertFalse(cli.test_tools("http://localhost", "fake", "m"))

    def test_bridge_guides_bilingual(self):
        self.assertIn("T3 Code", bridge.guide("T3 Code", 3, "en"))
        self.assertIn("Tu cuenta", bridge.guide("T3 Code", 0, "es"))
        self.assertNotIn("Tu cuenta", bridge.guide("T3 Code", 0, "en"))
        for code in ("en", "es"):
            self.assertIn("Colab Bridge", bridge.app_guide(0, code))
            self.assertEqual(len(bridge.app_steps(code)), 6)
            self.assertEqual(len(bridge.client_steps("OpenCode", code)), 5)
        self.assertIn("5.0 h", bridge.usage("balance: 10\nusage rate: 2.00/hr"))
        self.assertIn("h de saldo", bridge.usage("balance: 10\nusage rate: 2.00/hr", "es"))


if find_spec("PySide6"):
    import studio


@unittest.skipUnless(find_spec("PySide6"), "PySide6 no instalado")
class Desktop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, COLAB_T3_HOME=tmp.name, BRIDGE_OFFLINE="1")
        env.start()
        self.addCleanup(env.stop)
        self.w = studio.Studio()
        self.w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        self.w.poll = Mock()
        self.w.show()
        self.addCleanup(self.w.hide)
        sound = patch.object(studio, "notification_sound")
        self.notify_sound = sound.start()
        self.addCleanup(sound.stop)

    def test_live_progress(self):
        w = self.w
        # El registro de Windows del runner puede desactivar animaciones; aqui
        # probamos la barra activa y test_part4_ui cubre reduce-motion.
        motion = patch.object(studio, "reduce_motion_enabled", return_value=False)
        motion.start()
        self.addCleanup(motion.stop)
        w.job = "reserve"
        w.controls()
        w.consume("Solicitando A100...\n")
        self.assertIn("A100", w.hint.text())
        self.assertEqual(w.progress.frames.interval(), studio.ActivityBar.FRAME_INTERVAL_MS)
        self.assertGreaterEqual(w.progress.frames.interval(), 60)
        self.assertTrue(w.job_time.isVisible())
        self.assertRegex(w.job_time.text(), r"^\d+:\d{2}$")
        self.assertNotIn(w.job_time.text(), w.hint.text())
        self.assertEqual(w.hint.objectName(), "jobStatus")
        w.consume("GPU_RETRY=90.00\n")
        self.assertIn("90 s", w.hint.text())
        w.progress.grab()
        w.job = "up"
        w.selected = (Mock(size=10),)
        w.consume("repo :: model\nTRANSFER_G")
        w.consume("IB=4.50\n")
        self.assertEqual(w.progress.value(), 45)
        self.assertIn("45%", w.hint.text())
        w.progress.grab()
        w.consume("Iniciando llama-server\n")
        self.assertEqual(w.progress.maximum(), 0)
        w.job = None
        w.controls()
        self.assertFalse(w.progress.frames.isActive())
        self.assertTrue(w.job_time.isHidden())

    def test_header_logo_and_status_strip(self):
        w = self.w
        self.assertTrue((studio.ROOT / "colab-logo.png").is_file())
        self.assertFalse(w.logo.pixmap().isNull())
        self.assertEqual(w.logo.toolTip(), "Google Colab")
        self.assertEqual(w.brand.text(), "Colab Bridge")
        self.assertIsInstance(w.hint, studio.HintLabel)
        self.assertNotIn("QLabel#jobStatus", studio.build_style())
        w.job = "reserve"
        w.since = time.monotonic()
        w.stage = "Solicitando GPU  ·  A100"
        w.controls()
        self.assertTrue(w.hint._busy)
        self.assertEqual(w.hint.objectName(), "jobStatus")
        self.assertFalse(w.hint.wordWrap())
        w.job = None
        w.controls()
        self.assertFalse(w.hint._busy)
        self.assertEqual(w.hint.objectName(), "small")
        self.assertTrue(w.hint.wordWrap())

    def test_searching_gpu_stays_highlighted_and_marks_request(self):
        w = self.w
        w.tiles[3].click()
        self.assertEqual(w.gpu, 3)
        w.job = "reserve"
        w.since = time.monotonic()
        w.controls()
        # La pagina sigue activa: la tarjeta elegida conserva su resaltado.
        self.assertTrue(w.body.isEnabled())
        self.assertTrue(w.tiles[3].isChecked())
        self.assertTrue(w.tiles[3].isEnabled())
        self.assertFalse(w.opt_panel.isEnabled())
        self.assertTrue(w.tiles[3].testAttribute(studio.Qt.WA_TransparentForMouseEvents))
        w.consume("Solicitando G4...\n")
        self.assertEqual(w.searching_gpu, "G4")
        self.assertTrue(w.tiles[3].searching)
        self.assertEqual(w.tiles[3].search_label, "SEARCHING…")
        self.assertIn("G4", w.hint.text())
        w.tiles[1].click()  # ignorado mientras busca
        self.assertEqual(w.gpu, 3)
        self.assertTrue(w.tiles[3].isChecked())
        # Peticion combinada: la tarjeta elegida sigue marcada y se resalta la GPU pedida.
        w.job = None
        w.controls()
        w.pick(0)
        w.job = "reserve"
        w.since = time.monotonic()
        w.controls()
        w.consume("Solicitando A100...\n")
        self.assertTrue(w.tiles[0].isChecked())
        self.assertFalse(w.tiles[0].searching)
        self.assertTrue(w.tiles[1].searching)
        self.assertEqual(w.searching_gpu, "A100")
        w.consume("A100 sin capacidad.\n")
        self.assertIsNone(w.searching_gpu)
        self.assertFalse(w.tiles[1].searching)
        w.consume("GPU_RETRY=75.00\n")
        w.tick()
        self.assertIn("75 s", w.hint.text())
        self.assertIsNone(w.searching_gpu)
        w.job = None
        w.controls()
        self.assertTrue(w.opt_panel.isEnabled())
        self.assertFalse(w.tiles[3].testAttribute(studio.Qt.WA_TransparentForMouseEvents))
        self.assertFalse(any(tile.searching for tile in w.tiles))
        w.pick(1)
        self.assertEqual(w.gpu, 1)

    def test_options_available_while_searching(self):
        w = self.w
        w.job = "reserve"
        w.since = time.monotonic()
        w.controls()
        self.assertTrue(w.options.isEnabled())
        self.assertTrue(w.language_menu.isEnabled())
        self.assertTrue(all(not action.isEnabled() for action in w.job_actions))
        actions = {a.text(): a for a in w.options_menu.actions() if a.text()}
        self.assertTrue(actions["Dark theme"].isEnabled())
        actions["Dark theme"].trigger()
        self.assertFalse(w.dark)
        actions["Dark theme"].trigger()
        self.assertTrue(w.dark)
        w.consume("Solicitando G4...\n")
        w.set_language("es")
        # Cambiar de idioma durante la busqueda no detiene la busqueda ni pierde el resaltado.
        self.assertEqual(w.lang, "es")
        self.assertEqual(w.job, "reserve")
        self.assertIn("Solicitando GPU", w.hint.text())
        self.assertIn("G4", w.hint.text())
        self.assertTrue(w.tiles[0].isChecked())
        self.assertTrue(w.tiles[3].searching)
        self.assertEqual(w.tiles[3].search_label, "BUSCANDO…")
        self.assertTrue(w.options.isEnabled())
        self.assertTrue(w.cancel.isVisible())
        w.set_language("en")
        self.assertIn("Requesting GPU", w.hint.text())
        self.assertEqual(w.tiles[3].search_label, "SEARCHING…")
        w.job = None
        w.controls()
        self.assertTrue(all(action.isEnabled() for action in w.job_actions))
        # Durante la instalacion (pagina 1) el idioma no cambia a media tarea, pero Opciones abre.
        w.info = {"gpu_name": "Tesla T4", "free_gib": 14.56, "vram_gib": 15}
        w.show_page(1)
        w.job = "up"
        w.since = time.monotonic()
        w.controls()
        self.assertTrue(w.options.isEnabled())
        self.assertFalse(w.language_menu.isEnabled())
        self.assertTrue(all(not action.isEnabled() for action in w.job_actions))
        self.assertFalse(w.body.isEnabled())
        w.job = None
        w.controls()
        self.assertTrue(w.language_menu.isEnabled())
        self.assertTrue(all(action.isEnabled() for action in w.job_actions))

    def test_guide_shows_all_steps_expanded(self):
        w = self.w
        seen = {}

        def fake_exec(dialog):
            body = dialog.findChild(studio.QTextBrowser)
            seen["text"] = body.toPlainText()
            seen["html"] = body.toHtml()
            seen["picker"] = dialog.findChild(studio.Select).currentData()
            return 0

        with patch.object(studio.QDialog, "exec", fake_exec):
            w.guide()
        self.assertEqual(seen["picker"], "__app__")
        self.assertNotIn("Click a step", seen["text"])
        self.assertNotIn('href="step:', seen["html"])
        for title, body in bridge.app_steps("en"):
            self.assertIn(title, seen["text"])
            self.assertIn(body[:40], seen["text"])
        html = w.guide_html("Connect T3 Code", bridge.client_steps("T3 Code", "en"), 3)
        self.assertNotIn('href="step:', html)
        for _, body in bridge.client_steps("T3 Code", "en"):
            self.assertIn(studio.html.escape(body), html)

    def test_vm_resources(self):
        from remote import agent
        with patch.object(agent.Path, "read_text", return_value="MemTotal: 4194304 kB\nMemAvailable: 1048576 kB"), \
                patch.object(agent.shutil, "disk_usage", return_value=Mock(total=10 << 30, used=2 << 30)):
            data = agent.vm_resources()
        w = self.w
        w.update_vm(dict(data, utilization="42", vram_gib=40, free_gib=20))
        self.assertEqual([bar.value() for _, bar in w.vm_rows.values()], [42, 50, 75, 20])
        w.update_vm({})
        self.assertTrue(all(bar.isHidden() for _, bar in w.vm_rows.values()))

    def test_late_tick_and_usage_timeout(self):
        import subprocess
        w = self.w
        w.page, w.started, w.next_poll, w.elapsed = 2, 100, 160, Mock()
        with patch.object(studio.time, "monotonic", return_value=161):
            w.tick()
        w.poll.assert_called_once()
        w.stats.disconnect()
        received = []
        w.stats.connect(received.append)
        with patch.object(cli, "colab_exe"), patch.object(cli, "colab_env", return_value={}), \
                patch.object(cli, "run_capture", side_effect=subprocess.TimeoutExpired("usage", 20)), \
                patch.object(cli, "run_remote", return_value=(0, "", {})), \
                patch.object(cli, "load_state", return_value={"tunnel_url": "local", "api_key": "fixture", "alias": "test"}), \
                patch.object(cli, "check_endpoint", return_value={"ok": True}), \
                patch.object(studio.threading, "Thread", side_effect=lambda **kw: Mock(start=kw["target"])):
            studio.Studio.poll(w)
        self.assertTrue(received[0]["online"])
        self.assertTrue(received[0]["usage_unavailable"])

    def test_log_fragments_and_bounded_parser(self):
        w = self.w
        w.consume("https://accounts.goo")
        w.consume("gle.com/oauth?fixture=1\n")
        w.consume("https://accounts.google.com/" + "x" * 17000)
        w.consume("fixture=2\nTOOLS=ok\nSPEED=9.8\n")
        for _ in range(100):
            w.consume("x" * 1024 + "\n")
        self.assertNotIn("fixture", w.log.toPlainText())
        self.assertIn("[Google OAuth]", w.log.toPlainText())
        self.assertLessEqual(len(w.buffer), 65536)
        self.assertIn("TOOLS=ok", w.buffer)
        self.assertIn("SPEED=9.8", w.buffer)

    def test_defaults_english_and_dark(self):
        w = self.w
        self.assertEqual(w.lang, "en")
        self.assertTrue(w.dark)
        self.assertTrue(w.property("dark"))
        self.assertIn("Find GPU", w.action.text())
        self.assertEqual(w.help_btn.text(), "Step-by-step guide")
        self.assertEqual(w.details.text(), "View activity")
        self.assertEqual(w.options.objectName(), "menuBtn")
        self.assertEqual(w.release.text(), "Release GPU")
        self.assertFalse(w.release.isEnabled(), "Liberar GPU debe empezar desactivado sin GPU")
        self.assertFalse(w.cancel.isVisible())
        self.assertEqual(w.cancel.objectName(), "stop")
        self.assertEqual(w.cancel.text(), "Cancel search")
        self.assertEqual(w.session, "colab-bridge")
        self.assertNotIn("t3-a100", w.session)
        self.assertIn("colab-bridge", w.session_note.text())
        self.assertNotIn("t3-a100", w.session_note.text())

    def test_language_switch(self):
        w = self.w
        w.set_language("es")
        self.assertEqual(w.lang, "es")
        self.assertIn("Buscar GPU", w.action.text())
        self.assertEqual(w.help_btn.text(), "Guía paso a paso")
        self.assertEqual(w.release.text(), "Liberar GPU")
        self.assertEqual(w.cancel.text(), "Cancelar búsqueda")
        self.assertEqual(w.options.text(), "Opciones  ▾")
        self.assertIn("colab-bridge", w.session_note.text())
        self.assertEqual(w.category_label("Programación"), "Programación")
        w.set_language("en")
        self.assertEqual(w.help_btn.text(), "Step-by-step guide")
        self.assertEqual(w.category_label("Programación"), "Coding")
        # La preferencia se guarda para el próximo arranque.
        self.assertEqual(w.prefs.value("lang"), "en")

    def test_theme_switch(self):
        w = self.w
        self.assertEqual(studio.colors()["window"], studio.PALETTES["dark"]["window"])
        w.preference("dark", False)
        self.assertFalse(w.property("dark"))
        self.assertEqual(studio.colors()["window"], studio.PALETTES["light"]["window"])
        style = studio.build_style()
        self.assertIn(studio.PALETTES["light"]["window"], style)
        self.assertIn("QPushButton#stop", style)
        w.preference("dark", True)
        self.assertTrue(w.property("dark"))

    def test_cancel_is_red_and_combos_are_modern(self):
        style = studio.build_style()
        self.assertIn("QPushButton#stop { background: #e03131; color: #ffffff;", style)
        self.assertIn("QComboBox::down-arrow { image: none;", style)
        self.assertIn("QComboBox::drop-down {", style)
        self.assertNotIn("QComboBox#wait::drop-down", style)
        self.assertTrue(hasattr(studio.Select, "paintEvent"))
        self.assertIsInstance(self.w.destination, studio.Select)
        self.w.preference("dark", False)
        self.assertIn("QPushButton#stop { background: #dc2626; color: #ffffff;", studio.build_style())

    def test_release_button_follows_real_state(self):
        w = self.w
        state = {}
        with patch.object(cli, "load_state", side_effect=lambda: state):
            w.controls()
            self.assertFalse(w.release.isEnabled())
            # La preferencia antigua «reserved» no basta: manda la comprobación real.
            w.prefs.setValue("reserved", True)
            w._probe_reason = "startup"
            w.handle_probe({})
            self.assertFalse(w.pending)
            self.assertFalse(w.release.isEnabled())
            self.assertFalse(w.prefs.value("reserved", True, type=bool))
            # Si Colab confirma la sesión, se activa.
            w._probe_reason = "startup"
            w.handle_probe({w.session: {"hardware": "A100"}})
            self.assertTrue(w.pending)
            self.assertTrue(w.release.isEnabled())
            self.assertIn(w.session, w.hint.text())
            # Tras liberar, vuelve a desactivarse.
            w.job = "down"
            w.done(0)
            self.assertFalse(w.pending)
            self.assertFalse(w.release.isEnabled())

    def test_cancel_search_probes_and_clears(self):
        w = self.w
        with patch.object(cli, "load_state", return_value={}):
            w.pending = True
            w.job = "reserve"
            w.controls()
            self.assertTrue(w.cancel.isVisible())
            self.assertTrue(w.cancel.isEnabled())
            self.assertFalse(w.release.isEnabled())
            w.probe = Mock()
            w.cancelled = True
            w.buffer = "ERROR: cancelado"
            w.done(1)
            self.assertIsNone(w.job)
            self.assertFalse(w.pending)
            self.assertFalse(w.release.isEnabled())
            w.probe.assert_called_once()
            self.assertEqual(w._probe_reason, "after_failure")
            w.handle_probe({})
            # Colab puede asignar tarde: una sola negativa no quita el aviso.
            self.assertFalse(w.alert.isHidden())
            self.assertFalse(w.release.isEnabled())
            for _ in studio.RESERVATION_RECHECK_DELAYS:
                w.handle_probe({})
            self.assertTrue(w.alert.isHidden())
            self.assertFalse(w.release.isEnabled())
            self.assertIn("No active Colab VM", w.hint.text())

    def test_activity_console(self):
        w = self.w
        self.assertTrue(w.console.isHidden())
        self.assertIsInstance(w.log, studio.QTextEdit)
        w.consume("[..] paso uno\nERROR: algo fallo\nhttps://accounts.google.com/o/oauth2/auth?x=1\n")
        text = w.log.toPlainText()
        self.assertIn("[..] paso uno", text)
        self.assertIn("ERROR: algo fallo", text)
        self.assertNotIn("accounts.google.com", text)
        self.assertIn("[Google OAuth]", text)
        w.toggle()
        self.assertFalse(w.console.isHidden())
        self.assertEqual(w.details.text(), "Hide activity")
        w.copy_log()
        self.assertIn("ERROR: algo fallo", self.app.clipboard().text())
        w.clear_log()
        self.assertEqual(w.log.toPlainText(), "")
        w.toggle()
        self.assertEqual(w.details.text(), "View activity")

    def test_resize_and_manual_start(self):
        w = self.w
        self.assertIsNone(w.job)
        for width in [640, 760, 990, 1120]:
            w.resize(width, 780)
            self.app.processEvents()
            self.assertLessEqual(w.body.width(), w.scroll.viewport().width())
            self.assertGreater(w.tiles[0].height(), 104)
        w.tiles[3].click()
        with patch.object(w, "run") as run, patch.object(cli, "_ssh_exe", return_value="ssh"), patch.object(cli, "_ssh_keygen", return_value="keygen"):
            w.action.click()
            self.assertEqual(run.call_args.args[0][:3], ["reserve", "--gpu", "G4"])
            self.assertTrue(w.pending)
            self.assertTrue(w.release.isEnabled())

    def test_overview_fits_without_scroll(self):
        w = self.w
        w.resize(1120, 900)
        self.app.processEvents()
        self.assertEqual(w.scroll.verticalScrollBar().maximum(), 0)
        self.assertGreaterEqual(w.width(), 1000)

    def test_guide_includes_app_and_connections(self):
        steps = bridge.app_steps("en")
        html = self.w.guide_html("Using Colab Bridge", steps, 1)
        self.assertIn("Using Colab Bridge", html)
        self.assertIn("Choose a GPU", html)
        self.assertIn("You are here", html)
        with patch.object(self.w, "job", None):
            self.w.set_language("es")
        html_es = self.w.guide_html("Uso de Colab Bridge", bridge.app_steps("es"), 1)
        self.assertIn("Estás aquí", html_es)
        self.assertIn("Elige una tarjeta de GPU", html_es)

    def test_model_details_and_extra_repos(self):
        w = self.w
        self.assertFalse(w.login.icon().isNull())
        self.assertEqual(len(models.EXTRA_REPOS), len(set(models.EXTRA_REPOS)))
        self.assertFalse(set(models.EXTRA_REPOS).intersection(m.repo for m in models.catalog("Q4_K_M")))
        w.info = {"gpu_name": "T4", "vram_gib": 15, "free_gib": 14}
        w.show_page(1)
        tile = next(t for t in w.tiles if not t.isEnabled())
        selection = w.selected
        with patch.object(w, "model_details") as details:
            tile.info_button.click()
            details.assert_called_once()
            self.assertEqual(details.call_args.args[1], 0)
        self.assertEqual(w.selected, selection)
        content = w.guide_html("Guide", bridge.app_steps(), 0, expanded=1)
        self.assertIn('href="step:1"', content)
        self.assertIn("Billing starts", content)
        self.assertNotIn("paste the code", content)

    def test_gated_and_license_are_shown_everywhere_and_guarded(self):
        w = self.w
        w.info = {"gpu_name": "Tesla T4", "vram_gib": 15, "free_gib": 14}
        model = models.Model(
            "Gated Model", "org/gated-model", "gated.gguf", "General", 4, 48, 8192,
            license="llama3.3", gated=True)
        w.show_page(1)
        w.remote = [model]
        w.refresh()
        tile = w.tiles[0]
        self.assertIn("llama3.3", tile.detail)
        self.assertIn("Gated", tile.badge)
        fields = dict(w.model_detail_fields(model, 8192))
        self.assertEqual(fields["License"], "llama3.3")
        self.assertIn("Gated", fields["Access"])
        with patch.object(w, "run") as run, \
                patch.dict(os.environ, {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""}):
            w.selected = (model, 8192)
            w.next()
        run.assert_not_called()
        self.assertIn("HF_TOKEN", w.last_error)
        with patch.object(w, "run") as run, \
                patch.dict(os.environ, {"HF_TOKEN": "hf_test_secret_12345"}):
            w.selected = (model, 8192)
            w.next()
        run.assert_called_once()
        forwarded = [str(a) for a in run.call_args.args[0]]
        self.assertIn("--needs-hf-token", forwarded)
        self.assertNotIn("hf_test_secret_12345", " ".join(forwarded))

    def test_galego(self):
        w = self.w
        w.set_language("gl")
        self.assertEqual(w.prefs.value("lang"), "gl")
        self.assertIn("Opcións", w.options.text())
        self.assertEqual(w.restart_update.text(), "Reiniciar agora")
        self.assertEqual(w.category_label("General"), "Xeral")
        self.assertEqual(bridge.app_steps("gl")[1][0], "Escoller gráfica")
        for client in bridge.CLIENTS:
            self.assertEqual(bridge.client_steps(client, "gl")[0][0], "A túa conta")
            self.assertNotEqual(bridge.client_text(client, "gl"), bridge.client_text(client))
        w.set_language("en")

    def test_galician_update_confirmation(self):
        w = self.w
        w.set_language("gl")
        with patch.object(studio.os, "name", "nt"):
            with patch.object(studio.QMessageBox, "question", return_value=studio.QMessageBox.No) as question:
                w.result("version", {"tag_name": "v9.9.9"})
        self.assertEqual(question.call_args.args[2],
                         "¿Instalar v9.9.9 automaticamente e reiniciar?")
        w.set_language("en")

    def test_api_only(self):
        w = self.w
        w.destination.setCurrentIndex(1)
        with patch.object(w, "run") as run, patch.object(cli, "_ssh_exe", return_value="ssh"), patch.object(cli, "_ssh_keygen", return_value="keygen"):
            w.action.click()
            w.info = {"gpu_name": "Tesla T4", "free_gib": 14.56, "vram_gib": 15}
            w.show_page(1)
            w.action.click()
            self.assertIn("--no-configure", run.call_args.args[0])
            self.assertFalse(w.config_action.isEnabled())
            with patch.object(cli, "load_state", return_value={"tunnel_url": "http://127.0.0.1:18080/v1", "resolved_model_id": "demo"}):
                w.show_page(2)
            self.assertIn("Copy", w.action.text())
            self.assertNotIn("API key", w.hint.text())

    def test_clients(self):
        for name in studio.bridge.CLIENTS:
            self.w.destination.setCurrentText(name)
            self.assertEqual(self.w.api_only, name not in ("T3 Code", "OpenCode"))
            self.assertIn(name, studio.bridge.guide(name, 3))
            self.assertIn(name, studio.bridge.guide(name, 3, "es"))
        self.w.destination.setCurrentText("OpenCode")
        self.w.info = {"gpu_name": "T4", "vram_gib": 15, "free_gib": 14}
        self.w.show_page(1)
        with patch.object(self.w, "run") as run:
            self.w.next()
            self.assertIn("--secure", run.call_args.args[0])
            self.assertNotIn("--no-configure", run.call_args.args[0])

    def test_recover_then_reconnect(self):
        w = self.w
        st = {"client": "OpenCode", "display_name": "Prueba", "repo": "a/b", "model_file": "a.gguf", "context": 8192}
        with patch.object(w, "run") as run:
            w.result("recover", (st, {"gpu_name": "T4"}, False))
            self.assertEqual(w.page, 2)
            self.assertEqual(w.action.text(), "Open OpenCode")
            run.assert_called_once_with(["reconnect"])
            self.assertTrue(w.release.isEnabled())

    _RECOVERED = {"client": "OpenCode", "display_name": "Prueba", "repo": "a/b",
                  "model_file": "a.gguf", "context": 8192}
    _NO_GPU = {"ok": True, "gpu_name": None, "vram_gib": None, "free_gib": None,
               "compute_capability": "", "gpu_error": "nvidia-smi timeout"}

    def test_change_model_when_gpu_detection_fails(self):
        w = self.w
        for running in (True, False):
            for lang, text in (("en", "VRAM unknown"), ("es", "VRAM desconocida"), ("gl", "VRAM descoñecida")):
                with self.subTest(server_running=running, lang=lang):
                    w.info = None
                    w.show_page(0)
                    w.set_language(lang)
                    w.result("recover", (dict(self._RECOVERED), dict(self._NO_GPU, server_running=running), running))
                    w.change_model()
                    self.assertIn(text, w.subtitle.text())
                    self.assertNotIn("None", w.subtitle.text())
                    self.assertTrue(w.tiles)
                    self.assertTrue(all(t.badge.startswith(text) for t in w.tiles), [t.badge for t in w.tiles])
                    self.assertFalse(w.action.isEnabled())
                    model = w.tiles[0].model_ctx[0]
                    values = [v for _, v in w.model_detail_fields(model, 0)]
                    self.assertEqual(values.count(text), 3)
                    w.fits_only.setChecked(True)
                    self.assertTrue(w.tiles)
                    w.fits_only.setChecked(False)
        w.set_language("en")

    def test_known_gpu_survives_failed_detection(self):
        w = self.w
        for running in (True, False):
            with self.subTest(source="state", server_running=running):
                w.info = None
                w.show_page(0)
                st = dict(self._RECOVERED, gpu_name="Tesla T4", vram_gib=15.0)
                w.result("recover", (st, dict(self._NO_GPU, server_running=running), running))
                w.change_model()
                self.assertIn("Tesla T4   ·   15.0 GiB", w.subtitle.text())
                self.assertIsNotNone(w.selected)
        # Con el servidor vivo casi no queda VRAM libre: ese dato no sirve al caer.
        w.info = {"gpu_name": "Tesla T4", "vram_gib": 15.0, "free_gib": 0.4, "server_running": True}
        w.show_page(2)
        w._show_server_down(dict(self._NO_GPU, server_running=False))
        w.change_model()
        self.assertIn("Tesla T4   ·   15.0 GiB", w.subtitle.text())
        self.assertIsNotNone(w.selected)

    def test_model_page_recovers_when_gpu_responds(self):
        w = self.w
        good = {"status_ok": True, "info": {
            "ok": True, "gpu_name": "Tesla T4", "vram_gib": 15.0, "free_gib": 14.5, "server_running": False}}
        w.result("recover", (dict(self._RECOVERED), dict(self._NO_GPU, server_running=False), False))
        w.change_model()
        w.query.setText("qwen")
        w.metrics({"status_ok": True, "info": dict(self._NO_GPU, server_running=False)})
        self.assertIn("VRAM unknown", w.subtitle.text())
        w.metrics(good)
        self.assertIn("Tesla T4   ·   14.5 GiB", w.subtitle.text())
        self.assertIsNotNone(w.selected)
        self.assertEqual(w.query.text(), "qwen")

        # Seleccion hecha con la VRAM guardada: se conserva al llegar la lectura real.
        w.info = {"gpu_name": "Tesla T4", "vram_gib": 15.0, "free_gib": None, "server_running": False}
        w.show_page(1)
        tile = [t for t in w.tiles if t.isEnabled()][1]
        tile.click()
        w.metrics(good)
        self.assertEqual(w.info["free_gib"], 14.5)
        self.assertEqual((w.selected[0].repo, w.selected[0].file), tile.model_ref)

        # Busqueda en curso: ni se cancela ni vuelve al catalogo.
        w.info = dict(self._NO_GPU, server_running=False)
        w.show_page(1)
        w.query.setText("qwen")
        with patch.object(studio.threading, "Thread"):
            w.lookup()
        serial, note = w.serial, w.note.text()
        w.metrics(good)
        self.assertEqual((w.serial, w.remote, w.note.text(), w.query.text()), (serial, [], note, "qwen"))
        found = models.Model("Externo", "org/externo", "externo.gguf", "General", 4, 48, 8192)
        w.results(serial, [found])
        self.assertEqual([t.model_ref for t in w.tiles], [("org/externo", "externo.gguf")])

    def test_auto_down(self):
        self.w.info = {"gpu_name": "T4"}
        self.w.preference("auto_down", True)
        with patch.object(self.w, "run") as run:
            self.w.closeEvent(Mock())
            self.assertEqual(run.call_args.args[0][0], "down")
            self.assertTrue(self.w.exit_after_down)

    def test_restart_detaches_and_quits(self):
        self.w.info = None
        self.w.pending = False
        self.w.job = None
        with patch.object(studio.QProcess, "startDetached", return_value=True) as start, \
                patch.object(studio.QApplication, "quit") as quit:
            self.w.restart(Path("C:/new/Colab-Bridge.exe"))
        start.assert_called_once()
        quit.assert_called_once()

    def test_restart_pending_becomes_available_after_release(self):
        w = self.w
        executable = Path("C:/new/Colab-Bridge.exe")
        w.info = {"server_running": True}
        w.pending = True
        w.job = None
        with patch.object(studio.QProcess, "startDetached") as start:
            w.restart(executable)
        start.assert_not_called()
        self.assertEqual(w.pending_restart, executable)
        self.assertTrue(w.restart_update.isHidden())
        w.info = None
        w.pending = False
        w.controls()
        self.assertFalse(w.restart_update.isHidden())
        with patch.object(studio.QProcess, "startDetached", return_value=True) as start:
            with patch.object(studio.QApplication, "quit") as quit:
                w.restart_update.click()
        start.assert_called_once()
        quit.assert_called_once()

    def test_download_restarts_without_opening_folder(self):
        executable = Path("C:/new/Colab-Bridge.exe")
        with patch.object(self.w, "restart") as restart, \
                patch.object(studio.QDesktopServices, "openUrl") as open_url:
            self.w.result("download", executable)
        restart.assert_called_once_with(executable)
        open_url.assert_not_called()

    def test_t4_suggestion(self):
        w = self.w
        w.info = {"gpu_name": "Tesla T4", "free_gib": 14.56, "vram_gib": 15}
        w.show_page(1)
        self.assertEqual(w.selected[0].repo, "unsloth/Qwen3.5-9B-GGUF")
        self.assertEqual(w.selected[1], 131072)
        w.category.setCurrentIndex(w.category.findData("General"))
        self.assertEqual(w.selected[0].category, w.category.currentData())
        self.assertEqual(w.category.currentText(), "General")
        w.set_language("es")
        w.show_page(1)
        w.category.setCurrentIndex(w.category.findData("General"))
        self.assertEqual(w.category.currentText(), "General")
        self.assertEqual(w.selected[0].category, w.category.currentData())

    def test_vram_filter(self):
        w = self.w
        w.info = {"gpu_name": "Tesla T4", "free_gib": 14.56, "vram_gib": 15}
        w.show_page(1)
        count = sum(tile.isEnabled() for tile in w.tiles)
        self.assertGreater(count, 0)
        self.assertLess(count, len(w.tiles))
        w.fits_only.setChecked(True)
        self.assertEqual(len(w.tiles), count)
        self.assertTrue(all(tile.isEnabled() for tile in w.tiles))
        self.assertTrue(w.tiles[0].isChecked())
        w.info["free_gib"] = 0.1
        w.refresh()
        self.assertFalse(w.tiles)
        self.assertFalse(w.action.isEnabled())
        self.assertIn("Auto", w.hint.text())
        w.results(w.serial, ["example/model"])
        self.assertFalse(w.fits_only.isEnabled())
        self.assertEqual(len(w.tiles), 1)
        w.reset()
        self.assertTrue(w.fits_only.isEnabled())

    def test_flow(self):
        w = self.w
        w.install_auto = False
        w.job = "reserve"
        w.buffer = 'GPU_INFO={"gpu_name":"A100","vram_gib":40,"free_gib":39}\n'
        w.done(0)
        self.assertEqual(w.page, 1)
        w.context.setCurrentIndex(1)
        w.vision.setChecked(False)
        w.quant.setCurrentIndex(1)
        self.assertTrue(w.selected)
        w.job = "up"
        w.buffer = "TOOLS=ok\nSPEED=42.5"
        w.done(0)
        self.assertEqual(w.page, 2)
        w.tick()
        self.assertIn("42.5", w.elapsed.text())
        w.job = "down"
        w.done(0)
        self.assertEqual(w.page, 0)
        self.assertFalse(w.release.isEnabled())

    def test_gpu_found_notification(self):
        w = self.w
        w.install_auto = False
        w.job = "reserve"
        w.buffer = 'GPU_INFO={"gpu_name":"Tesla T4","vram_gib":15,"free_gib":14}\n'
        with patch.object(studio.QApplication, "alert") as alert:
            w.done(0)
        self.notify_sound.assert_called_once()
        alert.assert_called_once()
        self.assertIn("GPU found", w.hint.text())
        self.assertIn("Tesla T4", w.hint.text())
        w.set_language("es")
        w.notify_gpu_found({"gpu_name": "Tesla T4"})
        self.assertIn("GPU encontrada", w.hint.text())
        w.set_language("en")
        # Se puede desactivar desde Opciones y la preferencia se conserva.
        actions = {a.text(): a for a in w.options_menu.actions() if a.text()}
        action = actions["Notify when GPU is found"]
        self.assertTrue(action.isChecked())
        action.trigger()
        self.assertFalse(action.isChecked())
        self.assertFalse(w.prefs.value("notify_gpu", True, type=bool))
        self.notify_sound.reset_mock()
        w.show_page(0)
        w.job = "reserve"
        w.buffer = 'GPU_INFO={"gpu_name":"Tesla T4","vram_gib":15,"free_gib":14}\n'
        with patch.object(studio.QApplication, "alert") as alert:
            w.done(0)
        self.notify_sound.assert_not_called()
        alert.assert_not_called()
        self.assertIn("GPU found", w.hint.text())
        actions = {a.text(): a for a in w.options_menu.actions() if a.text()}
        actions["Notify when GPU is found"].trigger()
        self.assertTrue(w.prefs.value("notify_gpu", True, type=bool))
        w.set_language("es")
        actions = {a.text(): a for a in w.options_menu.actions() if a.text()}
        self.assertIn("Avisar al encontrar GPU", actions)

    def test_received_gpu_updates_menu_selection(self):
        w = self.w
        w.install_auto = False
        w.pick(3)  # Se pidio G4.
        w.prefs.setValue("gpu", "G4")
        w.job = "reserve"
        w.buffer = 'GPU_INFO={"gpu_name":"Tesla T4","vram_gib":15,"free_gib":14}\n'
        w.done(0)
        self.assertEqual(w.page, 1)
        self.assertTrue(w.info["gpu_name"].startswith("Tesla T4"))
        self.assertEqual(w.gpu, 5)
        self.assertEqual(w.prefs.value("gpu"), "T4")
        w.show_page(0)
        self.assertEqual(w.gpu, 5)
        self.assertTrue(w.tiles[5].isChecked())
        self.assertTrue(w.alert.isHidden())
        self.assertEqual(studio.gpu_index_for_name("NVIDIA RTX PRO 6000 Blackwell"), 3)
        self.assertIsNone(studio.gpu_index_for_name("GPU desconocida"))

    def test_process(self):
        w = self.w
        w.run(["--version"])
        deadline = time.monotonic() + 10
        while w.job and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertIn(cli.VERSION, w.buffer)
        self.assertIsNone(w.job)
