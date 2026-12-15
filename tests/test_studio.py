import os
import unittest
from unittest.mock import patch, Mock
from pathlib import Path
import tempfile
import time

import colab_t3 as cli
import models


class Logic(unittest.TestCase):
    def test_reserve_does_not_install(self):
        with patch.object(cli, "PORTABLE", True), patch.object(cli,"ensure_colab_cli"), \
             patch.object(cli,"get_sessions",side_effect=[{},{"t3-a100":{"hardware":"G4"}}]), \
             patch.object(cli,"grab_gpu"), patch.object(cli,"load_state",return_value={}), \
             patch.object(cli,"save_state") as save, patch.object(cli,"run_remote",return_value=(
                 0,"",dict(ok=True,gpu_name="NVIDIA A100",free_gib=38))) as run:
            self.assertEqual(cli.main(["reserve","--gpu","G4"]),0)
            self.assertEqual(run.call_args.args[2],{"action":"status"})
            save.assert_not_called()

    def test_no_second_vm(self):
        with patch.object(cli,"ensure_colab_cli"),patch.object(cli,"get_sessions",return_value={}),patch.object(cli,"grab_gpu") as grab:
            self.assertEqual(cli.main(["up","--existing"]),1)
            grab.assert_not_called()

    def test_portable(self):
        with patch.object(cli,"PORTABLE",True),patch.object(cli,"run_stream",side_effect=[
             (1,"Backend rejected accelerator"), (1,"HTTP 503"), (0,"ok")]) as run:
            self.assertEqual(cli.portable_grab("test","A100,H100,G4",90,"3h",False),"G4")
            self.assertEqual(run.call_args.args[0][1:3],["-m","colab_cli.cli"])

    def test_fit(self):
        q = next(models.catalog("Q4_K_M"))
        self.assertEqual(q.context(39,True),32768)
        self.assertEqual(q.context(79,True),131072)
        self.assertFalse(q.context(23,False))
        for cap in (14,22,39,79,94):
            self.assertTrue(any(m.context(cap) for m in models.catalog("Q4_K_M")))

    def test_options(self):
        for quant in ["Q4_K_M","Q6_K"]:
            for m in models.catalog(quant):
                args = cli.build_parser().parse_args(m.args(8192,False))
                self.assertEqual(cli.resolve_up_options(args,{})["mmproj_file"],"")
                self.assertTrue(args.existing and args.test_tools)
                self.assertEqual(args.tunnel,"ssh")

    def test_hf(self):
        files = ["a.gguf","../a.gguf","mmproj.gguf","name-00001-of-00002.gguf","sub/b.gguf"]
        with patch.object(models,"hf_json",return_value={"siblings":[{"rfilename":f,"size":5000} for f in files]}):
            self.assertEqual([m.file for m in models.search("https://huggingface.co/b/a")],["a.gguf","sub/b.gguf"])

    def test_speed_requires_multiple_tokens(self):
        with patch.object(cli, "emit") as output:
            cli.report_speed({"timings": {"predicted_n": 1, "predicted_per_second": 0.0}})
            output.assert_not_called()
            cli.report_speed({"timings": {"predicted_n": 20, "predicted_per_second": 31.52}})
            output.assert_called_once_with("SPEED=31.5")

    def test_tool_probe(self):
        response = {"choices":[{"message":{"tool_calls":[{"function":{"name":"eco","arguments":'{"valor":7}'}}]}}]}
        with patch.object(cli,"http_json",side_effect=[(200,response,""),(200,{},"")]):
            self.assertTrue(cli.test_tools("http://localhost","fake","m"))
            self.assertFalse(cli.test_tools("http://localhost","fake","m"))


try:
    import studio
except ModuleNotFoundError as e:
    if e.name!="PySide6":
        raise
    studio = None


@unittest.skipUnless(studio,"PySide6 no instalado")
class Desktop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ,COLAB_T3_HOME=tmp.name,BRIDGE_OFFLINE="1")
        env.start()
        self.addCleanup(env.stop)
        self.w = studio.Studio()
        self.w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        self.w.poll = Mock()
        self.w.show()
        self.addCleanup(self.w.hide)

    def test_resize_and_manual_start(self):
        w = self.w
        self.assertIsNone(w.job)
        for width in [590,990]:
            w.resize(width,720)
            self.app.processEvents()
            self.assertLessEqual(w.body.width(),w.scroll.viewport().width())
            self.assertGreater(w.tiles[0].height(),100)
        w.tiles[3].click()
        with patch.object(w,"run") as run,patch.object(cli,"_ssh_exe",return_value="ssh"),patch.object(cli,"_ssh_keygen",return_value="keygen"):
            w.action.click()
            self.assertEqual(run.call_args.args[0][:3],["reserve","--gpu","G4"])

    def test_api_only(self):
        w = self.w
        w.destination.setCurrentIndex(1)
        with patch.object(w,"run") as run, patch.object(cli,"_ssh_exe",return_value="ssh"), patch.object(cli,"_ssh_keygen",return_value="keygen"):
            w.action.click()
            w.info = dict(gpu_name="Tesla T4",free_gib=14.56,vram_gib=15)
            w.show_page(1)
            w.action.click()
            self.assertIn("--no-configure",run.call_args.args[0])
            self.assertFalse(w.config_action.isEnabled())
            with patch.object(cli,"load_state",return_value={"tunnel_url":"http://127.0.0.1:18080/v1","resolved_model_id":"demo"}):
                w.show_page(2)
            self.assertIn("Copiar",w.action.text())
            self.assertNotIn("API key",w.hint.text())

    def test_clients(self):
        for name in studio.bridge.CLIENTS:
            self.w.destination.setCurrentText(name)
            self.assertEqual(self.w.api_only,name not in ("T3 Code","OpenCode"))
            self.assertIn(name,studio.bridge.guide(name,3))
        self.w.destination.setCurrentText("OpenCode")
        self.w.info=dict(gpu_name="T4",vram_gib=15,free_gib=14)
        self.w.show_page(1)
        with patch.object(self.w,"run") as run:
            self.w.next()
            self.assertIn("--secure",run.call_args.args[0])
            self.assertNotIn("--no-configure",run.call_args.args[0])

    def test_recover_then_reconnect(self):
        w=self.w
        st=dict(client="OpenCode",display_name="Prueba",repo="a/b",model_file="a.gguf",context=8192)
        with patch.object(w,"run") as run:
            w.result("recover",(st,dict(gpu_name="T4"),False))
            self.assertEqual(w.page,2)
            self.assertEqual(w.action.text(),"Abrir OpenCode")
            run.assert_called_once_with(["reconnect"])

    def test_auto_down(self):
        self.w.info=dict(gpu_name="T4")
        self.w.preference("auto_down",True)
        with patch.object(self.w,"run") as run:
            self.w.closeEvent(Mock())
            self.assertEqual(run.call_args.args[0][0],"down")
            self.assertTrue(self.w.exit_after_down)

    def test_dark(self):
        self.w.preference("dark",True)
        self.assertTrue(self.w.property("dark"))
        self.w.preference("dark",False)
        self.assertFalse(self.w.property("dark"))

    def test_t4_suggestion(self):
        w = self.w
        w.info = dict(gpu_name="Tesla T4",free_gib=14.56,vram_gib=15)
        w.show_page(1)
        self.assertEqual(w.selected[0].repo,"unsloth/Qwen3-8B-GGUF")
        self.assertEqual(w.selected[1],32768)
        w.category.setCurrentIndex(1)
        self.assertEqual(w.selected[0].category,w.category.currentText())

    def test_flow(self):
        w = self.w
        w.install_auto=False
        w.job="reserve"
        w.buffer='GPU_INFO={"gpu_name":"A100","vram_gib":40,"free_gib":39}\n'
        w.done(0)
        self.assertEqual(w.page,1)
        w.context.setCurrentIndex(1)
        w.vision.setChecked(False)
        w.quant.setCurrentIndex(1)
        self.assertTrue(w.selected)
        w.job="up"
        w.buffer="TOOLS=ok\nSPEED=42.5"
        w.done(0)
        self.assertEqual(w.page,2)
        w.tick()
        self.assertIn("42.5",w.elapsed.text())
        w.job="down"
        w.done(0)
        self.assertEqual(w.page,0)

    def test_process(self):
        w = self.w
        w.run(["--version"])
        deadline=time.monotonic()+10
        while w.job and time.monotonic()<deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertIn(cli.VERSION,w.buffer)
        self.assertIsNone(w.job)

