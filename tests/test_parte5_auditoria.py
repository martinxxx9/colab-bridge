"""Pruebas offline de la parte 5 de la auditoria 1.5.5 (catalogo, vision, UI y textos)."""
import json
import os
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import colab_t3 as ct  # noqa: E402

if find_spec("PySide6"):
    import studio  # noqa: E402


class DownStopMarkerTests(unittest.TestCase):
    def _env(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(home)}))
        return home

    def test_sessions_confirm_empty_requires_explicit_server_marker(self):
        self.assertTrue(ct.sessions_confirm_empty(
            "\x1b[32m[colab] No active sessions found on server.\x1b[0m\n"))
        self.assertFalse(ct.sessions_confirm_empty(""))
        self.assertFalse(ct.sessions_confirm_empty("Active sessions: none\n"))
        self.assertFalse(ct.sessions_confirm_empty(
            "[s] https://example.test | Hardware: A100 | Shape: Standard | Variant: GPU\n"))

    def test_failed_stop_with_empty_unparseable_sessions_keeps_recovery(self):
        self._env()
        ct.state_path().parent.mkdir(parents=True, exist_ok=True)
        ct.state_path().write_text(json.dumps({
            "session": "s", "active": True, "api_key": "secret",
            "tunnel_mode": "ssh", "tunnel_url": "http://127.0.0.1:18080/v1",
        }), encoding="utf-8")
        args = ct.build_parser().parse_args(["down", "--session", "s"])
        # Formato nuevo/vacio sin el marcador explicito: no se puede dar por parada.
        for sessions_output in ("", "No sessions\n"):
            with self.subTest(output=sessions_output), \
                    mock.patch.object(ct, "colab_exe", return_value=Path(__file__)), \
                    mock.patch.object(ct, "run_stream", side_effect=[
                        (1, "session not found"), (0, sessions_output)]), \
                    mock.patch.object(ct, "stop_local_tunnel") as stop:
                with self.assertRaises(ct.ToolError) as error:
                    ct.cmd_down(args)
                self.assertIn("conserva la recuperacion", str(error.exception))
                stop.assert_not_called()
            disk = json.loads(ct.state_path().read_text(encoding="utf-8"))
            self.assertTrue(disk["active"])
            self.assertEqual(disk["api_key"], "secret")


class ReconnectOpenCodeTests(unittest.TestCase):
    def _state(self):
        return {
            "active": True, "api_key": "k", "session": "s", "alias": "m",
            "resolved_model_id": "m", "provider": "colab", "display_name": "M",
            "context": 4096, "output": 2048, "configured": True,
            "opencode_config": "C:/tmp/opencode.jsonc", "tunnel_mode": "ssh",
            "tunnel_url": "http://127.0.0.1:18080/v1", "local_port": 18080,
            "remote_port": 8080,
        }

    def test_reconnect_same_ssh_url_rewrites_opencode(self):
        state = self._state()
        args = type("Args", (), {})()
        with mock.patch.object(ct, "load_state", return_value=state), \
                mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab")), \
                mock.patch.object(ct, "get_sessions", return_value={"s": {"hardware": "A100"}}), \
                mock.patch.object(ct, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(ct, "open_ssh_tunnel",
                                  return_value=("http://127.0.0.1:18080/v1", 4321)), \
                mock.patch.object(ct, "save_state"), \
                mock.patch.object(ct, "_save_opencode") as save_opencode:
            rc = ct.cmd_reconnect(args)
        self.assertEqual(rc, 0)
        save_opencode.assert_called_once_with(
            state, base_url="http://127.0.0.1:18080/v1",
            context=4096, output=2048, served_model_id="m")


class VisionSmokeContractTests(unittest.TestCase):
    def _run_up(self, args_extra):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        bootstrap = {"ok": True, "reused": False, "gpu_name": "NVIDIA A100",
                     "vram_gib": 40.0, "driver": "1", "context": 8192, "output": 4096,
                     "alias": ct.DEFAULT_ALIAS, "served_model_id": ct.DEFAULT_ALIAS,
                     "port": 8090, "api_key": "k", "instance_id": "i", "config_hash": "h"}
        args = ct.build_parser().parse_args([
            "up", "--session", "s", "--no-configure", "--tunnel", "ssh", *args_extra])
        seen = {}

        def smoke(base, key, model, backend="llamacpp", has_vision=False, vision_report=None):
            seen["has_vision"] = has_vision
            return True, "0.2s"

        patches = [
            mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")),
            mock.patch.object(ct, "get_sessions", return_value={"s": {"hardware": "A100"}}),
            mock.patch.object(ct, "ensure_ssh_identity", return_value=Path("key")),
            mock.patch.object(ct, "port_in_use", return_value=False),
            mock.patch.object(ct, "run_remote", return_value=(0, "", bootstrap)),
            mock.patch.object(ct, "open_ssh_tunnel",
                              return_value=("http://127.0.0.1:18080/v1", 123)),
            mock.patch.object(ct, "check_endpoint",
                              return_value={"ok": True, "health_status": 200,
                                            "models_status": 200,
                                            "models": [ct.DEFAULT_ALIAS], "detail": ""}),
            mock.patch.object(ct, "smoke_chat", side_effect=smoke),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.assertEqual(ct.cmd_up(args), 0)
        return json.loads(ct.state_path().read_text(encoding="utf-8")), seen

    def test_manual_gguf_vision_without_mmproj_skips_vision_smoke(self):
        state, seen = self._run_up([
            "--repo", "org/custom-GGUF", "--model-file", "model-Q4_K_M.gguf", "--vision"])
        self.assertEqual(state.get("mmproj_file"), "")
        self.assertFalse(seen["has_vision"])
        self.assertFalse(state["vision_ok"])

    def test_default_gguf_with_mmproj_runs_vision_smoke(self):
        state, seen = self._run_up([])
        self.assertTrue(state.get("mmproj_file"))
        self.assertTrue(seen["has_vision"])
        self.assertTrue(state["vision_ok"])


@unittest.skipUnless(find_spec("PySide6"), "PySide6 no instalado")
class ServerDownOnlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.dict(os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1"))
        self.state = {
            "active": True, "tunnel_mode": "ssh", "session": "test",
            "api_key": "fixture", "display_name": "Test model",
            "repo": "a/b", "model_file": "b.gguf", "context": 8192,
            "alias": "m", "resolved_model_id": "m",
            "tunnel_url": "http://127.0.0.1:18080/v1",
        }
        self.enterContext(mock.patch.object(
            studio.cli, "load_state", side_effect=lambda *a, **k: dict(self.state)))
        self.enterContext(mock.patch.object(studio.cli, "save_state"))
        self.enterContext(mock.patch.object(studio.cli, "stop_local_tunnel"))
        self.enterContext(mock.patch.object(studio.Studio, "poll"))
        self.enterContext(mock.patch.object(studio.Studio, "background"))
        self.enterContext(mock.patch.object(studio, "notification_sound"))

    def window(self):
        w = studio.Studio()
        w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        w.show()
        self.addCleanup(w.hide)
        self.addCleanup(w.timer.stop)
        return w

    def test_online_endpoint_does_not_alert_server_down(self):
        w = self.window()
        info = {"ok": True, "server_running": True, "gpu_name": "T4",
                "vram_gib": 15, "free_gib": 14, "temperature": 40,
                "utilization": 0, "model_ids": ["m"]}
        w.result("recover", (self.state, info, True))
        self.assertEqual(w.page, 2)
        down = dict(info, server_running=False)
        data = {"generation": w.poll_generation, "page": 2, "status_ok": True,
                "online": True, "usage_raw": "", "info": down}
        for _ in range(4):
            w.metrics(data)
        self.assertEqual(w.server_down_streak, 0)
        self.assertFalse(w._server_down_notified)
        self.assertTrue(w.alert.isHidden())
        self.assertIn("connected", w.server_label.text().lower())


if __name__ == "__main__":
    unittest.main()
