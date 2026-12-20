"""Pruebas offline de la parte 5 de la auditoria 1.5.5 (catalogo, vision, UI y textos)."""
import io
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

import bridge  # noqa: E402
import colab_t3 as ct  # noqa: E402
import models  # noqa: E402

if find_spec("PySide6"):
    import studio  # noqa: E402


class CatalogCoherenceTests(unittest.TestCase):
    def _gguf_rows(self):
        return json.loads((ROOT / "catalog.json").read_text(encoding="utf-8-sig"))

    def _st_rows(self):
        return json.loads((ROOT / "catalog_safetensors.json").read_text(encoding="utf-8-sig"))

    def _urlopen(self, gguf_rows, st_rows):
        gguf = json.dumps(gguf_rows).encode("utf-8")
        st = json.dumps(st_rows).encode("utf-8")
        return lambda url, **kwargs: io.BytesIO(
            st if url.endswith("catalog_safetensors.json") else gguf)

    def test_bundled_catalogs_pass_coherence_validation(self):
        self.assertTrue(models.valid_gguf_rows(self._gguf_rows()))
        self.assertTrue(models.valid_safetensors_rows(self._st_rows()))

    def test_incoherent_gguf_rows_are_rejected(self):
        rows = self._gguf_rows()
        zero = [list(row) for row in rows[:1]][0]
        zero[3] = 0
        self.assertFalse(models.valid_gguf_row(zero))
        # Shards sin el conjunto completo o desordenados.
        sharded = next(list(row) for row in rows if "-00001-of-" in row[8])
        self.assertTrue(models.valid_gguf_row(sharded))
        missing = list(sharded)
        missing[8] = ",".join(sharded[8].split(",")[:-1])
        self.assertFalse(models.valid_gguf_row(missing))
        unordered = list(sharded)
        unordered[8] = ",".join(reversed(sharded[8].split(",")))
        self.assertFalse(models.valid_gguf_row(unordered))
        # Duplicados por nombre o por repo+archivo.
        self.assertFalse(models.valid_gguf_rows([rows[0], list(rows[0])]))
        same_file = list(rows[0])
        same_file[0] = "Otro nombre"
        self.assertFalse(models.valid_gguf_rows([rows[0], same_file]))
        # Una fila sin archivos que declara q6 tambien genera -Q6_K.gguf:
        # choca con otra fila explicita de ese mismo archivo.
        implicit = ["Implicito", "example/Test-GGUF", "General", 1, 2, 48, 8192]
        self.assertTrue(models.valid_gguf_row(implicit))
        explicit = ["Explicito Q6", "example/Test-GGUF", "General", 1, None, 48, 8192,
                    "", "Test-Q6_K.gguf"]
        self.assertTrue(models.valid_gguf_row(explicit))
        self.assertFalse(models.valid_gguf_rows([implicit, explicit]))

    def test_incoherent_safetensors_rows_are_rejected(self):
        rows = self._st_rows()
        self.assertTrue(models.valid_safetensors_row(rows[0]))
        no_kv = dict(rows[0])
        no_kv.pop("kv_kib")
        self.assertFalse(models.valid_safetensors_row(no_kv))
        low_download = dict(rows[0], download_gib=10.0)
        self.assertFalse(models.valid_safetensors_row(low_download))
        # Solo file_sizes incoherente: size_gib y download_gib siguen cuadrando.
        bad_sizes = dict(rows[0], file_sizes=list(rows[0]["file_sizes"]))
        bad_sizes["file_sizes"][0] -= 2**30
        self.assertFalse(models.valid_safetensors_row(bad_sizes))
        zero = dict(rows[0], size_gib=0)
        self.assertFalse(models.valid_safetensors_row(zero))
        self.assertFalse(models.valid_safetensors_rows([rows[0], dict(rows[0])]))

    def test_sync_skips_bad_row_with_warning_and_keeps_good_rows(self):
        rows = self._gguf_rows()
        st_rows = self._st_rows()
        bad = list(rows[0])
        bad[0] = "Fila rota"
        bad[3] = 0
        rows_with_bad = rows + [bad]
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "catalog.json"
            with mock.patch.object(bridge, "urlopen",
                                   side_effect=self._urlopen(rows_with_bad, st_rows)):
                with self.assertWarns(RuntimeWarning):
                    count = bridge.sync_catalog(dest)
            self.assertEqual(count, len(rows))
            self.assertIsInstance(count, bridge.CatalogSyncResult)
            written = json.loads(dest.read_text(encoding="utf-8"))
            self.assertEqual(len(written), len(rows))
            self.assertNotIn("Fila rota", [row[0] for row in written])
            self.assertTrue(count.warnings)
            self.assertTrue(any("fila" in item for item in count.warnings))

    def test_sync_fails_clearly_when_every_row_is_bad(self):
        rows = self._gguf_rows()
        bad = list(rows[0])
        bad[3] = 0
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "catalog.json"
            with mock.patch.object(bridge, "urlopen",
                                   side_effect=self._urlopen([bad], self._st_rows())):
                with self.assertWarns(RuntimeWarning):
                    with self.assertRaises(ValueError) as error:
                        bridge.sync_catalog(dest)
            self.assertIn("sin filas v", str(error.exception).lower())
            self.assertFalse(dest.exists())

    def test_loader_skips_bad_row_with_warning_instead_of_silent_fallback(self):
        rows = self._gguf_rows()
        extra = list(rows[0])
        extra[0] = "Duplicada"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "catalog.json"
            path.write_text(json.dumps([rows[0], extra]), encoding="utf-8")
            models._catalog_rows.cache_clear()
            with self.assertWarns(RuntimeWarning):
                loaded = [m for m in models.catalog("Q4_K_M", path) if m.format == "gguf"]
            self.assertEqual([m.repo for m in loaded], [rows[0][1]])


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

    def test_online_true_clears_server_down_even_if_status_fails(self):
        w = self.window()
        info = {"ok": True, "server_running": True, "gpu_name": "T4",
                "vram_gib": 15, "free_gib": 14, "temperature": 40,
                "utilization": 0, "model_ids": ["m"]}
        w.result("recover", (self.state, info, True))
        down = dict(info, server_running=False)
        base = {"generation": w.poll_generation, "page": 2, "status_ok": True,
                "online": False, "usage_raw": "", "info": down}
        for _ in range(3):
            w.metrics(base)
        self.assertFalse(w.alert.isHidden())
        self.assertTrue(w._server_down_notified)
        w.metrics(dict(base, status_ok=False, online=True, info={}))
        self.assertEqual(w.server_down_streak, 0)
        self.assertFalse(w._server_down_notified)
        self.assertTrue(w.alert.isHidden())
        self.assertIn("connected", w.server_label.text().lower())

    def test_connection_screen_uses_connection_details_with_output_and_vision(self):
        self.state.update(context=32768, output=8192, vision_ok=True, tools_ok=True)
        w = self.window()
        w.show_page(2)
        details = bridge.connection_details(self.state, w.lang)
        text = w.connection_details_label.text()
        self.assertEqual(text, details["text"])
        self.assertTrue(details["vision"])
        self.assertEqual(details["output"], 8192)
        self.assertIn("8192", text.replace(",", ""))
        label_out = {"es": "Salida máxima", "gl": "Saída máxima"}.get(w.lang, "Max output")
        label_vision = {"es": "Visión", "gl": "Visión"}.get(w.lang, "Vision")
        self.assertIn(label_out, text)
        self.assertIn(label_vision, text)


if __name__ == "__main__":
    unittest.main()
