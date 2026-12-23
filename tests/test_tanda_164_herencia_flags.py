"""Un `up` pelado o un reintento desde la UI conservan los flags de su sesion."""
import contextlib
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

import colab_t3 as cli  # noqa: E402

if find_spec("PySide6"):
    import studio

KEY = "clave-guardada"
URL = "http://127.0.0.1:18080/v1"


class Vault:
    """Llavero en memoria: nunca se toca el del sistema."""

    def __init__(self, **items):
        self.items = dict(items)

    def get_password(self, _service, name):
        return self.items.get(name)

    def set_password(self, _service, name, secret):
        self.items[name] = secret

    def delete_password(self, _service, name):
        self.items.pop(name, None)


class BrokenVault:
    def __getattr__(self, _name):
        raise RuntimeError("sin llavero")


class HomeCase(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.dict(os.environ, COLAB_T3_HOME=str(self.home / "state"),
                                          BRIDGE_OFFLINE="1"))
        self.vault = Vault(s=KEY)
        self.enterContext(mock.patch.dict(sys.modules, keyring=self.vault))

    def write_state(self, **data):
        path = cli.state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"session": "s", "tunnel_mode": "ssh",
                                    "tunnel_pref": "ssh", **data}), encoding="utf-8")

    def disk(self):
        return json.loads(cli.state_path().read_text(encoding="utf-8"))

    def full_state(self, **extra):
        self.write_state(**{"secure": True, "credential": "s", "client": "Cline",
                            "drive": True, "configure": False, "configured": False, **extra})


class UpCase(HomeCase):
    def up(self, *argv, result=None):
        """Ejecuta `up` completo sin red; deja en `self` lo que hizo."""
        cfg = self.home / "opencode.jsonc"
        cfg.write_text("{}", encoding="utf-8")
        args = cli.build_parser().parse_args(["up", "--opencode-config", str(cfg), *argv])
        done = {"ok": True, "gpu_name": "A100", "vram_gib": 40.0, "driver": "1",
                "context": 32768, "output": 16384, "served_model_id": "m", "api_key": KEY,
                "instance_id": "i", "config_hash": "h"}
        vm = {"hardware": "A100"}
        out = io.StringIO()
        with mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab")), \
                mock.patch.object(cli, "get_sessions", return_value={"s": vm, "otra": vm}), \
                mock.patch.object(cli, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(cli, "port_in_use", return_value=False), \
                mock.patch.object(cli, "check_keyring", wraps=cli.check_keyring) as self.keyring, \
                mock.patch.object(cli, "run_stream", return_value=(0, "")) as self.stream, \
                mock.patch.object(cli, "run_remote",
                                  return_value=(0, "", result or done)) as self.remote, \
                mock.patch.object(cli, "open_ssh_tunnel",
                                  return_value=("http://127.0.0.1:18080/v1", 4321)), \
                mock.patch.object(cli, "check_endpoint", return_value={
                    "ok": True, "health_status": 200, "models_status": 200,
                    "models": ["m"], "detail": ""}), \
                mock.patch.object(cli, "smoke_chat", return_value=(True, "0.2s")), \
                mock.patch.object(cli, "_save_opencode") as self.opencode, \
                contextlib.redirect_stdout(out):
            try:
                return cli.cmd_up(args)
            finally:
                self.output = out.getvalue()
                self.assertNotIn(KEY, self.output)

    @property
    def params(self):
        return self.remote.call_args.args[2]


class HerenciaCliTests(UpCase):
    def test_bare_up_inherits_the_four_flags(self):
        self.full_state()
        self.assertEqual(self.up(), 0)
        self.keyring.assert_called_once_with("s")
        self.assertIn("drivemount", self.stream.call_args.args[0])
        self.assertIs(self.params["drive"], True)
        self.assertFalse(self.params["rotate_key"])
        self.opencode.assert_not_called()
        disk = self.disk()
        self.assertEqual((disk["secure"], disk["drive"], disk["client"],
                          disk["configure"], disk["configured"]),
                         (True, True, "Cline", False, False))

    def test_bare_up_keeps_the_credential(self):
        self.full_state()
        self.up()
        self.assertEqual(self.vault.items, {"s": KEY})
        self.assertEqual(self.disk()["credential"], "s")
        self.assertNotIn("api_key", self.disk())

    def test_first_up_leaves_everything_needed_for_the_next_one(self):
        for secure in ("--secure", "--no-secure"):
            with self.subTest(secure=secure):
                cli.state_path().unlink(missing_ok=True)
                self.up("--session", "s", secure, "--drive", "--client", "OpenCode",
                        "--no-configure")
                self.up()
                self.assertEqual(cli.saved_up_flags(self.disk(), "s"), {
                    "secure": secure == "--secure", "drive": True,
                    "client": "OpenCode", "configure": False})
                self.opencode.assert_not_called()

    def test_failed_up_still_remembers_the_flags(self):
        # `configured` solo se escribe al terminar: no basta para heredar.
        with self.assertRaises(cli.ToolError):
            self.up("--session", "s", "--no-configure", "--drive", "--client", "Cline",
                    result={"ok": False, "error": "fallo"})
        self.up()
        self.opencode.assert_not_called()
        self.assertIs(self.params["drive"], True)
        self.assertEqual(self.disk()["client"], "Cline")

    def test_failed_migration_to_secure_is_completed_by_a_bare_up(self):
        self.vault.items.clear()
        self.write_state(secure=False, api_key=KEY)
        with self.assertRaises(cli.ToolError):
            self.up("--secure", result={"ok": False, "error": "fallo"})
        self.assertEqual(self.disk()["api_key"], KEY)
        self.up()
        self.assertFalse(self.params["rotate_key"])
        disk = self.disk()
        self.assertTrue(disk["secure"])
        self.assertNotIn("api_key", disk)
        self.assertNotIn("secure_pending", disk)
        self.assertEqual(self.vault.items, {"s": KEY})

    def test_other_session_uses_the_defaults(self):
        self.full_state()
        self.up("--session", "otra")
        self.keyring.assert_not_called()
        self.stream.assert_not_called()
        self.assertIs(self.params["drive"], False)
        self.opencode.assert_called_once()
        self.assertEqual(cli.saved_up_flags(self.disk(), "otra"), {
            "secure": False, "drive": False, "client": "T3 Code", "configure": True})

    def test_explicit_flags_win(self):
        self.full_state()
        self.up("--no-secure", "--no-drive", "--configure", "--client", "OpenCode")
        self.keyring.assert_not_called()
        self.stream.assert_not_called()
        self.assertIs(self.params["drive"], False)
        self.opencode.assert_called_once()
        self.assertEqual(self.vault.items, {})
        self.assertEqual(cli.saved_up_flags(self.disk(), "s"), {
            "secure": False, "drive": False, "client": "OpenCode", "configure": True})

    def test_explicit_positive_flags_win(self):
        self.write_state(secure=False, drive=False, configure=True, api_key=KEY)
        self.up("--secure", "--drive", "--no-configure")
        self.keyring.assert_called_once_with("s")
        self.assertIs(self.params["drive"], True)
        self.opencode.assert_not_called()
        self.assertTrue(self.disk()["secure"])

    def test_old_state_without_the_keys(self):
        self.write_state(api_key=KEY)
        self.up()
        self.keyring.assert_not_called()
        self.assertIs(self.params["drive"], False)
        self.opencode.assert_called_once()
        self.assertEqual(self.disk()["client"], "T3 Code")

    def test_old_state_infers_no_configure_from_a_finished_up(self):
        for extra in ({"active": True, "tunnel_url": URL}, {"secure": True, "credential": "s"}):
            with self.subTest(extra=extra):
                self.write_state(**{"api_key": KEY, "configured": False, **extra})
                self.up()
                self.opencode.assert_not_called()
                self.assertIs(self.disk()["configure"], False)

    def test_old_state_with_stale_configured_uses_the_default(self):
        # 1.6.4: `up --no-configure` correcto y despues un `up` pelado que falla,
        # un `down`, o un `down` sin confirmar (repone `active`, pero no la URL).
        for active in (False, True):
            with self.subTest(active=active):
                self.write_state(api_key=KEY, secure=False, configured=False,
                                 active=active, tunnel_url=None)
                self.up()
                self.opencode.assert_called_once()
                self.assertIs(self.disk()["configure"], True)

    def test_old_no_configure_survives_a_failed_gpu_search(self):
        self.write_state(api_key=KEY, configured=False, active=True, tunnel_url=URL)
        args = cli.build_parser().parse_args(["up"])
        with mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab")), \
                mock.patch.object(cli, "ensure_ssh_identity", return_value=Path("key")), \
                mock.patch.object(cli, "port_in_use", return_value=False), \
                mock.patch.object(cli, "get_sessions", return_value={}), \
                mock.patch.object(cli, "grab_gpu", side_effect=cli.ToolError("sin gpu")), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(cli.ToolError):
                cli.cmd_up(args)
        self.assertFalse(self.disk()["active"])
        self.up()
        self.opencode.assert_not_called()

    def test_configure_command_cancels_a_saved_no_configure(self):
        self.write_state(api_key=KEY, configure=False, configured=False,
                         tunnel_url="http://127.0.0.1:18080/v1")
        with mock.patch.object(cli, "_save_opencode"):
            cli.cmd_configure(cli.build_parser().parse_args(["configure"]))
        self.assertTrue(cli.saved_up_flags(self.disk(), "s")["configure"])

    def test_inherited_secure_still_rotates_after_a_public_tunnel(self):
        self.full_state(tunnel_mode="cloudflared", tunnel_pref="cloudflared",
                        tunnel_url="https://x.trycloudflare.com/v1")
        self.up()
        self.assertTrue(self.params["rotate_key"])
        self.assertTrue(self.disk()["secure"])

    def test_reserve_ignores_the_saved_flags(self):
        self.full_state()
        before = self.disk()
        args = cli.build_parser().parse_args(["reserve"])
        with mock.patch.object(cli, "ensure_colab_cli", return_value=Path("colab")), \
                mock.patch.object(cli, "get_sessions", return_value={"s": {"hardware": "A100"}}), \
                mock.patch.object(cli, "check_keyring") as keyring, \
                mock.patch.object(cli, "run_stream") as stream, \
                mock.patch.object(cli, "run_remote",
                                  return_value=(0, "", {"ok": True, "gpu_name": "A100"})), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.cmd_up(args), 0)
        keyring.assert_not_called()
        stream.assert_not_called()
        self.assertEqual(self.disk(), before)


@unittest.skipUnless(find_spec("PySide6"), "PySide6 no instalado")
class ReintentoUiTests(UpCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        super().setUp()
        self.enterContext(mock.patch.object(studio.Studio, "poll"))
        self.enterContext(mock.patch.object(studio.Studio, "background"))
        self.enterContext(mock.patch.object(studio, "notification_sound"))
        self.w = studio.Studio()
        self.addCleanup(self.w.timer.stop)
        self.w.session = "s"
        self.w.client, self.w.api_only, self.w.use_drive = "T3 Code", False, False

    def retry_args(self):
        self.w._show_server_down({"ok": True, "server_running": False, "gpu_name": "T4"})
        return self.w._retry_args

    def test_retry_of_a_plain_session_does_not_need_the_keyring(self):
        self.write_state(secure=False, api_key=KEY, client="Cline", drive=True, configure=False)
        args = self.retry_args()
        self.assertEqual(args, ["up", "--existing", "--test-tools", "--no-secure",
                                "--client", "Cline", "--drive", "--no-configure"])
        with mock.patch.dict(sys.modules, keyring=BrokenVault()), \
                mock.patch.object(cli, "test_tools", return_value=True):
            self.assertEqual(self.up(*args[1:], "--session", "s"), 0)
        self.keyring.assert_not_called()

    def test_retry_of_a_secure_session_stays_secure(self):
        self.full_state()
        args = self.retry_args()
        self.assertIn("--secure", args)
        self.assertNotIn("--no-secure", args)
        self.assertNotIn(KEY, args)

    def test_retry_args_do_not_read_the_keyring(self):
        self.full_state()
        with mock.patch.object(self.vault, "get_password",
                               side_effect=AssertionError("llavero en el hilo UI")):
            self.assertIn("--secure", self.w._existing_vm_args())

    def test_missing_data_falls_back_to_the_ui(self):
        self.w.client, self.w.api_only, self.w.use_drive = "Cline", True, True
        expected = ["up", "--existing", "--test-tools", "--secure", "--client", "Cline",
                    "--drive", "--no-configure"]
        self.assertEqual(self.w._existing_vm_args(), expected)
        self.write_state()
        self.assertEqual(self.w._existing_vm_args(), expected)
        self.write_state(session="otra", secure=False, client="OpenCode", drive=False)
        self.assertEqual(self.w._existing_vm_args(), expected)
        with mock.patch.object(cli, "load_state", side_effect=OSError("bloqueado")):
            self.assertEqual(self.w._existing_vm_args(), expected)

    def test_retry_only_trusts_configured_from_a_finished_up(self):
        old = {"api_key": KEY, "secure": False, "configured": False}
        self.write_state(**old, active=True, tunnel_url=URL)
        self.assertIn("--no-configure", self.w._existing_vm_args())
        self.write_state(**old, active=False, tunnel_url=None)
        args = self.w._existing_vm_args()
        self.assertNotIn("--no-configure", args)
        with mock.patch.object(cli, "test_tools", return_value=True):
            self.up(*args[1:], "--session", "s")
        self.opencode.assert_called_once()

    def test_new_install_does_not_inherit_what_the_ui_turned_off(self):
        self.full_state()
        self.w.client = "OpenCode"
        args = self.w._session_args()
        self.assertEqual(args, ["--secure", "--client", "OpenCode", "--no-drive", "--configure"])
        opts = cli.resolve_up_options(cli.build_parser().parse_args(["up", *args]),
                                      cli.load_state(resolve_credentials=False))
        self.assertEqual((opts["secure"], opts["drive"], opts["client"], opts["configure"]),
                         (True, False, "OpenCode", True))


if __name__ == "__main__":
    unittest.main()
