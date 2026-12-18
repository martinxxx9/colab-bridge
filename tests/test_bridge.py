import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

import bridge
import colab_t3 as cli


class Features(unittest.TestCase):
    def test_update_keeps_only_verified_installation(self):
        name = "Colab-Bridge-Windows-x64.zip"
        url = f"https://github.com/{bridge.REPO}/releases/download/v2.0.0/{name}"
        buf = io.BytesIO()
        with ZipFile(buf, "w") as archive:
            archive.writestr("Colab-Bridge/Colab-Bridge.exe", b"fixture")
        raw = buf.getvalue()
        asset = {"name": name, "browser_download_url": url, "digest": "sha256:wrong"}
        release = {"tag_name": "v2.0.0", "assets": [asset]}
        with tempfile.TemporaryDirectory() as home, patch.object(Path, "home", return_value=Path(home)), \
                patch.object(bridge, "urlopen", side_effect=lambda *a, **k: io.BytesIO(raw)):
            with self.assertRaises(ValueError):
                bridge.download(release)
            asset["digest"] = "sha256:" + hashlib.sha256(raw).hexdigest()
            with patch.object(ZipFile, "extractall", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    bridge.download(release)
            self.assertEqual(list(Path(home).iterdir()), [])
            root = bridge.download(release)
            self.assertEqual((root / "Colab-Bridge.exe").read_bytes(), b"fixture")
            self.assertEqual(list(root.parent.iterdir()), [root])

    def test_install_verifies_version_and_cleans_staging(self):
        name = "Colab-Bridge-Windows-x64.zip"
        url = f"https://github.com/{bridge.REPO}/releases/download/v2.0.0/{name}"
        buf = io.BytesIO()
        with ZipFile(buf, "w") as archive:
            archive.writestr("Colab-Bridge/Colab-Bridge.exe", b"fixture")
            archive.writestr("Colab-Bridge/colab_t3.py", 'VERSION = "2.0.0"\n')
        raw = buf.getvalue()
        asset = {"name": name, "browser_download_url": url,
                 "digest": "sha256:" + hashlib.sha256(raw).hexdigest()}
        release = {"tag_name": "v2.0.0", "assets": [asset]}
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root, \
                patch.object(Path, "home", return_value=Path(home)), \
                patch.object(bridge, "urlopen", side_effect=lambda *a, **k: io.BytesIO(raw)):
            executable = bridge.install(release, root=Path(root))
            self.assertEqual(executable, Path(root) / "2.0.0" / "Colab-Bridge" / "Colab-Bridge.exe")
            self.assertTrue(executable.is_file())
            self.assertEqual(list(Path(home).iterdir()), [])
            with patch.object(bridge, "download", side_effect=AssertionError("download repeated")):
                self.assertEqual(bridge.install(release, root=Path(root)), executable)

    def test_install_recovers_incomplete_and_keeps_rollback(self):
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root:
            home, root = Path(home), Path(root)
            extracted = home / "ColabBridge-test" / "Colab-Bridge"
            extracted.mkdir(parents=True)
            (extracted / "Colab-Bridge.exe").write_bytes(b"new")
            (extracted / "colab_t3.py").write_text('VERSION = "2.0.0"\n', encoding="utf-8")
            for version in ("1.0.0", "1.5.0"):
                old = root / version / "Colab-Bridge"
                old.mkdir(parents=True)
                (old / "Colab-Bridge.exe").write_bytes(b"old")
                (old / "colab_t3.py").write_text(f'VERSION = "{version}"\n', encoding="utf-8")
            incomplete = root / "2.0.0" / "Colab-Bridge"
            incomplete.mkdir(parents=True)
            (incomplete / "partial").write_bytes(b"partial")
            with patch.object(bridge, "download", return_value=extracted):
                executable = bridge.install({"tag_name": "v2.0.0"}, root=root)
            self.assertEqual(executable, root / "2.0.0" / "Colab-Bridge" / "Colab-Bridge.exe")
            self.assertEqual(executable.read_bytes(), b"new")
            self.assertFalse((incomplete / "partial").exists())
            self.assertTrue((root / "1.5.0" / "Colab-Bridge" / "Colab-Bridge.exe").is_file())
            self.assertFalse((root / "1.0.0").exists())
            self.assertEqual(list(home.iterdir()), [])
            self.assertEqual(list((root / "2.0.0").iterdir()), [root / "2.0.0" / "Colab-Bridge"])

    def test_install_cleans_staging_after_copy_failure(self):
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root:
            home, root = Path(home), Path(root)
            extracted = home / "ColabBridge-test" / "Colab-Bridge"
            extracted.mkdir(parents=True)
            (extracted / "Colab-Bridge.exe").write_bytes(b"new")
            (extracted / "colab_t3.py").write_text('VERSION = "2.0.0"\n', encoding="utf-8")
            with patch.object(bridge, "download", return_value=extracted), \
                    patch.object(bridge.shutil, "copytree", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    bridge.install({"tag_name": "v2.0.0"}, root=root)
            self.assertFalse((root / "2.0.0" / "Colab-Bridge").exists())
            self.assertEqual(list((root / "2.0.0").iterdir()), [])
            self.assertEqual(list(home.iterdir()), [])

    def test_install_rejects_wrong_package_version(self):
        name = "Colab-Bridge-Windows-x64.zip"
        url = f"https://github.com/{bridge.REPO}/releases/download/v2.0.0/{name}"
        buf = io.BytesIO()
        with ZipFile(buf, "w") as archive:
            archive.writestr("Colab-Bridge/Colab-Bridge.exe", b"fixture")
            archive.writestr("Colab-Bridge/colab_t3.py", 'VERSION = "1.0.0"\n')
        raw = buf.getvalue()
        asset = {"name": name, "browser_download_url": url,
                 "digest": "sha256:" + hashlib.sha256(raw).hexdigest()}
        release = {"tag_name": "v2.0.0", "assets": [asset]}
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root, \
                patch.object(Path, "home", return_value=Path(home)), \
                patch.object(bridge, "urlopen", side_effect=lambda *a, **k: io.BytesIO(raw)):
            with self.assertRaises(ValueError):
                bridge.install(release, root=Path(root))
            self.assertFalse((Path(root) / "2.0.0").exists())
            self.assertEqual(list(Path(home).iterdir()), [])

    def test_shortcuts_and_restart_script(self):
        with tempfile.TemporaryDirectory() as folder:
            link = Path(folder) / "Colab Bridge.lnk"
            link.write_bytes(b"fixture")
            executable = Path(folder) / "new" / "Colab-Bridge.exe"
            with patch.object(bridge.subprocess, "run") as run:
                bridge.update_shortcuts(executable, [link])
            command = run.call_args.args[0]
            self.assertEqual(command[:4], ["powershell.exe", "-NoProfile", "-WindowStyle", "Hidden"])
            self.assertIn("TargetPath", command[-1])
            self.assertIn(str(executable), command[-1])
            self.assertEqual(command[-1].count("{"), command[-1].count("}"))
            restart = bridge.restart_script(executable, 42)
            self.assertIn("Wait-Process -Id 42", restart)
            self.assertIn("Start-Process", restart)

    def test_shortcuts_use_real_desktop_and_match_any_install(self):
        with tempfile.TemporaryDirectory() as folder:
            desktop = Path(folder) / "OneDrive" / "Desktop"
            desktop.mkdir(parents=True)
            link = desktop / "Colab Bridge.lnk"
            link.write_bytes(b"fixture")
            executable = Path(folder) / "manual" / "Colab-Bridge.exe"
            with patch.dict(os.environ, {"APPDATA": str(Path(folder) / "AppData")}), \
                    patch.object(bridge, "_desktop_folder", return_value=desktop), \
                    patch.object(bridge.subprocess, "run") as run:
                bridge.update_shortcuts(executable)
            self.assertEqual(run.call_count, 1)
            command = run.call_args.args[0]
            self.assertIn(str(link), command[-1])
            self.assertIn("GetFileName", command[-1])
            self.assertNotIn("ColabBridge.*", command[-1])

    def test_usage(self):
        self.assertIn("5.0 h", bridge.usage("Current balance: 10 compute units\nUsage rate: 2.00/hr"))
        self.assertNotIn("h de saldo",bridge.usage("Current balance: 10\nUsage rate: 0.00/hr"))
        self.assertEqual(bridge.usage("offline"),"")

    def test_catalog(self):
        with tempfile.TemporaryDirectory() as folder:
            dest=Path(folder)/"catalog.json"
            original=Path("catalog.json").read_bytes()
            with patch.object(bridge,"urlopen",return_value=io.BytesIO(original)):
                self.assertGreater(bridge.sync_catalog(dest),0)
            with patch.object(bridge,"urlopen",return_value=io.BytesIO(original)), patch.object(Path,"replace") as swap:
                bridge.sync_catalog(dest)
                swap.assert_not_called()
            with patch.object(bridge,"urlopen",return_value=io.BytesIO(original+b" ")), \
                    patch.object(Path,"replace",side_effect=OSError("busy")):
                with self.assertRaises(OSError):
                    bridge.sync_catalog(dest)
            self.assertEqual(list(dest.parent.iterdir()), [dest])
            malicious=[["name","../bad-GGUF","General",1,2,3,4096]]
            with patch.object(bridge,"urlopen",return_value=io.BytesIO(json.dumps(malicious).encode())):
                with self.assertRaises(ValueError):
                    bridge.sync_catalog(dest)
            self.assertEqual(dest.read_bytes(),original)

    def test_release(self):
        with patch.object(bridge,"urlopen",return_value=io.BytesIO(b'{"tag_name":"v1.2.1"}')):
            self.assertTrue(bridge.latest("1.2.0"))
        with patch.object(bridge,"urlopen",return_value=io.BytesIO(b'{"tag_name":"v1.1.0"}')):
            self.assertIsNone(bridge.latest("1.2.0"))

    def test_vault(self):
        vault=Mock()
        vault.get_password.return_value="fixture"
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,COLAB_T3_HOME=folder),patch.dict("sys.modules",keyring=vault):
            cli.save_state({"secure": True,"session": "test","api_key": "fixture"})
            self.assertNotIn("fixture",cli.state_path().read_text())
            self.assertEqual(cli.load_state()["api_key"],"fixture")

    def test_reconnect_never_reserves(self):
        state={"active": True,"api_key": "fixture","tunnel_mode": "ssh","session": "test"}
        with patch.object(cli,"load_state",return_value=state),patch.object(cli,"ensure_colab_cli"),patch.object(cli,"get_sessions",return_value={}),patch.object(cli,"grab_gpu") as reserve:
            self.assertRaises(cli.ToolError,cli.cmd_reconnect,None)
            reserve.assert_not_called()
