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
