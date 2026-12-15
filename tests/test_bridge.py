import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

import bridge
import colab_t3 as cli


class Features(unittest.TestCase):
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
            malicious=[["name","../bad-GGUF","General",1,2,3,4096]]
            with patch.object(bridge,"urlopen",return_value=io.BytesIO(json.dumps(malicious).encode())):
                with self.assertRaises(ValueError):
                    bridge.sync_catalog(dest)
            self.assertEqual(dest.read_bytes(),original)

    def test_release(self):
        with patch.object(bridge,"urlopen",return_value=io.BytesIO(b'{"tag_name":"v1.1.1"}')):
            self.assertTrue(bridge.latest("1.1.0"))
        with patch.object(bridge,"urlopen",return_value=io.BytesIO(b'{"tag_name":"v1.0.0"}')):
            self.assertIsNone(bridge.latest("1.1.0"))

    def test_vault(self):
        vault=Mock()
        vault.get_password.return_value="fixture"
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,COLAB_T3_HOME=folder),patch.dict("sys.modules",keyring=vault):
            cli.save_state(dict(secure=True,session="test",api_key="fixture"))
            self.assertNotIn("fixture",cli.state_path().read_text())
            self.assertEqual(cli.load_state()["api_key"],"fixture")

    def test_reconnect_never_reserves(self):
        state=dict(active=True,api_key="fixture",tunnel_mode="ssh",session="test")
        with patch.object(cli,"load_state",return_value=state),patch.object(cli,"ensure_colab_cli"),patch.object(cli,"get_sessions",return_value={}),patch.object(cli,"grab_gpu") as reserve:
            self.assertRaises(cli.ToolError,cli.cmd_reconnect,None)
            reserve.assert_not_called()
