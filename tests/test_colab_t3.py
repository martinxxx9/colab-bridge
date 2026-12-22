"""Pruebas unitarias de colab-t3 (sin red, sin GPU, sin tocar ~/.config)."""

import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import colab_t3 as ct  # noqa: E402


def load_agent_module():
    spec = importlib.util.spec_from_file_location("colab_t3_agent", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestJsonc(unittest.TestCase):
    def test_comments_and_trailing_commas(self):
        raw = """
        {
          // comentario de linea con "comillas"
          "$schema": "https://opencode.ai/config.json", /* bloque */
          "url": "https://ejemplo.test/a//b",
          "lista": [1, 2, ],
        }
        """
        data = json.loads(ct.strip_jsonc(raw))
        self.assertEqual(data["url"], "https://ejemplo.test/a//b")
        self.assertEqual(data["lista"], [1, 2])

    def test_plain_json_with_urls_is_untouched(self):
        raw = '{"a": "https://x.test/v1", "b": "no // es comentario"}'
        self.assertEqual(json.loads(ct.strip_jsonc(raw)), json.loads(raw))


class TestOpenCodeConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="colab-t3-test-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.cfg = self.tmp / "opencode.jsonc"

    def test_add_preserves_other_providers_and_creates_backup(self):
        self.cfg.write_text(json.dumps({
            "$schema": "https://opencode.ai/config.json",
            "model": "deepseek/deepseek-flash",
            "providers": {"colab-l4": {"name": "otro", "models": {"x": {}}}},
        }, indent=2), encoding="utf-8")
        entry = ct.build_provider_entry(
            base_url="http://127.0.0.1:18080/v1", api_key="k",
            model_key="qwen4-35b-a3b-cyber", served_model_id="qwen4-35b-a3b-cyber",
            display_name="Qwen (Colab A100)", context=32768, output=16384, has_vision=True,
        )
        changed, backup = ct.update_opencode_provider(self.cfg, "colab-a100", entry)
        self.assertTrue(changed)
        self.assertTrue(backup and backup.exists())
        doc = json.loads(self.cfg.read_text(encoding="utf-8"))
        self.assertIn("colab-l4", doc["providers"])
        self.assertEqual(doc["model"], "deepseek/deepseek-flash")
        p = doc["providers"]["colab-a100"]
        self.assertEqual(p["package"], "@opencode/ai/providers/openai-compatible")
        self.assertEqual(p["settings"]["baseURL"], "http://127.0.0.1:18080/v1")
        m = p["models"]["qwen4-35b-a3b-cyber"]
        self.assertEqual(m["capabilities"]["input"], ["text", "image"])
        self.assertTrue(m["capabilities"]["tools"])
        self.assertEqual(m["limit"], {"context": 32768, "output": 16384})
        self.assertEqual(m["modelID"], "qwen4-35b-a3b-cyber")
        # El backup conserva la configuracion anterior.
        self.assertNotIn("colab-a100", json.loads(backup.read_text(encoding="utf-8"))["providers"])

        # Idempotente: misma entrada no reescribe.
        changed2, backup2 = ct.update_opencode_provider(self.cfg, "colab-a100", entry)
        self.assertFalse(changed2)
        self.assertIsNone(backup2)

    def test_update_and_remove(self):
        entry1 = ct.build_provider_entry(
            base_url="http://127.0.0.1:18080/v1", api_key="k",
            model_key="m", served_model_id="m", display_name="M",
            context=32768, output=8192, has_vision=False,
        )
        ct.update_opencode_provider(self.cfg, "colab-a100", entry1)
        entry2 = dict(entry1, settings={"baseURL": "https://x.test/v1", "apiKey": "k"})
        changed, _ = ct.update_opencode_provider(self.cfg, "colab-a100", entry2)
        self.assertTrue(changed)
        doc = json.loads(self.cfg.read_text(encoding="utf-8"))
        self.assertEqual(doc["providers"]["colab-a100"]["settings"]["baseURL"], "https://x.test/v1")
        self.assertEqual(doc["providers"]["colab-a100"]["models"]["m"]["capabilities"]["input"], ["text"])
        changed, _ = ct.update_opencode_provider(self.cfg, "colab-a100", None)
        self.assertTrue(changed)
        doc = json.loads(self.cfg.read_text(encoding="utf-8"))
        self.assertNotIn("colab-a100", doc["providers"])

    def test_load_jsonc(self):
        self.cfg.write_text('{\n // c\n "providers": {"a": {}},\n}\n', encoding="utf-8")
        self.assertEqual(ct.load_opencode_doc(self.cfg)["providers"], {"a": {}})


class TestOptions(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="colab-t3-test-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.cfg = str(self.tmp / "opencode.jsonc")

    def parse(self, argv):
        parser = ct.build_parser()
        return parser.parse_args(["up", "--opencode-config", self.cfg] + argv)

    def test_defaults_for_qwen4(self):
        o = ct.resolve_up_options(self.parse([]), {})
        self.assertEqual(o["session"], "colab-bridge")
        # Preset por defecto: pide A100, H100 y G4 (Colab puede sustituir G4 por A100/H100).
        self.assertEqual(o["gpu"], "A100,H100,G4")
        self.assertEqual(o["repo"], "sergiogmn/Qwen4-35B-A3B-Cyber-GGUF")
        self.assertEqual(o["model_file"], "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf")
        self.assertEqual(o["mmproj_file"], "mmproj-Qwen4-35B-A3B-BF16.gguf")
        self.assertEqual(o["alias"], "qwen4-35b-a3b-cyber")
        self.assertEqual(o["provider"], "colab")
        self.assertEqual(o["context_requested"], 0)
        self.assertEqual(o["output"], 16384)
        self.assertEqual(o["local_port"], 18080)
        self.assertEqual(o["remote_port"], 8090)
        self.assertEqual(o["tunnel"], "auto")
        self.assertEqual(o["every"], 60)
        self.assertTrue(o["configure"] and o["smoke"] and not o["restart"])
        self.assertTrue(o["api_key"])

    def test_quant_derives_file_name(self):
        o = ct.resolve_up_options(self.parse(["--quant", "Q5_K_M"]), {})
        self.assertEqual(o["model_file"], "Qwen4-35B-A3B-Cyber-Q5_K_M.gguf")

    def test_custom_repo_requires_model_file(self):
        with self.assertRaises(ct.ToolError):
            ct.resolve_up_options(self.parse(["--repo", "org/otro-GGUF"]), {})
        o = ct.resolve_up_options(self.parse([
            "--repo", "org/otro-GGUF", "--model-file", "model.gguf", "--no-mmproj",
        ]), {})
        self.assertEqual(o["model_file"], "model.gguf")
        self.assertEqual(o["mmproj_file"], "")

    def test_state_is_reused_for_same_session(self):
        prev = {"session": "colab-bridge", "api_key": "clave-vieja", "context_requested": 32768,
                "output": 8192, "local_port": 18081, "alias": "qwen4-35b-a3b-cyber",
                "provider": "colab", "tunnel_mode": "cloudflared", "tunnel_pref": "ssh",
                "mmproj_file": "", "repo": ct.DEFAULT_REPO, "quant": ct.DEFAULT_QUANT, "gpu": "A100"}
        o = ct.resolve_up_options(self.parse([]), prev)
        self.assertEqual(o["api_key"], "clave-vieja")
        self.assertEqual(o["context_requested"], 32768)
        self.assertEqual(o["output"], 8192)
        self.assertEqual(o["local_port"], 18081)
        self.assertEqual(o["mmproj_file"], "")
        self.assertEqual(o["tunnel"], "ssh")
        # Otra sesion no hereda la configuracion de la anterior.
        o2 = ct.resolve_up_options(self.parse(["--session", "otra"]), prev)
        self.assertNotEqual(o2["api_key"], "clave-vieja")
        self.assertEqual(o2["context_requested"], 0)

    def test_output_clamped_to_context(self):
        o = ct.resolve_up_options(self.parse(["--context", "8192"]), {})
        self.assertEqual(o["output"], 4096)

    def test_gpu_validation(self):
        self.assertEqual(ct.parse_gpus("a100, l4,a100"), "A100,L4")
        # Preset de las tres GPU grandes y sus alias.
        self.assertEqual(ct.parse_gpus("A100,H100,G4"), "A100,H100,G4")
        self.assertEqual(ct.parse_gpus("premium"), "A100,H100,G4")
        self.assertEqual(ct.parse_gpus("PREMIUM"), "A100,H100,G4")
        self.assertEqual(ct.parse_gpus("a100-h100-g4"), "A100,H100,G4")
        o = ct.resolve_up_options(self.parse(["--gpu", "premium"]), {})
        self.assertEqual(o["gpu"], "A100,H100,G4")
        # Pedir solo A100 sigue siendo posible.
        o = ct.resolve_up_options(self.parse(["--gpu", "A100"]), {})
        self.assertEqual(o["gpu"], "A100")
        with self.assertRaises(ct.ToolError):
            ct.parse_gpus("A100,V100")
        with self.assertRaises(ct.ToolError):
            ct.resolve_up_options(self.parse(["--every", "10"]), {})

    def test_every_below_sixty_is_rejected(self):
        with self.assertRaises(ct.ToolError):
            ct.resolve_up_options(self.parse(["--every", "59"]), {})

    def test_retry_interval_migrates_legacy_default_and_keeps_overrides(self):
        # El valor explicito del usuario manda (incluido 60 y 90).
        self.assertEqual(ct.resolve_up_options(self.parse(["--every", "60"]), {})["every"], 60)
        self.assertEqual(ct.resolve_up_options(self.parse(["--every", "90"]), {})["every"], 90)
        self.assertEqual(ct.resolve_up_options(self.parse(["--every", "75"]), {})["every"], 75)
        # El antiguo valor por defecto guardado en el estado (90) se actualiza a 60.
        legacy = {"session": ct.DEFAULT_SESSION, "every": 90}
        self.assertEqual(ct.resolve_up_options(self.parse([]), legacy)["every"], 60)
        # Una preferencia distinta guardada se conserva.
        custom = {"session": ct.DEFAULT_SESSION, "every": 75}
        self.assertEqual(ct.resolve_up_options(self.parse([]), custom)["every"], 75)
        self.assertEqual(ct.MIN_EVERY, 60)
        self.assertEqual(ct.DEFAULT_EVERY, 60)


class TestColabParsing(unittest.TestCase):
    def test_parse_sessions(self):
        out = (
            "[t3-a100] https://example.test | Hardware: A100 | Shape: Standard | Variant: GPU\n"
            "[?] https://otra.test | Hardware: L4 | Shape: Standard | Variant: GPU\n"
        )
        sessions = ct.parse_sessions(out)
        self.assertIn("t3-a100", sessions)
        self.assertEqual(sessions["t3-a100"]["hardware"], "A100")
        self.assertIn("?", sessions)


class TestTunnelCommand(unittest.TestCase):
    def test_proxy_command_windows_and_posix(self):
        win = ct.make_proxy_command(Path(r"C:\Users\A B\.colab-t3\venv\Scripts\python.exe"),
                                    "t3-a100", Path(r"C:\Users\A B\.ssh\id_ed25519"), win=True)
        self.assertIn("C:/Users/A B/.colab-t3/venv/Scripts/python.exe", win)
        self.assertIn("ssh --proxy-mode -s t3-a100 --identity", win)
        posix = ct.make_proxy_command(PurePosixPath("/home/u/.colab-t3/venv/bin/python"),
                                     "t3-a100", PurePosixPath("/home/u/.ssh/id_ed25519"), win=False)
        self.assertTrue(posix.startswith("/home/u/.colab-t3/venv/bin/python -m colab_cli.cli ssh --proxy-mode"))
        self.assertIn("--identity /home/u/.ssh/id_ed25519", posix)
        self.assertNotIn("--force", posix)
        forced = ct.make_proxy_command("/home/u/python", "t3-a100", "/home/u/key", win=False, force=True)
        self.assertTrue(forced.endswith("--force"))

    def test_ssh_args(self):
        args = ct.build_ssh_tunnel_args("ssh", "PROXY CMD", Path("/k"), 18080, 8080)
        self.assertIn("-N", args)
        self.assertIn("ProxyCommand=PROXY CMD", args)
        self.assertIn("-o", args)
        self.assertTrue(any(a.startswith("ExitOnForwardFailure=") or "ExitOnForwardFailure" in a for a in args))
        self.assertEqual(args[args.index("-L") + 1], "127.0.0.1:18080:127.0.0.1:8080")
        self.assertEqual(args[-1], "root@colab-runtime")
        self.assertIn("-i", args)


class _FakeLlama(BaseHTTPRequestHandler):
    api_key = "secret"

    def log_message(self, *args):
        pass

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/redirect":
            self.send_response(302)
            self.send_header("Location", "/v1/models")
            self.end_headers()
        elif self.path in ("/health", "/v1/health"):
            self._send(200, {"status": "ok"})
        elif self.path == "/v1/models":
            if self.headers.get("Authorization") != "Bearer " + self.api_key:
                self._send(401, {"error": "unauthorized"})
            else:
                self._send(200, {"object": "list", "data": [{"id": "qwen4-35b-a3b-cyber"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        if self.path != "/v1/chat/completions":
            self._send(404, {"error": "not found"})
            return
        if self.headers.get("Authorization") != "Bearer " + self.api_key:
            self._send(401, {"error": "unauthorized"})
            return
        if payload.get("stream"):
            events = [
                'data: {"id":"chatcmpl-test","choices":[{"index":0,"delta":{"content":"OK"},"finish_reason":null}]}',
                "data: [DONE]",
                "",
            ]
            body = ("\n".join(events) + "\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._send(200, {
            "id": "chatcmpl-test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"},
                         "finish_reason": "stop"}],
            "model": payload.get("model"),
        })


class TestHttpChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLlama)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_check_endpoint_ok(self):
        chk = ct.check_endpoint(self.base, "secret", "qwen4-35b-a3b-cyber")
        self.assertTrue(chk["ok"])
        self.assertEqual(chk["models"], ["qwen4-35b-a3b-cyber"])

    def test_check_endpoint_wrong_key_or_model(self):
        self.assertFalse(ct.check_endpoint(self.base, "mala", "qwen4-35b-a3b-cyber")["ok"])
        self.assertFalse(ct.check_endpoint(self.base, "secret", "otro-modelo")["ok"])

    def test_redirect_does_not_forward_api_key(self):
        for client in (ct, load_agent_module()):
            with self.subTest(client=client.__name__):
                self.assertEqual(client.http_json(self.base + "/models", "secret")[0], 200)
                self.assertEqual(client.http_json(self.base + "/redirect", "secret")[0], 401)

    def test_smoke_chat(self):
        good, detail = ct.smoke_chat(self.base, "secret", "qwen4-35b-a3b-cyber")
        self.assertTrue(good, detail)
        self.assertIn("OK", detail)
        good2, _ = ct.smoke_chat(self.base, "mala", "qwen4-35b-a3b-cyber")
        self.assertFalse(good2)


class TestRemoteAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = load_agent_module()

    def test_auto_context_by_vram(self):
        f = "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
        rc = self.agent.resolve_context
        base = {"model_file": f, "size_gib": 30.63, "kv_kib": 80,
                "context_limit": 131072}
        self.assertEqual(rc(dict(base, context=0), {"vram_mib": 81920}), 131072)  # A100 80 GB
        self.assertEqual(rc(dict(base, context=0), {"vram_mib": 40960}), 16384)   # A100 40 GB (0.92)
        self.assertEqual(rc(dict(base, context=65536), {"vram_mib": 81920}), 65536)
        with self.assertRaises(RuntimeError):
            rc(dict(base, context=0), {"vram_mib": 23028})  # L4 24 GB: no cabe
        # Sin tamano no se adivina un tier ciego.
        with self.assertRaisesRegex(RuntimeError, "--size-gib"):
            rc({"model_file": f, "context": 0}, {"vram_mib": 81920})

    def test_expected_config(self):
        params = {"repo": "org/model", "alias": "m", "model_file": "f.gguf", "mmproj_file": "mm.gguf",
                  "port": 8080, "api_key": "k", "llama_tag": "b13335"}
        cfg = self.agent.expected_config(params, 32768)
        self.assertEqual(cfg, {"repo": "org/model", "alias": "m", "model_file": "f.gguf", "mmproj_file": "mm.gguf",
                               "context": 32768, "port": 8080, "api_key": "k", "llama_tag": "b13335"})
        params2 = dict(params, mmproj_file="")
        self.assertEqual(self.agent.expected_config(params2, 1)["mmproj_file"], "")

    def test_agent_source_with_injected_params_compiles(self):
        params = {"action": "status", "port": 8080, "api_key": "k"}
        source = "import json as _colat3_json\nPARAMS = _colat3_json.loads(" + repr(json.dumps(params)) + ")\n"
        source += (ROOT / "remote" / "agent.py").read_text(encoding="utf-8")
        compile(source, "remote_with_params.py", "exec")
        ns = {}
        exec("import json\nPARAMS = json.loads(" + repr(json.dumps(params)) + ")", ns)
        self.assertEqual(ns["PARAMS"]["action"], "status")


class TestCmdUpFlow(unittest.TestCase):
    """Flujo completo de `up` con las partes externas simuladas."""

    def test_up_end_to_end_offline(self):
        with tempfile.TemporaryDirectory(prefix="colab-t3-flow-") as td:
            home = Path(td)
            cfg = home / "opencode.jsonc"
            cfg.write_text(json.dumps({
                "$schema": "https://opencode.ai/config.json",
                "providers": {"colab-l4": {"name": "otro", "models": {"my-ai": {}}}},
                "model": "deepseek/deepseek-flash",
            }, indent=2), encoding="utf-8")
            args = ct.build_parser().parse_args([
                "up", "--session", "colab-bridge", "--opencode-config", str(cfg),
            ])
            fake_bootstrap = {
                "ok": True, "reused": False,
                "gpu_name": "NVIDIA A100-SXM4-40GB", "vram_gib": 40.0, "driver": "580.1",
                "context": 32768, "output": 16384, "alias": "qwen4-35b-a3b-cyber",
                "served_model_id": "qwen4-35b-a3b-cyber", "port": 8090,
            }
            env_patch = mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(home / "state")})
            env_patch.start()
            self.addCleanup(env_patch.stop)
            with mock.patch.object(ct, "ensure_colab_cli", return_value=Path("colab.exe")), \
                 mock.patch.object(ct, "grab_gpu", return_value="A100") as grabbed, \
                 mock.patch.object(ct, "get_sessions", side_effect=[{}, {"colab-bridge": {"hardware": "A100", "shape": "Standard", "variant": "GPU"}}]), \
                 mock.patch.object(ct, "ensure_ssh_identity", return_value=Path("key")), \
                 mock.patch.object(ct, "run_remote", return_value=(0, "", fake_bootstrap)) as remote, \
                 mock.patch.object(ct, "open_ssh_tunnel", return_value=("http://127.0.0.1:18080/v1", 4321)) as tunnel, \
                 mock.patch.object(ct, "check_endpoint", return_value={"ok": True, "health_status": 200, "models_status": 200, "models": ["qwen4-35b-a3b-cyber"], "detail": ""}), \
                 mock.patch.object(ct, "smoke_chat", return_value=(True, "0.4s; 'OK'")) as smoke, \
                 mock.patch.object(ct, "reload_opencode_service"), \
                 mock.patch.object(ct, "verify_opencode_model", return_value=True):
                rc = ct.cmd_up(args)
            self.assertEqual(rc, 0)
            grabbed.assert_called_once()
            self.assertEqual(remote.call_args.args[2]["action"], "bootstrap")
            self.assertEqual(remote.call_args.args[2]["model_file"], "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf")
            self.assertEqual(remote.call_args.args[2]["mmproj_file"], "mmproj-Qwen4-35B-A3B-BF16.gguf")
            tunnel.assert_called_once()
            smoke.assert_called_once()

            state = json.loads((home / "state" / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["tunnel_url"], "http://127.0.0.1:18080/v1")
            self.assertEqual(state["tunnel_mode"], "ssh")
            self.assertEqual(state["tunnel_pid"], 4321)
            self.assertEqual(state["context"], 32768)
            self.assertEqual(state["output"], 16384)
            self.assertEqual(state["gpu_name"], "NVIDIA A100-SXM4-40GB")
            self.assertTrue(state["active"])

            doc = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertIn("colab-l4", doc["providers"])
            self.assertEqual(doc["model"], "deepseek/deepseek-flash")
            entry = doc["providers"]["colab"]
            self.assertEqual(entry["settings"]["baseURL"], "http://127.0.0.1:18080/v1")
            self.assertEqual(entry["settings"]["apiKey"], state["api_key"])
            model = entry["models"]["qwen4-35b-a3b-cyber"]
            self.assertEqual(model["limit"], {"context": 32768, "output": 16384})
            self.assertEqual(model["modelID"], "qwen4-35b-a3b-cyber")
            self.assertTrue((home / "opencode.jsonc.colab-t3.bak").exists())


class TestLifecycle(unittest.TestCase):
    def test_interrupted_cuda_download_retries_only_missing_archive(self):
        agent = load_agent_module()
        downloads = []
        with tempfile.TemporaryDirectory() as tmp:
            asset_dir = Path(tmp) / "assets"
            asset_dir.mkdir()
            hashes = {}
            for filename, _label in agent.llama_assets("test"):
                content = filename.encode("ascii")
                (asset_dir / filename).write_bytes(content)
                hashes[filename] = hashlib.sha256(content).hexdigest()

            def fake_run(cmd, **kwargs):
                if cmd[0] == "curl":
                    archive = Path(cmd[-2])
                    downloads.append(archive.name)
                    if len(downloads) == 2:
                        raise TimeoutError()
                    archive.write_bytes((asset_dir / archive.name).read_bytes())
                elif cmd[0] == "tar":
                    (cmd[-1] / "llama-server").touch()

            agent.LLAMA_ASSET_SHA256["test"] = hashes
            self.addCleanup(lambda: agent.LLAMA_ASSET_SHA256.pop("test", None))
            agent.WORK = Path(tmp)
            agent.DOWNLOADS = Path(tmp) / "downloads"
            agent.run = fake_run
            agent.validate_llama = mock.Mock()
            self.assertRaises(RuntimeError, agent.ensure_llama, "test")
            agent.ensure_llama("test")
            agent.ensure_llama("test")
            llama, cuda = agent.llama_assets("test")
            self.assertEqual(downloads, [llama[0], cuda[0], cuda[0]])

    def test_tampered_llama_binary_is_re_extracted_from_verified_archive(self):
        agent = load_agent_module()
        downloads = []
        with tempfile.TemporaryDirectory() as tmp:
            asset_dir = Path(tmp) / "assets"
            asset_dir.mkdir()
            hashes = {}
            for filename, _label in agent.llama_assets("test"):
                content = filename.encode("ascii")
                (asset_dir / filename).write_bytes(content)
                hashes[filename] = hashlib.sha256(content).hexdigest()

            def fake_run(cmd, **kwargs):
                if cmd[0] == "curl":
                    archive = Path(cmd[-2])
                    downloads.append(archive.name)
                    archive.write_bytes((asset_dir / archive.name).read_bytes())
                elif cmd[0] == "tar":
                    (Path(cmd[-1]) / "llama-server").write_bytes(b"clean-binary")

            agent.LLAMA_ASSET_SHA256["test"] = hashes
            self.addCleanup(lambda: agent.LLAMA_ASSET_SHA256.pop("test", None))
            agent.WORK = Path(tmp)
            agent.DOWNLOADS = Path(tmp) / "downloads"
            agent.run = fake_run
            agent.validate_llama = mock.Mock()
            server, tag_dir, _env = agent.ensure_llama("test")
            self.assertEqual(server.read_bytes(), b"clean-binary")
            server.write_bytes(b"tampered-binary")
            server, _tag_dir, _env = agent.ensure_llama("test")
            self.assertEqual(server.read_bytes(), b"clean-binary")
            self.assertEqual(len(downloads), 2)  # archivos verificados reutilizados

    def test_restart_bypasses_reuse(self):
        agent = load_agent_module()
        params = {"repo": "org/model", "alias": "test", "model_file": "test.gguf",
                  "port": 8000, "api_key": "fixture"}
        cfg = agent.expected_config(params, 16384)
        old = {"pid": 1234, "config": cfg, "instance_id": "inst",
               "config_hash": agent.config_hash(cfg),
               "pid_identity": {"starttime": "1", "cmdline": "llama-server"}}
        agent.WORK = mock.Mock()
        agent.detect_gpu = lambda: {"name": "GPU", "driver": "test", "vram_mib": 20000}
        agent.resolve_context = lambda *_: 16384
        agent.read_json = lambda *_: old
        agent.pid_alive = lambda *_: True
        agent.pid_matches = lambda *_, **__: True
        agent.wait_ready = mock.Mock(return_value="test")
        agent.served_context = mock.Mock(return_value=16384)
        agent.bootstrap_result = mock.Mock()
        agent.stop_server = mock.Mock(side_effect=RuntimeError("stop requested"))
        agent.action_bootstrap(params)
        self.assertTrue(agent.bootstrap_result.call_args.kwargs["reused"])
        with mock.patch.object(agent.shutil, "disk_usage",
                               return_value=mock.Mock(free=200 * 1024**3)):
            with self.assertRaisesRegex(RuntimeError, "stop requested"):
                agent.action_bootstrap(dict(params, restart=True))
        agent.stop_server.assert_called_once_with(old)

    def test_down_cleans_local_state_for_matching_session(self):
        # rc=0 confirma: limpia. rc=1 pidiendo sesiones que no responde deja
        # estado/credencial recuperables (no se puede confirmar la parada).
        for session, rc, cleanup in (("other", 0, False), ("current", 1, False), ("current", 0, True)):
            state = {"session": "current", "active": True, "secure": True, "provider": "colab"}
            vault = mock.Mock()
            with self.subTest(session=session, rc=rc), mock.patch.dict(sys.modules, keyring=vault), \
                    mock.patch.object(ct, "load_state", return_value=state), \
                    mock.patch.object(ct, "colab_exe", return_value=Path(__file__)), \
                    mock.patch.object(ct, "colab_env", return_value={}), \
                    mock.patch.object(ct, "run_stream", return_value=(rc, "")), \
                    mock.patch.object(ct, "stop_local_tunnel") as stop, \
                    mock.patch.object(ct, "save_state") as save:
                args = ct.build_parser().parse_args(["down", "--session", session])
                if rc or session != "current":
                    if rc and session == "current":
                        self.assertRaises(ct.ToolError, ct.cmd_down, args)
                    else:
                        ct.cmd_down(args)
                else:
                    ct.cmd_down(args)
                self.assertEqual(stop.called, cleanup and session == "current")
                self.assertEqual(save.called, cleanup and session == "current")
                self.assertEqual(vault.delete_password.called, cleanup and session == "current")
                if cleanup and session == "current":
                    self.assertFalse(state["active"])
                else:
                    self.assertTrue(state["active"])

    def test_configure_persists_only_after_success(self):
        state = {"tunnel_url": "http://localhost", "configured": False}
        with mock.patch.object(ct, "load_state", return_value=state), \
                mock.patch.object(ct, "save_state") as save, \
                mock.patch.object(ct, "_save_opencode", side_effect=[ct.ToolError("bad"), None]):
            args = mock.Mock(opencode_config="test.json")
            self.assertRaises(ct.ToolError, ct.cmd_configure, args)
            save.assert_not_called()
            ct.cmd_configure(args)
            save.assert_called_once_with(state)
            self.assertTrue(state["configured"])
            self.assertEqual(state["opencode_config"], "test.json")



class FileRegression(unittest.TestCase):
    def test_locked_config_preserves_backup_and_unrelated_tmp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "configuraci\u00f3n local.json"
        original = '{"name": "caf\u00e9"}'.encode("utf-8-sig")
        path.write_bytes(original)
        other = path.with_suffix(".json.tmp")
        other.write_bytes(b"other")
        with mock.patch.object(ct.os, "replace", side_effect=PermissionError), self.assertRaises(PermissionError):
            ct.update_opencode_provider(path, "example", {"name": "fixture"})
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(other.read_bytes(), b"other")
        self.assertEqual(path.with_suffix(".json.colab-t3.bak").read_bytes(), original)
        self.assertEqual(len(list(root.iterdir())), 3)
        ct.update_opencode_provider(path, "example", {"name": "fixture"})
        self.assertEqual(json.loads(path.read_text("utf8"))["name"], "caf\u00e9")

    def test_log_tail_unicode_blocks_and_invalid_bytes(self):
        agent = load_agent_module()
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "log"
        self.assertEqual(agent.tail_file(path), "(sin salida)")
        line = "\u00f1" * 17000
        path.write_bytes(b"ignore\r\n" + line.encode() + b"\r\n" + "caf\u00e9".encode("cp1252"))
        self.assertEqual(agent.tail_file(path, 2), line + "\ncaf\ufffd")


class StateSafety(unittest.TestCase):
    def test_state_dir_relative_override_and_localappdata(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            old = os.getcwd()
            os.chdir(folder)
            try:
                with mock.patch.dict(os.environ, {"COLAB_T3_HOME": "rel/state"}):
                    resolved = ct.state_dir()
                self.assertTrue(resolved.is_absolute())
                self.assertEqual(resolved, (folder / "rel" / "state").resolve())
            finally:
                os.chdir(old)
            if os.name == "nt":
                env = dict(os.environ)
                env.pop("COLAB_T3_HOME", None)
                env["LOCALAPPDATA"] = str(folder / "LocalAppData")
                with mock.patch.dict(os.environ, env, clear=True):
                    self.assertEqual(ct.state_dir(), (folder / "LocalAppData" / "ColabBridge").resolve())

    def test_corrupt_state_is_quarantined_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"COLAB_T3_HOME": folder}):
            path = ct.state_path()
            path.write_text("{corrupt json", encoding="utf-8")
            self.assertEqual(ct.load_state(), {})
            backups = list(Path(folder).glob("state.json.corrupt-*"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(encoding="utf-8"), "{corrupt json")
            self.assertFalse(path.exists())
            self.assertIn("cuarentena", ct.last_state_notice())
            self.assertIn(backups[0].name, ct.last_state_notice())
            ct.save_state({"session": "s", "api_key": "k"})
            self.assertEqual(len(list(Path(folder).glob("state.json.corrupt-*"))), 1)
            loaded = ct.load_state()
            self.assertEqual(loaded["schema_version"], ct.STATE_SCHEMA_VERSION)
            self.assertEqual(loaded["session"], "s")

    def test_future_schema_is_not_used_or_overwritten(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"COLAB_T3_HOME": folder}):
            path = ct.state_path()
            original = json.dumps({"schema_version": 999, "session": "futura",
                                   "api_key": "k"})
            path.write_text(original, encoding="utf-8")
            self.assertEqual(ct.load_state(), {})
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            self.assertEqual(list(Path(folder).glob("state.json.unsupported-*")), [])
            self.assertIn("version mas nueva", ct.last_state_notice())
            with self.assertRaises(ct.ToolError):
                ct.save_state({"session": "nueva"})
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            self.assertEqual({item.resolve() for item in Path(folder).iterdir()}, {path.resolve()})

    def test_legacy_state_migration_once_and_keeps_legacy(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            home = base / "home"
            legacy = home / ".colab-t3"
            legacy.mkdir(parents=True)
            (legacy / "state.json").write_text(json.dumps({
                "session": "legacy", "api_key": "clave-vieja",
                "schema_version": 1}), encoding="utf-8")
            (legacy / "studio.ini").write_text("[General]\nlang=es\n", encoding="utf-8")
            (legacy / "catalog.json").write_text("[]\n", encoding="utf-8")
            (legacy / "catalog_safetensors.json").write_text("[]\n", encoding="utf-8")
            (legacy / "venv").mkdir()
            (legacy / "venv" / "marker").write_text("x", encoding="utf-8")
            (legacy / "colab-grab").mkdir()
            local = base / "LocalAppData"
            xdg = base / "xdg"
            env = dict(os.environ)
            env.pop("COLAB_T3_HOME", None)
            env["LOCALAPPDATA"] = str(local)
            env["XDG_STATE_HOME"] = str(xdg)
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(Path, "home", return_value=home):
                loaded = ct.load_state()
                self.assertEqual(loaded["session"], "legacy")
                target = (local / "ColabBridge") if os.name == "nt" else (xdg / "colab-t3")
                for name in ("state.json", "studio.ini", "catalog.json",
                             "catalog_safetensors.json"):
                    self.assertTrue((target / name).is_file(), name)
                    self.assertTrue((legacy / name).is_file(), name)
                self.assertFalse((target / "venv").exists())
                self.assertFalse((target / "colab-grab").exists())
                # Cambios en el nuevo no se pisan con una segunda llamada.
                ct.save_state({"session": "nueva", "api_key": "k"})
                self.assertEqual(ct.load_state()["session"], "nueva")
                self.assertEqual(json.loads((legacy / "state.json").read_text(
                    encoding="utf-8"))["session"], "legacy")
                # Corrupto el nuevo, tampoco se vuelve a copiar el legacy.
                (target / "state.json").write_text("{bad", encoding="utf-8")
                self.assertEqual(ct.load_state(), {})
                self.assertFalse((target / "state.json").exists())

    def test_legacy_migration_respects_override(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            home = base / "home"
            legacy = home / ".colab-t3"
            legacy.mkdir(parents=True)
            (legacy / "state.json").write_text('{"session": "legacy"}', encoding="utf-8")
            override = base / "override"
            env = dict(os.environ)
            env["COLAB_T3_HOME"] = str(override)
            env["LOCALAPPDATA"] = str(base / "LocalAppData")
            env["XDG_STATE_HOME"] = str(base / "xdg")
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(Path, "home", return_value=home):
                self.assertEqual(ct.load_state(), {})
                self.assertFalse(override.exists())
                self.assertEqual(json.loads((legacy / "state.json").read_text(
                    encoding="utf-8"))["session"], "legacy")

    def test_unreadable_state_warns_and_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"COLAB_T3_HOME": folder}):
            path = ct.state_path()
            path.write_text('{"session": "valido", "schema_version": 1}', encoding="utf-8")
            original_read = Path.read_text
            def fake_read(self, *args, **kwargs):
                if self == path:
                    raise PermissionError("bloqueado por OneDrive")
                return original_read(self, *args, **kwargs)
            with mock.patch.object(Path, "read_text", fake_read):
                self.assertEqual(ct.load_state(), {})
                self.assertIn("No se pudo leer state.json", ct.last_state_notice())
                with self.assertRaises(ct.ToolError):
                    ct.save_state({"session": "pisaria"})
            self.assertIn("valido", path.read_text(encoding="utf-8"))

    def test_state_floats_reject_infinity(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"COLAB_T3_HOME": folder}):
            ct.state_path().write_text(
                '{"schema_version": 1, "session": "colab-bridge", '
                '"download_gib": Infinity, "model_size_gb": "inf"}', encoding="utf-8")
            loaded = ct.load_state()
            self.assertNotIn("download_gib", loaded)
            self.assertNotIn("model_size_gb", loaded)
            args = ct.build_parser().parse_args(["up", "--opencode-config", "x.json"])
            self.assertEqual(ct.resolve_up_options(args, loaded)["download_gib"], 0.0)

    def test_model_manifest_not_inherited_for_other_files_or_repo(self):
        hashes = ["", "a" * 64]
        prev = {"session": "colab-bridge", "repo": "org/x-GGUF",
                "model_files": ["a.gguf", "b.gguf"],
                "model_sizes": [10, 20], "model_hashes": hashes,
                "model_file": "a.gguf"}
        prev["schema_version"] = 1
        args_same = ct.build_parser().parse_args([
            "up", "--opencode-config", "x.json", "--repo", "org/x-GGUF"])
        opts = ct.resolve_up_options(args_same, prev)
        self.assertEqual(opts["model_sizes"], [10, 20])
        self.assertEqual(opts["model_hashes"], hashes)
        args_other_files = ct.build_parser().parse_args([
            "up", "--opencode-config", "x.json", "--repo", "org/x-GGUF",
            "--model-files", "c.gguf,d.gguf"])
        opts = ct.resolve_up_options(args_other_files, prev)
        self.assertEqual(opts["model_files"], ["c.gguf", "d.gguf"])
        self.assertEqual(opts["model_sizes"], [])
        self.assertEqual(opts["model_hashes"], [])
        args_other_repo = ct.build_parser().parse_args([
            "up", "--opencode-config", "x.json", "--repo", "org/y-GGUF",
            "--model-file", "y.gguf"])
        opts = ct.resolve_up_options(args_other_repo, prev)
        self.assertEqual(opts["model_sizes"], [])
        self.assertEqual(opts["model_hashes"], [])

    def test_state_dir_caches_relative_override_across_cwd(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            first = base / "uno"
            second = base / "dos"
            first.mkdir()
            second.mkdir()
            old = os.getcwd()
            try:
                os.chdir(first)
                with mock.patch.dict(os.environ, {"COLAB_T3_HOME": "cache/state"}):
                    resolved = ct.state_dir()
                os.chdir(second)
                with mock.patch.dict(os.environ, {"COLAB_T3_HOME": "cache/state"}):
                    self.assertEqual(ct.state_dir(), resolved)
                self.assertEqual(resolved, (first / "cache" / "state").resolve())
            finally:
                os.chdir(old)

    def test_bad_state_types_are_coerced_with_defaults(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"COLAB_T3_HOME": folder}):
            state = {
                "schema_version": 1, "session": "colab-bridge",
                "model_files": "a.gguf,b.gguf", "model_sizes": "10,nope",
                "model_hashes": "bad",
                "every": "setenta", "output": {"bad": 1}, "local_port": "no",
                "remote_port": [], "context_requested": "x", "kv_kib": "64",
                "download_gib": "x", "vision": "quizas", "high_mem": 1,
                "gpu": 123, "repo": 5, "api_key": ["no"],
            }
            ct.state_path().write_text(json.dumps(state), encoding="utf-8")
            loaded = ct.load_state()
            self.assertEqual(loaded["model_files"], ["a.gguf", "b.gguf"])
            self.assertEqual(loaded["model_sizes"], [])
            self.assertEqual(loaded["model_hashes"], [])
            self.assertEqual(loaded["kv_kib"], 64)
            self.assertTrue(loaded["high_mem"])
            for key in ("every", "output", "local_port", "remote_port",
                        "context_requested", "vision", "gpu", "repo", "api_key"):
                self.assertNotIn(key, loaded)
            args = ct.build_parser().parse_args(["up", "--opencode-config", "x.json"])
            opts = ct.resolve_up_options(args, loaded)
            self.assertEqual(opts["every"], ct.DEFAULT_EVERY)
            self.assertEqual(opts["output"], ct.DEFAULT_OUTPUT)
            self.assertEqual(opts["local_port"], ct.DEFAULT_LOCAL_PORT)
            # Incluso sin pasar por load_state, un estado editado a mano no rompe.
            malformed = {"session": "colab-bridge", "model_files": "x.gguf,y.gguf",
                         "every": "abc", "output": "oops", "local_port": None,
                         "kv_kib": [], "download_gib": "nan", "context_requested": "7",
                         "high_mem": "no", "vision": "false"}
            opts = ct.resolve_up_options(args, malformed)
            self.assertEqual(opts["model_files"], ["x.gguf", "y.gguf"])
            self.assertEqual(opts["context_requested"], 7)
            self.assertFalse(opts["vision"])
            self.assertEqual(opts["download_gib"], 0.0)

    def test_main_handles_bad_state_without_traceback(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"COLAB_T3_HOME": folder}):
            ct.state_path().write_text('{"schema_version": 99}', encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out), \
                    mock.patch.object(ct, "ensure_colab_cli", return_value="colab"), \
                    mock.patch.object(ct, "get_sessions", return_value={}):
                code = ct.main(["status"])
            self.assertIn(code, (0, 1))
            self.assertNotIn("Traceback", out.getvalue())

    def test_atomic_state_write_flushes_and_fsyncs(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"COLAB_T3_HOME": folder}), \
                mock.patch.object(ct.os, "fsync") as fsync:
            ct.save_state({"session": "s"})
            fsync.assert_called()
            data = json.loads(ct.state_path().read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], ct.STATE_SCHEMA_VERSION)

    def test_agent_write_json_fsyncs(self):
        agent = load_agent_module()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.json"
            with mock.patch.object(agent.os, "fsync") as fsync:
                agent.write_json(path, {"ok": True})
            fsync.assert_called()
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"ok": True})


if __name__ == "__main__":
    unittest.main(verbosity=2)
