"""Pruebas offline de la parte 2 de la auditoría 1.5.5.

Descarga HF, supply chain, secretos/logs, estado/migración y restos de baseline.
"""

import contextlib
import importlib.util
import io
import json
import os
import stat
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import backends  # noqa: E402
import colab_t3 as ct  # noqa: E402


def load_agent():
    spec = importlib.util.spec_from_file_location(
        "remote_agent_p2_155", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DownloadSamplingTests(unittest.TestCase):
    def test_foreign_and_stale_incompletes_are_ignored(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = tmp / "models" / "org" / "model"
        download = folder / ".cache" / "huggingface" / "download"
        download.mkdir(parents=True)
        expected = ["a.safetensors", "sub/b.json"]
        short_a = agent._hf_short_hash("a.safetensors.metadata")
        short_b = agent._hf_short_hash("b.json.metadata")
        # Incompleto esperado de a.safetensors (con uuid de proceso).
        (download / f"{short_a}.e5f60708.abcd1234.incomplete").write_bytes(b"x" * 500)
        # Incompleto de un archivo que no se esta descargando.
        foreign = agent._hf_short_hash("other.safetensors.metadata")
        (download / f"{foreign}.e5f60708.incomplete").write_bytes(b"z" * 9000)
        (download / "model.gguf.incomplete").write_bytes(b"z" * 9000)
        (download / "unrelated.incomplete").write_bytes(b"z" * 9000)
        # Incompleto esperado en subcarpeta (segun metadata_path).
        subdir = download / "sub"
        subdir.mkdir()
        (subdir / f"{short_b}.11223344.incomplete").write_bytes(b"y" * 300)
        self.assertEqual(
            agent._download_progress_bytes(folder, expected), 800)
        # Solo a.safetensors: no se cuela el de sub/b.json ni los ajenos.
        self.assertEqual(
            agent._download_progress_bytes(folder, ["a.safetensors"]), 500)

    def test_destination_and_incomplete_are_not_added_for_same_file(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = tmp / "models" / "org" / "model"
        folder.mkdir(parents=True)
        (folder / "a.safetensors").write_bytes(b"a" * 400)
        (folder / "a.safetensors.incomplete").write_bytes(b"b" * 700)
        (folder / "b.safetensors").write_bytes(b"c" * 1000)
        self.assertEqual(
            agent._download_progress_bytes(folder, ["a.safetensors", "b.safetensors"]),
            1700)

    def test_newer_incomplete_wins_over_stale_larger_one_and_baseline_skips_incomplete(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder = tmp / "models" / "org" / "model"
        download = folder / ".cache" / "huggingface" / "download"
        download.mkdir(parents=True)
        short = agent._hf_short_hash("model.gguf.metadata")
        stale = download / f"{short}.oldetag.incomplete"
        stale.write_bytes(b"o" * 5000)
        os.utime(stale, (1000, 1000))
        baseline = agent._download_progress_bytes(
            folder, ["model.gguf"], include_incomplete=False)
        self.assertEqual(baseline, 0)
        fresh = download / f"{short}.newetag.abcd1234.incomplete"
        fresh.write_bytes(b"n" * 1000)
        os.utime(fresh, (2000, 2000))
        current = agent._download_progress_bytes(folder, ["model.gguf"])
        self.assertEqual(current, 1000)
        self.assertEqual(max(0, current - baseline), 1000)

    def test_worker_only_counts_monotonic_growth_as_progress(self):
        agent = load_agent()
        values = iter([100, 200, 50, 60, 50, 60, 50, 60, 50, 60])
        seen = []

        def bytes_fn():
            return next(values, 50)

        worker = "import time\ntime.sleep(5)\n"
        with mock.patch.object(agent, "HF_STALL_TIMEOUT", 0.3), \
                mock.patch.object(agent, "HF_DOWNLOAD_DEADLINE", 5.0):
            with self.assertRaisesRegex(RuntimeError, "estancada"):
                agent._run_hf_download_worker(
                    "modelo", {"mode": "snapshot"}, bytes_fn,
                    progress=lambda now, current, started: seen.append(current),
                    interval=0.05, worker_code=worker)
        self.assertIn(200, seen)
        self.assertEqual(seen, sorted(seen))
        self.assertEqual(max(seen), 200)


class SupplyChainTests(unittest.TestCase):
    def test_ensure_hf_hub_accepts_exact_pinned_versions(self):
        agent = load_agent()
        hub = types.ModuleType("huggingface_hub")
        hub.hf_hub_download = lambda **kwargs: ""
        xet = types.ModuleType("hf_xet")
        agent.run = mock.Mock(side_effect=AssertionError("no debe reinstalar"))
        versions = {"huggingface_hub": agent.HF_HUB_VERSION,
                    "hf-xet": agent.HF_XET_VERSION}
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub, "hf_xet": xet}), \
                mock.patch.object(agent, "_installed_dist_version",
                                  side_effect=lambda name: versions.get(name, "")):
            self.assertIs(agent.ensure_hf_hub(), hub)
        agent.run.assert_not_called()

    def test_ensure_hf_hub_reinstalls_and_fails_clear_if_pin_not_met(self):
        agent = load_agent()
        hub = types.ModuleType("huggingface_hub")
        hub.hf_hub_download = lambda **kwargs: ""
        hub.__version__ = "2.7.0"
        xet = types.ModuleType("hf_xet")
        xet.__version__ = "1.7.0"
        calls = []
        agent.run = lambda cmd, **kwargs: calls.append([str(c) for c in cmd])
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub, "hf_xet": xet}), \
                mock.patch.object(agent, "_installed_dist_version",
                                  side_effect=lambda name: "2.7.0" if name == "huggingface_hub" else "1.7.0"):
            with self.assertRaisesRegex(RuntimeError, "pins fijados"):
                agent.ensure_hf_hub()
        command = next(cmd for cmd in calls if "pip" in cmd)
        self.assertIn(f"huggingface_hub[hf_xet]=={agent.HF_HUB_VERSION}", command)
        self.assertIn(f"hf-xet=={agent.HF_XET_VERSION}", command)
        self.assertNotIn("-U", command)

    def test_opencode_subprocesses_do_not_inherit_hf_token(self):
        captured = []

        def fake_capture(cmd, timeout=None, env=None, cwd=None):
            captured.append(dict(env or {}))
            return SimpleNamespace(returncode=0, stdout="colab/m\n", stderr="")

        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_token_secreto123",
                                          "HUGGING_FACE_HUB_TOKEN": "hf_otro123",
                                          "OPENCODE_CONFIG_CONTENT": "{}",
                                          "OTRA": "1"}), \
                mock.patch.object(ct.shutil, "which", return_value="opencode"), \
                mock.patch.object(ct, "run_capture", side_effect=fake_capture):
            ct.verify_opencode_model("colab", "m")
            ct.reload_opencode_service()
        self.assertEqual(len(captured), 2)
        for env in captured:
            self.assertNotIn("HF_TOKEN", env)
            self.assertNotIn("HUGGING_FACE_HUB_TOKEN", env)
            self.assertNotIn("OPENCODE_CONFIG_CONTENT", env)
            self.assertEqual(env.get("OTRA"), "1")


class SecretsAndLogsTests(unittest.TestCase):
    def test_opencode_backup_does_not_keep_old_api_key(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = tmp / "opencode.jsonc"
        cfg.write_text(json.dumps({
            "providers": {
                "colab": {"settings": {"baseURL": "http://127.0.0.1:18080/v1",
                                        "apiKey": "clave-vieja-secreta"}},
                "otro": {"name": "otro"},
            },
            "model": "colab/m",
        }, indent=2), encoding="utf-8")
        entry = ct.build_provider_entry(
            base_url="http://127.0.0.1:18080/v1", api_key="clave-nueva",
            model_key="m", served_model_id="m", display_name="M",
            context=4096, output=1024, has_vision=False)
        changed, backup = ct.update_opencode_provider(cfg, "colab", entry)
        self.assertTrue(changed)
        self.assertTrue(backup and backup.exists())
        text = backup.read_text(encoding="utf-8")
        self.assertNotIn("clave-vieja-secreta", text)
        self.assertIn("[redacted]", text)
        doc = json.loads(backup.read_text(encoding="utf-8"))
        self.assertIn("otro", doc["providers"])
        self.assertEqual(doc["providers"]["colab"]["settings"]["baseURL"],
                         "http://127.0.0.1:18080/v1")
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(backup.stat().st_mode), 0o600)
        # La configuracion nueva tiene la clave nueva; el backup, ninguna vieja.
        current = json.loads(cfg.read_text(encoding="utf-8"))
        self.assertEqual(current["providers"]["colab"]["settings"]["apiKey"],
                         "clave-nueva")

    def test_public_tunnel_url_is_masked_in_cli_ui_and_remote_logs(self):
        url = "https://abc-def.trycloudflare.com/v1"
        self.assertNotIn("trycloudflare", ct._clean(f"Endpoint: {url}"))
        self.assertIn("***", ct._clean(f"Endpoint: {url}"))
        self.assertNotIn("trycloudflare", backends.redact(f"tunel {url}"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ct.emit(f"Tunel Cloudflare activo: {url}")
        self.assertNotIn("trycloudflare", out.getvalue())
        agent = load_agent()
        self.assertNotIn("trycloudflare",
                         agent.redact(f"cloudflared listo: {url}"))
        # UI: mask_log delega en backends.redact y tambien oculta la URL publica.
        import studio
        masked = studio.Studio.mask_log(f"Tunel activo: {url}", ["api-secreta"])
        self.assertNotIn("trycloudflare", masked)

    def test_prepare_log_rotates_previous_and_logs_are_private(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        log = tmp / "server.log"
        log.write_text("diagnostico anterior\n", encoding="utf-8")
        agent.prepare_log(log)
        self.assertTrue(log.exists())
        self.assertEqual(log.stat().st_size, 0)
        rotated = tmp / "server.log.1"
        self.assertEqual(rotated.read_text(encoding="utf-8"), "diagnostico anterior\n")
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(log.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(rotated.stat().st_mode), 0o600)
        # Un arranque que aun no escribio nada no pisa el .1 valido.
        agent.prepare_log(log)
        self.assertEqual(rotated.read_text(encoding="utf-8"), "diagnostico anterior\n")

        class Stream:
            def __init__(self, chunks):
                self.chunks = list(chunks)

            def read(self, size):
                return self.chunks.pop(0) if self.chunks else b""

            def close(self):
                pass

        proc = mock.Mock(stdout=Stream([b"nueva salida"]))
        agent.start_log_pump(proc, log, max_bytes=100)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not log.read_bytes().endswith(b"nueva salida"):
            time.sleep(0.02)
        self.assertTrue(log.read_bytes().endswith(b"nueva salida"))
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(log.stat().st_mode), 0o600)


class StateMigrationTests(unittest.TestCase):
    def test_state_is_normalized_and_bounded_on_load(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp)}))
        raw = {
            "schema_version": 1, "session": "  colab-bridge  ",
            "repo": "org/model", "every": -5, "output": -9,
            "local_port": 99999, "remote_port": 0, "context_requested": 10**12,
            "kv_kib": -3, "tunnel_pid": -4, "download_gib": -2,
            "temperature": 99, "top_p": -1, "top_k": 10**9, "min_p": 2,
            "api_key": "clave con espacio", "tunnel_url": "https://evil.example/v1",
            "tunnel_mode": "otro", "tunnel_identity": "no",
            "orphaned_credentials": {"no": "lista"}, "unknown_key": "x",
            "gpu": 42, "high_mem": "no", "model_files": "a.gguf, b.gguf",
            "model_sizes": "10, nope", "model_hashes": "bad",
            "credential_error": "stale", "vram_gib": "Infinity",
        }
        ct.state_path().write_text(json.dumps(raw), encoding="utf-8")
        loaded = ct.load_state()
        self.assertEqual(loaded["session"], "colab-bridge")
        self.assertEqual(loaded["every"], ct.MIN_EVERY)
        self.assertEqual(loaded["output"], 1)
        self.assertEqual(loaded["local_port"], 65535)
        self.assertEqual(loaded["remote_port"], 1)
        self.assertEqual(loaded["context_requested"], 1048576)
        self.assertEqual(loaded["kv_kib"], 0)
        self.assertNotIn("tunnel_pid", loaded)
        self.assertEqual(loaded["download_gib"], 0.0)
        self.assertEqual(loaded["temperature"], 5.0)
        self.assertEqual(loaded["top_p"], 0.0)
        self.assertEqual(loaded["top_k"], 1000000)
        self.assertEqual(loaded["min_p"], 1.0)
        self.assertNotIn("api_key", loaded)
        self.assertNotIn("tunnel_url", loaded)
        self.assertNotIn("tunnel_mode", loaded)
        self.assertNotIn("tunnel_identity", loaded)
        self.assertNotIn("orphaned_credentials", loaded)
        self.assertEqual(loaded["unknown_key"], "x")
        self.assertNotIn("gpu", loaded)
        self.assertNotIn("credential_error", loaded)
        self.assertNotIn("vram_gib", loaded)
        self.assertEqual(loaded["model_files"], ["a.gguf", "b.gguf"])
        self.assertEqual(loaded["model_sizes"], [])
        self.assertEqual(loaded["model_hashes"], [])
        self.assertEqual(loaded["schema_version"], ct.STATE_SCHEMA_VERSION)
        self.assertFalse(loaded["high_mem"])
        args = ct.build_parser().parse_args(["up", "--opencode-config", "x.json"])
        opts = ct.resolve_up_options(args, loaded)
        self.assertTrue(1 <= opts["local_port"] <= 65535)
        self.assertTrue(opts["output"] > 0)

    def test_load_state_uses_same_lock_as_save_state(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp)}))
        ct.save_state({"session": "s", "api_key": "k"})
        seen = []
        real_lock = ct.file_lock

        @contextlib.contextmanager
        def spy(path, timeout=15.0):
            seen.append(Path(path).name)
            with real_lock(path, timeout=timeout):
                yield

        with mock.patch.object(ct, "file_lock", spy):
            self.assertEqual(ct.load_state()["session"], "s")
            ct.save_state({"session": "s2", "api_key": "k"})
        self.assertEqual(seen.count("state.lock"), 2)
        self.assertFalse((tmp / "state.lock").exists())

    def test_partial_legacy_migration_completes_missing_files(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        home = tmp / "home"
        legacy = home / ".colab-t3"
        legacy.mkdir(parents=True)
        (legacy / "state.json").write_text(
            json.dumps({"session": "legacy", "schema_version": 1}), encoding="utf-8")
        (legacy / "studio.ini").write_text("[General]\nlang=es\n", encoding="utf-8")
        (legacy / "catalog.json").write_text("[]\n", encoding="utf-8")
        target = tmp / "target"
        target.mkdir()
        (target / "state.json").write_text(
            json.dumps({"session": "partial", "schema_version": 1}), encoding="utf-8")
        env = dict(os.environ)
        env.pop("COLAB_T3_HOME", None)
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(Path, "home", return_value=home):
            self.assertTrue(ct._migrate_legacy_state(target))
            self.assertEqual((target / "studio.ini").read_text(encoding="utf-8"),
                             "[General]\nlang=es\n")
            self.assertTrue((target / "catalog.json").is_file())
            self.assertTrue((target / ct.LEGACY_MIGRATION_MARKER).is_file())
            # El estado que ya estaba en el destino no se pisa.
            self.assertEqual(json.loads((target / "state.json").read_text(encoding="utf-8"))["session"],
                             "partial")
            self.assertFalse(ct._migrate_legacy_state(target))
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE((target / "state.json").stat().st_mode), 0o600)

    def test_orphan_cleanup_skips_active_and_unidentifiable_ids(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp)}))
        vault = mock.Mock()
        state = {"session": "s", "credential": "s",
                 "orphaned_credentials": ["s", "old-1", "bad id", "old-1", 7]}
        with mock.patch.dict(sys.modules, keyring=vault), \
                mock.patch.object(ct, "warn"):
            ct._cleanup_orphaned_credentials(state)
        deleted = [call.args for call in vault.delete_password.call_args_list]
        self.assertEqual(deleted, [("Colab Bridge", "old-1")])
        self.assertNotIn("orphaned_credentials", state)


class ReviewRoundOneTests(unittest.TestCase):
    def test_studio_open_opencode_strips_hf_token_from_env(self):
        import importlib.util
        if importlib.util.find_spec("PySide6") is None:
            self.skipTest("PySide6 no disponible")
        import studio
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for platform_case in ("nt", "linux"):
            with self.subTest(platform=platform_case):
                dummy = SimpleNamespace(
                    t=lambda en, es: en,
                    error=mock.Mock(),
                    hint=mock.Mock(),
                )
                env_base = {"HF_TOKEN": "hf_secreto12345",
                            "HUGGING_FACE_HUB_TOKEN": "hf_otro12345",
                            "OTRA": "1"}
                with mock.patch.dict(os.environ, env_base), \
                        mock.patch.object(studio.QFileDialog, "getExistingDirectory",
                                          return_value=str(tmp)), \
                        mock.patch.object(studio.shutil, "which",
                                          side_effect=lambda name: {
                                              "opencode": "/usr/bin/opencode",
                                              "x-terminal-emulator": "/usr/bin/terminal",
                                          }.get(name)), \
                        mock.patch.object(studio.subprocess, "CREATE_NEW_CONSOLE", 0x10,
                                          create=True), \
                        mock.patch.object(studio.subprocess, "Popen") as popen, \
                        mock.patch.object(studio.sys, "platform", "linux"):
                    if platform_case == "nt":
                        with mock.patch.object(studio.os, "name", "nt"):
                            studio.Studio.open_opencode(dummy)
                    else:
                        with mock.patch.object(studio.os, "name", "posix"):
                            studio.Studio.open_opencode(dummy)
                popen.assert_called_once()
                env = popen.call_args.kwargs.get("env")
                self.assertIsInstance(env, dict)
                self.assertNotIn("HF_TOKEN", env)
                self.assertNotIn("HUGGING_FACE_HUB_TOKEN", env)
                self.assertEqual(env.get("OTRA"), "1")

    def test_ssh_tunnel_rotated_log_is_private_and_does_not_follow_symlinks(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        log_path = tmp / "tunnel-s.log"
        log_path.write_text("diagnostico viejo\n", encoding="utf-8")
        if os.name != "nt":
            os.chmod(log_path, 0o644)
        fake_proc = mock.Mock(pid=555)
        fake_proc.poll.return_value = None
        state = {}
        with mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp)}), \
                mock.patch.object(ct, "check_endpoint",
                                  side_effect=[{"ok": False}, {"ok": True}]), \
                mock.patch.object(ct, "TUNNEL_RETRY_ATTEMPTS", 1), \
                mock.patch.object(ct, "port_in_use", return_value=False), \
                mock.patch.object(ct, "_ssh_exe", return_value="ssh"), \
                mock.patch.object(ct, "_kill_orphan_proxies"), \
                mock.patch.object(ct, "_local_process_identity",
                                  return_value={"starttime": None, "cmdline": ""}), \
                mock.patch.object(ct, "venv_python", return_value=Path("python")), \
                mock.patch.object(ct, "save_state"), \
                mock.patch.object(ct.subprocess, "Popen", return_value=fake_proc), \
                mock.patch.object(ct.time, "sleep"), \
                mock.patch.object(ct, "step"):
            ct.open_ssh_tunnel(state, Path(__file__), "s", Path("key"),
                               18080, 8090, "k", "m")
        rotated = tmp / "tunnel-s.log.1"
        self.assertEqual(rotated.read_text(encoding="utf-8"), "diagnostico viejo\n")
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(rotated.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(log_path.stat().st_mode), 0o600)

        # Un enlace en el log no debe cambiar los permisos de su destino.
        if os.name != "nt":
            outside = tmp / "outside.txt"
            outside.write_text("ajeno\n", encoding="utf-8")
            os.chmod(outside, 0o644)
            link = tmp / "link.log"
            try:
                link.symlink_to(outside)
            except OSError:
                self.skipTest("symlinks no disponibles")
            self.assertFalse(ct._ensure_private_file(link, 0o600))
            self.assertEqual(stat.S_IMODE(outside.stat().st_mode), 0o644)
            agent = load_agent()
            agent.prepare_log(link)
            self.assertFalse(link.is_symlink())
            self.assertEqual(stat.S_IMODE(outside.stat().st_mode), 0o644)
            self.assertEqual(stat.S_IMODE(link.stat().st_mode), 0o600)

    def test_state_rejects_all_control_characters(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp)}))
        raw = {
            "schema_version": 1, "session": "s",
            "display_name": "malo\x1b[31m",
            "gpu_name": "GPU\tname",
            "alias": "alias\x7f",
            "model_files": ["ok.gguf", "malo\x01.gguf"],
            "tunnel_identity": {"starttime": "1\x1b", "cmdline": "ok\x9b",
                                "name\x07": "x"},
            "orphaned_credentials": ["buena", "mala\x1b"],
        }
        ct.state_path().write_text(json.dumps(raw), encoding="utf-8")
        loaded = ct.load_state()
        self.assertNotIn("display_name", loaded)
        self.assertNotIn("gpu_name", loaded)
        self.assertNotIn("alias", loaded)
        self.assertEqual(loaded["model_files"], ["ok.gguf"])
        self.assertNotIn("tunnel_identity", loaded)
        self.assertEqual(loaded["orphaned_credentials"], ["buena"])

    def test_unchanged_provider_sanitizes_old_backup_with_secret(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        entry = ct.build_provider_entry(
            base_url="http://127.0.0.1:18080/v1", api_key="clave-nueva",
            model_key="m", served_model_id="m", display_name="M",
            context=4096, output=1024, has_vision=False)
        cfg = tmp / "opencode.jsonc"
        cfg.write_text(json.dumps({"providers": {"colab": entry}}), encoding="utf-8")
        backup = cfg.with_name(cfg.name + ".colab-t3.bak")
        backup.write_text(json.dumps({
            "providers": {"colab": {"settings": {"apiKey": "clave-vieja"}}},
        }), encoding="utf-8")
        if os.name != "nt":
            os.chmod(backup, 0o644)
        changed, returned = ct.update_opencode_provider(cfg, "colab", entry)
        self.assertFalse(changed)
        self.assertIsNone(returned)
        text = backup.read_text(encoding="utf-8")
        self.assertNotIn("clave-vieja", text)
        self.assertIn("[redacted]", text)
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(backup.stat().st_mode), 0o600)


class BaselineRestTests(unittest.TestCase):
    def test_kill_process_tree_rescans_after_root_dies(self):
        calls = []
        seen = set()

        def descendants(pid):
            seen.add(pid)
            if pid == 123:
                return {456}
            if pid == 456:
                return {789}
            return set()

        with mock.patch.object(ct.os, "name", "posix"), \
                mock.patch.object(ct.signal, "SIGKILL", 9, create=True), \
                mock.patch.object(ct.os, "getpgid", return_value=99999, create=True), \
                mock.patch.object(ct, "_descendant_pids", side_effect=descendants), \
                mock.patch.object(ct, "_proc_starttime", return_value=None), \
                mock.patch.object(ct, "pid_alive", side_effect=lambda p: p in (456, 789)), \
                mock.patch.object(ct.os, "kill",
                                  side_effect=lambda p, s: calls.append((p, s)), create=True), \
                mock.patch.object(ct.os, "killpg", side_effect=AssertionError("grupo ajeno"),
                                  create=True), \
                mock.patch.object(ct.time, "monotonic",
                                  side_effect=[0.0, 0.1, 10.0, 10.0, 20.0]), \
                mock.patch.object(ct.time, "sleep"):
            ct.kill_process_tree(123, grace=1)
        self.assertIn(456, seen)
        self.assertIn((789, 9), calls)

    def test_catalog_health_is_checked_on_first_tick_not_after_six_hours(self):
        import importlib.util
        if importlib.util.find_spec("PySide6") is None:
            self.skipTest("PySide6 no disponible")
        import studio
        app = studio.QApplication.instance() or studio.QApplication([])
        self.assertIsNotNone(app)
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(tmp),
                                          "BRIDGE_OFFLINE": "1"}), \
                mock.patch.object(studio.cli, "load_state", return_value={}), \
                mock.patch.object(studio.Studio, "poll"), \
                mock.patch.object(studio.Studio, "background"):
            w = studio.Studio()
            self.addCleanup(w.hide)
            self.addCleanup(w.timer.stop)
            self.assertLessEqual(w.next_catalog_check,
                                 time.monotonic() + 1.0)
            with mock.patch.object(w, "check_catalog_health") as check:
                w.page = 0
                w.tick()
            check.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
