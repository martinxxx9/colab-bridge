"""Regresiones corregidas en 1.6.2: reservas sin confirmar, reintentos y cache."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bridge  # noqa: E402
import colab_t3 as cli  # noqa: E402
import models  # noqa: E402

if find_spec("PySide6"):
    import studio

MIB = 1024 * 1024
GIB = 1024 ** 3


def load_agent():
    spec = importlib.util.spec_from_file_location("agent_162", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(find_spec("PySide6"), "PySide6 no instalado")
class StudioCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = studio.QApplication.instance() or studio.QApplication([])

    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.dict(os.environ, COLAB_T3_HOME=home, BRIDGE_OFFLINE="1"))
        self.saved = {}
        self.enterContext(mock.patch.object(studio.cli, "load_state",
                                            side_effect=lambda *a, **k: dict(self.saved)))
        self.enterContext(mock.patch.object(studio.cli, "save_state"))
        self.enterContext(mock.patch.object(studio.Studio, "poll"))
        self.background = self.enterContext(mock.patch.object(studio.Studio, "background"))
        self.enterContext(mock.patch.object(studio, "notification_sound"))

    def window(self):
        w = studio.Studio()
        w.setAttribute(studio.Qt.WA_DontShowOnScreen)
        w.show()
        self.addCleanup(w.hide)
        self.addCleanup(w.timer.stop)
        w.save_preference("reserved", False)
        w.pending = False
        return w

    def reserved(self, w):
        return studio.pref_bool(w.prefs, "reserved", False)

    def failed(self, w, job="reserve", cancelled=False):
        w.set_reserved(True)
        w.job, w.cancelled, w.buffer = job, cancelled, "ERROR: fallo"
        w.done(1)

    def probes(self):
        return [call for call in self.background.call_args_list if call.args[0] == "probe"]


class ReservaSinConfirmarTests(StudioCase):
    def test_unanswered_probe_keeps_warning_and_reservation(self):
        w = self.window()
        self.failed(w, "reserve")
        self.assertFalse(w.pending)
        w.handle_probe(None)
        self.assertTrue(self.reserved(w))
        self.assertFalse(w.alert.isHidden())
        self.assertGreater(w._recheck_at, 0)

    def test_recheck_runs_later_and_finds_the_vm(self):
        w = self.window()
        self.failed(w, "reserve")
        w.handle_probe(None)
        before = len(self.probes())
        w._check_unconfirmed_reservation(time.monotonic())
        self.assertEqual(len(self.probes()), before)
        w._check_unconfirmed_reservation(w._recheck_at + 1)
        self.assertEqual(len(self.probes()), before + 1)
        w.handle_probe({w.session: {"hardware": "A100"}})
        self.assertTrue(w.release.isEnabled())
        self.assertTrue(w.alert.isHidden())
        self.assertEqual(w._recheck_at, 0)

    def test_startup_probe_without_answer_keeps_reservation(self):
        w = self.window()
        w.save_preference("reserved", True)
        w._probe_reason = "startup"
        w.handle_probe(None)
        self.assertTrue(self.reserved(w))
        self.assertGreater(w._recheck_at, 0)

    def test_late_assignment_is_checked_again_before_forgetting_it(self):
        w = self.window()
        self.failed(w, "reserve", cancelled=True)
        w.handle_probe({})
        self.assertFalse(w.alert.isHidden())
        for _ in studio.RESERVATION_RECHECK_DELAYS:
            self.assertTrue(self.reserved(w))
            w._check_unconfirmed_reservation(w._recheck_at + 1)
            w.handle_probe({})
        self.assertTrue(w.alert.isHidden())
        self.assertFalse(self.reserved(w))
        self.assertEqual(w._recheck_at, 0)

    def test_recheck_does_not_clear_an_unrelated_error(self):
        w = self.window()
        self.failed(w, "reserve")
        w.handle_probe(None)
        w.error("otro error")
        for _ in range(len(studio.RESERVATION_RECHECK_DELAYS) + 1):
            w._probe_reason = "recheck"
            w.handle_probe({})
        self.assertFalse(w.alert.isHidden())
        self.assertFalse(self.reserved(w))

    def test_failed_install_with_no_vm_clears_reservation(self):
        w = self.window()
        self.failed(w, "up")
        w.handle_probe({})
        self.assertFalse(self.reserved(w))
        self.assertEqual(w._recheck_at, 0)

    def test_new_job_cancels_the_recheck(self):
        w = self.window()
        self.failed(w, "reserve")
        w.handle_probe(None)
        with mock.patch.object(studio.threading, "Thread"):
            w.run(["down", "--session", w.session])
        self.assertEqual(w._recheck_at, 0)
        w.job = None


    def test_new_job_discards_a_probe_already_running(self):
        w = self.window()
        w.save_preference("reserved", True)
        w.tasks.add("probe")
        generation = w.task_generations["probe"] = 7
        with mock.patch.object(studio.threading, "Thread"):
            w.run(["reserve"])
        self.failed(w, "reserve")
        w._task_completed("probe", generation, {})
        self.assertTrue(self.reserved(w))
        self.assertFalse(w.alert.isHidden())
        self.assertNotIn("probe", w.tasks)


class ReintentoUiTests(StudioCase):
    def test_server_down_retry_keeps_session_options(self):
        w = self.window()
        w.client, w.api_only, w.use_drive = "Cline", True, True
        w._show_server_down({"ok": True, "server_running": False, "gpu_name": "T4"})
        self.assertEqual(w._retry_args, [
            "up", "--existing", "--test-tools", "--secure", "--client", "Cline",
            "--drive", "--no-configure"])
        w._clear_server_down_state()
        self.assertTrue(w.alert.isHidden())

    def test_recover_restores_drive(self):
        w = self.window()
        w.use_drive = False
        st = {"session": "s", "display_name": "M", "repo": "a/b", "model_file": "b.gguf",
              "context": 4096, "drive": True, "api_key": "fixture"}
        w.result("recover", (st, {"ok": True, "server_running": True, "gpu_name": "T4"}, True))
        self.assertTrue(w.use_drive)

    def test_benchmark_from_previous_session_is_dropped(self):
        w = self.window()
        w._last_benchmark = {"decode_tok_s": 50.0}
        w._mark_vm_lost()
        self.assertIsNone(w._last_benchmark)

    def test_chat_without_connection_does_not_lose_the_question(self):
        w = self.window()
        w.connection = {}
        w.chat()
        w.chat_question.setText("hola")
        before = len(self.background.call_args_list)
        w.chat_send.click()
        self.assertEqual(w.chat_question.text(), "hola")
        self.assertTrue(w.chat_send.isEnabled())
        self.assertEqual(len(self.background.call_args_list), before)
        w.chat_dialog.close()

    def test_vllm_stages(self):
        w = self.window()
        w.job = "up"
        w.consume("[remoto] Instalando vLLM 1.0 en la VM (puede tardar)...\n")
        self.assertIn("vLLM", w.stage)
        self.assertNotIn("Mistral", w.stage)
        w.consume("[remoto] Instalando vLLM (fork Mistral)... (30 s)\n")
        self.assertIn("Mistral", w.stage)
        w.job = None


@unittest.skipUnless(find_spec("PySide6"), "PySide6 no instalado")
class BenchmarkStreamTests(unittest.TestCase):
    def run_stream(self, lines):
        class Response(list):
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False
        with mock.patch.object(studio.cli, "_open_with_deadline", return_value=Response(lines)):
            return studio.run_streaming_benchmark("http://127.0.0.1:1/v1", "", "m")

    chunk = b'data: {"choices":[{"delta":{"content":"a"}}]}\n'

    def test_cut_stream_is_an_error(self):
        with self.assertRaises(ValueError):
            self.run_stream([self.chunk] * 3)

    def test_complete_streams_are_accepted(self):
        self.assertTrue(self.run_stream([self.chunk, b"data: [DONE]\n"]))
        self.assertTrue(self.run_stream(
            [self.chunk, b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n']))


class HerenciaUpTests(unittest.TestCase):
    def options(self, argv, previous):
        return cli.resolve_up_options(cli.build_parser().parse_args(["up", *argv]), previous)

    def previous(self, **extra):
        return {"session": cli.DEFAULT_SESSION, "repo": "org/M-GGUF", "model_file": "m.gguf", "quant": "Q4_K_M",
                "mmproj_file": "", "backend": "llamacpp", "format": "gguf", "kv_cache": "q8_0",
                "cpu_offload": True, **extra}

    def test_retry_inherits_kv_and_offload(self):
        opts = self.options(["--existing"], self.previous())
        self.assertEqual((opts["kv_cache"], opts["cpu_offload"]), ("q8_0", True))

    def test_explicit_values_win(self):
        opts = self.options(["--kv-cache", "auto", "--no-cpu-offload"], self.previous())
        self.assertEqual((opts["kv_cache"], opts["cpu_offload"]), ("auto", False))

    def test_other_repo_does_not_inherit(self):
        opts = self.options(["--repo", "org/Otro-GGUF", "--model-file", "o.gguf"], self.previous())
        self.assertEqual((opts["kv_cache"], opts["cpu_offload"]), ("auto", False))

    def test_missing_or_invalid_saved_kv_is_auto(self):
        for value in (None, "", "raro"):
            self.assertEqual(self.options([], self.previous(kv_cache=value))["kv_cache"], "auto")

    def test_safetensors_vision_is_inherited(self):
        previous = {"session": cli.DEFAULT_SESSION, "repo": "org/V", "backend": "vllm",
                    "format": "safetensors", "architecture": "Qwen2VLForConditionalGeneration",
                    "model_file": "model.safetensors",
                    "model_files": ["model.safetensors", "config.json"], "vision": True}
        self.assertTrue(self.options([], previous)["vision"])
        self.assertFalse(self.options(["--no-vision"], previous)["vision"])

    def test_drive_survives_the_state_file(self):
        self.assertIn("drive", cli._STATE_BOOL_KEYS)


class CacheRemotaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.agent = load_agent()
        self.agent.MODELS = self.tmp / "models"
        self.agent.WORK = self.tmp / "work"
        self.agent.WORK.mkdir()
        self.folder = self.agent.MODELS / "org" / "model"
        self.folder.mkdir(parents=True)
        self.enterContext(mock.patch.dict(os.environ, BRIDGE_OFFLINE="1"))

    def ensure_from_drive(self, expected):
        cached = self.folder / "m.gguf"
        cached.write_bytes(b"GGUF" + b"\0" * (2 * MIB))
        seen = []

        def download(repo_id, filename, local_dir, **kwargs):
            path = Path(local_dir) / filename
            seen.append(path.exists())
            if not path.exists():
                path.write_bytes(b"GGUF" + b"\1" * (2 * MIB))
            return str(path)
        hub = mock.Mock()
        hub.hf_hub_download.side_effect = download
        with mock.patch.object(self.agent, "ensure_hf_hub", return_value=hub), \
                mock.patch.object(self.agent, "_models_in_drive", return_value=True), \
                mock.patch.object(self.agent, "_hf_sibling_expected", return_value=expected):
            self.agent.ensure_model("org/model", "m.gguf")
        return seen

    def test_drive_copy_survives_when_hf_does_not_answer(self):
        self.assertEqual(self.ensure_from_drive((None, "")), [True])

    def test_drive_copy_with_wrong_size_is_replaced(self):
        self.assertEqual(self.ensure_from_drive((2 * MIB + 4, hashlib.sha256(
            b"GGUF" + b"\1" * (2 * MIB)).hexdigest())), [False])

    def disk(self, free_gib, files, sizes, download_gib):
        params = {"download_gib": download_gib, "model_sizes": sizes}
        cfg = {"repo": "org/model", "model_file": files[0], "model_files": files}
        usage = types.SimpleNamespace(free=int(free_gib * GIB))
        with mock.patch.object(self.agent.shutil, "disk_usage", return_value=usage):
            return self.agent._check_model_disk_space(params, cfg, "llamacpp", False)

    def test_completed_shards_are_not_counted_twice(self):
        files = ["a-00001-of-00002.gguf", "a-00002-of-00002.gguf"]
        real = Path.stat

        def stat(path, **kwargs):
            info = real(path, **kwargs)
            if path.name == files[0]:
                return types.SimpleNamespace(st_size=20 * GIB, st_mode=info.st_mode)
            return info
        (self.folder / files[0]).write_bytes(b"GGUF")
        with mock.patch.object(Path, "stat", stat):
            # Quedan 20 GiB por bajar + 8 de margen.
            self.disk(30, files, [20 * GIB, 20 * GIB], 40)
            with self.assertRaises(RuntimeError):
                self.disk(27, files, [20 * GIB, 20 * GIB], 40)
            # Un shard de otro tamano se descarga entero otra vez.
            with self.assertRaises(RuntimeError):
                self.disk(30, files, [21 * GIB, 20 * GIB], 40)
            # Estar todos presentes no basta si uno esta truncado.
            with self.assertRaises(RuntimeError):
                self.disk(20, files[:1], [40 * GIB], 40)
            self.assertTrue(self.disk(9, files[:1], [20 * GIB], 20))

    def test_only_abandoned_temporaries_are_removed(self):
        cache = self.folder / ".cache" / "huggingface" / "download"
        cache.mkdir(parents=True)
        short = self.agent._hf_short_hash("m.gguf.metadata")
        old, live, other = (cache / f"{name}.incomplete" for name in
                            (f"{short}.etag.uuid1", f"{short}.etag.uuid2", "ajeno.etag"))
        for path in (old, live, other):
            path.write_bytes(b"x" * 100)
        past = time.time() - 3600
        os.utime(old, (past, past))
        os.utime(other, (past, past))
        self.assertEqual(self.agent._drop_stale_incompletes(self.folder, ["m.gguf"]), 100)
        self.assertEqual([p.exists() for p in (old, live, other)], [False, True, True])

    def test_only_bad_shards_are_discarded(self):
        good, bad = b"g" * 100, b"b" * 100
        (self.folder / "good.safetensors").write_bytes(good)
        (self.folder / "bad.safetensors").write_bytes(bad)
        removed = self.agent._discard_bad_safetensors(
            self.folder, ["good.safetensors", "bad.safetensors", "falta.safetensors"],
            [100, 100, 100], [hashlib.sha256(good).hexdigest(), "0" * 64, "1" * 64])
        self.assertEqual(removed, ["bad.safetensors"])
        self.assertTrue((self.folder / "good.safetensors").exists())


class TokenYActualizadorTests(unittest.TestCase):
    def test_saved_token_is_used_when_env_is_empty(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(models, "token_provider", lambda: "hf_saved"):
            self.assertEqual(models._hf_headers()["Authorization"], "Bearer hf_saved")
            os.environ["HF_TOKEN"] = "hf_env"
            self.assertEqual(models.hf_token(), "hf_env")

    def test_token_provider_failure_is_not_fatal(self):
        with mock.patch.dict(os.environ, HF_TOKEN="", HUGGING_FACE_HUB_TOKEN=""), \
                mock.patch.object(models, "token_provider", mock.Mock(side_effect=OSError)):
            self.assertNotIn("Authorization", models._hf_headers())

    def install(self, version, missing=()):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        files = {}
        for relative in bridge.REQUIRED_INSTALL_FILES:
            if relative in missing:
                continue
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            data = (f'VERSION = "{version}"\n' if relative == "colab_t3.py" else relative).encode()
            path.write_bytes(data)
            files[relative] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        (folder / bridge.MANIFEST_NAME).write_text(json.dumps({"files": files}), "utf-8")
        return folder

    def test_old_install_is_a_valid_rollback(self):
        added = tuple(bridge.FILES_ADDED_IN)
        self.assertTrue(bridge._valid_install(self.install("1.5.7", added), "1.5.7"))
        self.assertFalse(bridge._valid_install(self.install("1.6.0", added), "1.6.0"))
        self.assertTrue(bridge._valid_install(self.install("1.6.2"), "1.6.2"))

    def test_typographic_quotes_are_escaped(self):
        self.assertEqual(bridge._ps_quote("a'b\u2019c"), "'a''b\u2019\u2019c'")


@unittest.skipUnless(os.name == "nt", "accesos directos de Windows")
class AccesosDirectosTests(unittest.TestCase):
    def shell(self, script):
        return subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                               "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
                               "$w=New-Object -ComObject WScript.Shell; " + script],
                              check=True, capture_output=True, text=True, encoding="utf-8",
                              timeout=60).stdout

    def test_every_managed_shortcut_is_updated(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        root = tmp / "Programs"
        old, new = (root / v / "Colab-Bridge" / "Colab-Bridge.exe" for v in ("1.0.0", "1.0.1"))
        foreign = tmp / "portable" / "Colab-Bridge.exe"
        for exe in (old, new, foreign):
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"x")
        targets = {tmp / "uno.lnk": old, tmp / "dos.lnk": old, tmp / "ajeno.lnk": foreign}
        self.shell("".join(
            f"$s=$w.CreateShortcut({bridge._ps_quote(link)}); "
            f"$s.TargetPath={bridge._ps_quote(exe)}; $s.Save(); "
            for link, exe in targets.items()))
        broken = tmp / "roto.lnk"
        broken.write_bytes(b"no es un acceso directo")
        with mock.patch.object(Path, "is_file", side_effect=PermissionError):
            updated = bridge.update_shortcuts(new, links=[broken, *targets])
        self.assertEqual((updated, bridge.LAST_SHORTCUT_ERROR), (2, ""))
        found = self.shell("".join(
            f"$w.CreateShortcut({bridge._ps_quote(link)}).TargetPath; " for link in targets))
        self.assertEqual([Path(line).parent.parent.name for line in found.split("\n") if line.strip()],
                         ["1.0.1", "1.0.1", tmp.name])


@unittest.skipIf(os.name == "nt", "senales POSIX")
class CancelarPosixTests(unittest.TestCase):
    def test_sigterm_kills_the_streamed_child(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import colab_t3 as c;"
                "c.cmd_login = lambda a: c.run_stream([sys.executable, '-u', '-c',"
                " 'import os,time; print(\"PID=%d\" % os.getpid()); time.sleep(60)'])[0];"
                "sys.exit(c.main(['login']))")
        proc = subprocess.Popen([sys.executable, "-u", "-c", code, str(ROOT)],
                                stdout=subprocess.PIPE, text=True, start_new_session=True)
        self.addCleanup(proc.stdout.close)
        self.addCleanup(proc.kill)
        child = 0
        for line in proc.stdout:
            if line.startswith("PID="):
                child = int(line[4:])
                break
        self.assertTrue(cli.pid_alive(child))
        proc.terminate()
        self.assertEqual(proc.wait(timeout=15), 130)
        deadline = time.monotonic() + 5
        while cli.pid_alive(child) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(cli.pid_alive(child))


if __name__ == "__main__":
    unittest.main()
