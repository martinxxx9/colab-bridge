"""Auditoria 1.6.3: nucleo (subprocesos, locks, estado, OpenCode, HTTP, SSH)."""

import http.client
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import colab_t3 as ct


class _OsProxy:
    """`ct.os` con atributos cambiados sin tocar el `os` que usa pathlib."""

    def __init__(self, **overrides):
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(os, name)


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch.dict(os.environ, {"COLAB_T3_HOME": str(self.tmp)}))


class LockTests(_Base):
    def test_release_retries_when_windows_denies_the_unlink(self):
        lock = self.tmp / "x.lock"
        real_unlink = Path.unlink
        denied = []

        def unlink(path, *args, **kwargs):
            if path == lock and len(denied) < 2:
                denied.append(1)
                raise PermissionError("en uso por otro proceso")
            return real_unlink(path, *args, **kwargs)

        with mock.patch.object(Path, "unlink", unlink):
            with ct.file_lock(lock):
                pass
        self.assertEqual(len(denied), 2)
        self.assertFalse(lock.exists())

    def test_acquire_retries_while_previous_lock_is_pending_delete(self):
        calls = []

        def flaky_open(*args, **kwargs):
            if not calls:
                calls.append(1)
                raise PermissionError("borrado pendiente")
            return os.open(*args, **kwargs)

        lock = self.tmp / "y.lock"
        ct._own_starttime_key()  # cacheado antes de fingir Windows
        with mock.patch.object(ct, "os", _OsProxy(name="nt", open=flaky_open)), \
                mock.patch.object(ct, "_own_starttime_key", return_value=""):
            with ct.file_lock(lock):
                self.assertTrue(lock.exists())
        self.assertFalse(lock.exists())


class _HeldPipe:
    """Pipe que un nieto mantiene abierto: entrega una linea y se queda leyendo."""

    def __init__(self):
        self.blocked = threading.Event()
        self.release = threading.Event()
        self.closed_while_reading = False
        self._sent = False

    def fileno(self):
        raise OSError("sin descriptor")

    def read(self, _size):
        if not self._sent:
            self._sent = True
            return "HELLO\n"
        self.blocked.set()
        self.release.wait(10)
        return ""

    def close(self):
        if not self.release.is_set():
            self.closed_while_reading = True


class HeldPipeTests(_Base):
    def test_run_capture_keeps_output_and_does_not_close_a_busy_pipe(self):
        pipe = _HeldPipe()
        self.addCleanup(pipe.release.set)
        proc = SimpleNamespace(stdout=pipe, pid=4242, returncode=0,
                               wait=lambda timeout=None: 0)
        real_reader = ct._start_bounded_reader

        def reader(stream, limit):
            result, thread = real_reader(stream, limit)
            join = lambda timeout=None: pipe.blocked.wait(10)  # sin esperar 5 s
            return result, SimpleNamespace(join=join, is_alive=thread.is_alive)

        with mock.patch.object(ct.subprocess, "Popen", return_value=proc), \
                mock.patch.object(ct, "_start_bounded_reader", reader):
            res = ct.run_capture(["x"], timeout=5, env={})
        self.assertEqual(res.stdout, "HELLO\n")
        self.assertFalse(pipe.closed_while_reading)

    def test_run_stream_does_not_close_a_busy_pipe(self):
        read_fd, write_fd = os.pipe()
        os.write(write_fd, b"HELLO\n")
        raw = os.fdopen(read_fd, "rb", buffering=0)
        closes = []
        threads = []
        done = threading.Event()

        def close():
            closes.append(done.is_set())

        class ShortJoin(threading.Thread):
            def join(self, timeout=None):
                threads.append(self)
                super().join(0.2)

        proc = SimpleNamespace(stdout=SimpleNamespace(fileno=raw.fileno, close=close),
                               pid=4242, wait=lambda timeout=None: 0)
        try:
            with mock.patch.object(ct.subprocess, "Popen", return_value=proc), \
                    mock.patch.object(ct.threading, "Thread", ShortJoin):
                rc, out = ct.run_stream(["x"], env={}, echo=False)
            self.assertEqual((rc, out), (0, "HELLO\n"))
            self.assertEqual(closes, [])
        finally:
            done.set()
            os.close(write_fd)
            for thread in threads:
                threading.Thread.join(thread, 10)
            raw.close()
        self.assertEqual(closes, [True])


class MacProcessTests(_Base):
    def test_ps_starttime_does_not_depend_on_locale_or_timezone(self):
        with mock.patch.dict(os.environ, {"LANG": "es_ES.UTF-8", "TZ": "Europe/Madrid"}), \
                mock.patch.object(ct, "run_capture",
                                  return_value=SimpleNamespace(stdout="x\n")) as run:
            ct._ps_starttime(4242)
        env = run.call_args.kwargs["env"]
        self.assertEqual((env["LC_ALL"], env["TZ"]), ("C", "UTC0"))

    def test_zombie_is_not_alive_on_macos(self):
        answer = SimpleNamespace(stdout="Z+\n")
        with mock.patch.object(ct, "os", _OsProxy(name="posix", kill=lambda *a: None)), \
                mock.patch.object(ct.sys, "platform", "darwin"), \
                mock.patch.object(ct, "run_capture", return_value=answer):
            self.assertFalse(ct.pid_alive(999999999))
            answer.stdout = "S+\n"
            self.assertTrue(ct.pid_alive(999999999))


class StateAndConfigTests(_Base):
    def test_state_with_bom_is_not_quarantined(self):
        ct.state_path().write_text(json.dumps({"session": "viva"}), encoding="utf-8-sig")
        state = ct.load_state()
        self.assertEqual(state.get("session"), "viva")
        self.assertTrue(ct.state_path().is_file())

    def test_newer_state_with_bom_is_not_overwritten(self):
        ct.state_path().write_text(json.dumps({"schema_version": 99}), encoding="utf-8-sig")
        with self.assertRaises(ct.ToolError):
            ct.save_state({"session": "s"})

    def test_opencode_config_in_utf16_raises_tool_error(self):
        config = self.tmp / "opencode.json"
        config.write_text("{}", encoding="utf-16")
        with self.assertRaises(ct.ToolError):
            ct.load_opencode_doc(config)

    def test_utf16_backup_is_removed_instead_of_crashing(self):
        backup = self.tmp / "opencode.json.colab-t3.bak"
        backup.write_text('{"apiKey": "vieja"}', encoding="utf-16")
        ct._sanitize_existing_backup(backup)
        self.assertFalse(backup.exists())


class HttpBodyTests(_Base):
    def _response(self, body, length, clock):
        head = f"HTTP/1.1 200 OK\r\nContent-Length: {length}\r\n\r\n".encode()
        data = io.BytesIO(head + body)

        class Trickle(io.RawIOBase):
            def readable(self):
                return True

            def readinto(self, buf):
                clock[0] += 1.0
                chunk = data.read(1)
                buf[:len(chunk)] = chunk
                return len(chunk)

        sock = SimpleNamespace(makefile=lambda *a, **k: io.BufferedReader(Trickle()))
        resp = http.client.HTTPResponse(sock)
        resp.begin()
        return resp

    def test_trickling_body_respects_the_total_deadline(self):
        clock = [0.0]
        resp = self._response(b"a" * 500, 500, clock)
        with mock.patch.object(ct.time, "monotonic", lambda: clock[0]):
            with self.assertRaises(TimeoutError):
                ct._read_http_body(resp, clock[0] + 10)
        self.assertLess(clock[0], 200)

    def test_truncated_body_is_still_an_error(self):
        clock = [0.0]
        resp = self._response(b"abc", 10, clock)
        with mock.patch.object(ct.time, "monotonic", lambda: clock[0]):
            with self.assertRaises(http.client.IncompleteRead):
                ct._read_http_body(resp, clock[0] + 1000)


class SshAclTests(_Base):
    def test_key_path_is_not_mistaken_for_a_broad_group(self):
        key = Path("C:/proyectos/metodos/id_ed25519")
        out = f"{key} PC\\ana:(F)\n\n1 archivos procesados"
        with mock.patch.object(ct, "os", _OsProxy(name="nt")), \
                mock.patch.object(ct, "run_capture",
                                  return_value=SimpleNamespace(returncode=0, stdout=out)) as run:
            self.assertTrue(ct._ssh_key_acl_ok(key))
            run.return_value.stdout = f"{key} Todos:(R)"
            self.assertFalse(ct._ssh_key_acl_ok(key))


if __name__ == "__main__":
    unittest.main()
