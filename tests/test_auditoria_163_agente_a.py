"""Pruebas hermeticas de la auditoria 1.6.3 del agente remoto (parte A)."""

import hashlib
import importlib.util
import json
import os
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def load_agent():
    spec = importlib.util.spec_from_file_location(
        "remote_agent_audit63_a", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeSocket:
    def __init__(self, timeout=None):
        self.timeout = timeout

    def settimeout(self, value):
        self.timeout = value


class _SlowResponse:
    """Simula una respuesta HTTP que entrega un byte cada `delay` segundos.

    `read` imita a BufferedReader (varios recv dentro de una sola llamada);
    `read1` hace un solo recv, como corresponde a una lectura acotada por
    plazo. El reloj es simulado para no depender de esperas reales.
    """

    def __init__(self, payload, clock, delay, initial_timeout=None):
        self._data = list(payload)
        self._clock = clock
        self._delay = delay
        self.fp = types.SimpleNamespace(
            raw=types.SimpleNamespace(_sock=_FakeSocket(initial_timeout)))

    def _recv(self):
        if not self._data:
            return b""
        timeout = self.fp.raw._sock.timeout
        if timeout is not None and self._delay > timeout:
            self._clock[0] += timeout
            raise TimeoutError("socket timeout")
        self._clock[0] += self._delay
        return bytes([self._data.pop(0)])

    def read1(self, _size):
        return self._recv()

    def read(self, size):
        out = bytearray()
        while self._data and len(out) < size:
            out += self._recv()
        return bytes(out)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _fake_time(clock):
    return types.SimpleNamespace(monotonic=lambda: clock[0])


class LockActiveTokenRaceTests(unittest.TestCase):
    def test_lock_is_visible_as_active_before_its_file_is_exposed(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        lock = tmp / "agent.lock"
        real_os = agent.os
        paused = threading.Event()
        resume = threading.Event()
        owner_ident = []
        errors = []

        class OsProxy:
            def __getattr__(self, name):
                return getattr(real_os, name)

            def close(self, fd):
                real_os.close(fd)
                if owner_ident and threading.get_ident() == owner_ident[0] \
                        and not paused.is_set():
                    paused.set()
                    resume.wait(3)

        def owner():
            owner_ident.append(threading.get_ident())
            try:
                with agent.file_lock(lock, timeout=3):
                    pass
            except BaseException as exc:  # pragma: no cover - detalle de fallo
                errors.append(exc)

        with mock.patch.object(agent, "os", OsProxy()):
            thread = threading.Thread(target=owner)
            thread.start()
            try:
                self.assertTrue(paused.wait(2))
                self.assertTrue(lock.exists())
                # Un breaker concurrente no debe confundir el lock recien
                # creado con un lock caducado de esta misma ejecucion.
                self.assertFalse(agent._lock_is_stale(lock))
                self.assertFalse(agent._try_break_stale_lock(lock))
                self.assertTrue(lock.exists())
            finally:
                resume.set()
                thread.join(3)
        self.assertEqual(errors, [])
        self.assertFalse(lock.exists())
        with agent._ACTIVE_LOCK_GUARD:
            self.assertEqual(agent._ACTIVE_LOCK_TOKENS, set())


class HttpBodyDeadlineTests(unittest.TestCase):
    def test_read_bounded_checks_deadline_between_single_recv_reads(self):
        agent = load_agent()
        clock = [0.0]
        response = _SlowResponse(b"12345678", clock, delay=0.2)
        with mock.patch.object(agent, "time", _fake_time(clock)):
            with self.assertRaisesRegex(TimeoutError, "tiempo total agotado"):
                agent._read_bounded(response, 0.3)
        self.assertLessEqual(clock[0], 0.3 + 1e-9)

    def test_read_bounded_keeps_normal_responses(self):
        agent = load_agent()
        clock = [0.0]
        response = _SlowResponse(b"hola", clock, delay=0.01)
        with mock.patch.object(agent, "time", _fake_time(clock)):
            self.assertEqual(agent._read_bounded(response, 1.0), "hola")

    def test_hf_sibling_expected_body_obeys_deadline(self):
        agent = load_agent()
        digest = "a" * 64
        payload = json.dumps({
            "siblings": [{
                "rfilename": "m.gguf",
                "size": 2 * 1024 * 1024,
                "lfs": {"sha256": digest},
            }],
        }).encode("utf-8")
        clock = [0.0]
        response = _SlowResponse(payload, clock, delay=10.0, initial_timeout=15.0)

        def fake_open(_opener, _req, deadline, max_timeout=None):
            return response

        with mock.patch.object(agent, "time", _fake_time(clock)), \
                mock.patch.object(agent.urllib.request, "build_opener",
                                  return_value=object()), \
                mock.patch.object(agent, "_open_with_deadline", side_effect=fake_open), \
                mock.patch.object(agent, "_hf_download_token", return_value=""), \
                mock.patch.dict(os.environ, {"BRIDGE_OFFLINE": ""}):
            self.assertEqual(agent._hf_sibling_expected("org/model", "m.gguf"),
                             (None, ""))
        self.assertLessEqual(clock[0], 15.0 + 1e-9)


class TerminatePidRaceTests(unittest.TestCase):
    def test_pid_that_exits_during_identity_check_is_stopped(self):
        agent = load_agent()
        alive = iter([True, False])
        with mock.patch.object(agent, "pid_alive",
                               side_effect=lambda *_: next(alive, False)), \
                mock.patch.object(agent, "pid_matches", return_value=False), \
                mock.patch.object(agent, "port_in_use", return_value=False):
            result = agent.terminate_pid(
                123, "server", {"starttime": "1"}, ("llama-server",))
        self.assertEqual(result, agent.TERMINATE_STOPPED)

    def test_pid_that_exits_with_busy_port_is_failed(self):
        agent = load_agent()
        alive = iter([True, False])
        with mock.patch.object(agent, "pid_alive",
                               side_effect=lambda *_: next(alive, False)), \
                mock.patch.object(agent, "pid_matches", return_value=False), \
                mock.patch.object(agent, "port_in_use", return_value=True):
            result = agent.terminate_pid(
                123, "server", {"starttime": "1"}, ("llama-server",), port=8090)
        self.assertEqual(result, agent.TERMINATE_FAILED)

    def test_live_identity_mismatch_is_not_ours(self):
        agent = load_agent()
        with mock.patch.object(agent, "pid_alive", return_value=True), \
                mock.patch.object(agent, "pid_matches", return_value=False), \
                mock.patch.object(agent, "_signal_pid") as signal:
            result = agent.terminate_pid(
                123, "server", {"starttime": "1"}, ("llama-server",))
        self.assertEqual(result, agent.TERMINATE_NOT_OURS)
        signal.assert_not_called()


class DriveCacheHubOrderTests(unittest.TestCase):
    def test_valid_drive_gguf_is_reused_without_installing_hf_hub(self):
        agent = load_agent()
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        agent.MODELS = tmp / "models"
        folder = agent.MODELS / "org/model"
        folder.mkdir(parents=True)
        cached = folder / "model.gguf"
        payload = b"GGUF" + b"\0" * (1024 * 1024 + 100)
        cached.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        with mock.patch.object(agent, "_models_in_drive", return_value=True), \
                mock.patch.object(agent, "ensure_hf_hub",
                                  side_effect=AssertionError("no debe instalar hub")):
            path = agent.ensure_model("org/model", "model.gguf",
                                      len(payload), digest)
        self.assertEqual(path, cached)


class HfTokenFileTests(unittest.TestCase):
    def _write(self, tmp, data, binary=False):
        path = Path(tmp) / "token"
        if binary:
            path.write_bytes(data)
        else:
            path.write_text(data, encoding="utf-8")
        if os.name != "nt":
            path.chmod(0o600)
        return path

    def test_empty_token_file_is_rejected_and_removed(self):
        agent = load_agent()
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        token = self._write(tmp, " \n")
        with mock.patch.dict(os.environ, {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""}):
            with self.assertRaisesRegex(RuntimeError, "Token de Hugging Face no valido"):
                agent._consume_hf_token_file(token)
        self.assertFalse(token.exists())

    def test_invalid_utf8_token_file_is_rejected_and_removed(self):
        agent = load_agent()
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        token = self._write(tmp, b"\xff\xfe", binary=True)
        with self.assertRaisesRegex(RuntimeError, "No se pudo leer"):
            agent._consume_hf_token_file(token)
        self.assertFalse(token.exists())


if __name__ == "__main__":
    unittest.main()
