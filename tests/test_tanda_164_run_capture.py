"""Tanda 1.6.4: cancelar durante `run_capture` no deja hijos huerfanos."""

import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import colab_t3 as ct


class _Proc:
    """Popen falso: cada `wait` consume un resultado (codigo o excepcion)."""

    def __init__(self, *waits):
        self.pid = 4242
        self.stdout = io.BytesIO()
        self.returncode = None
        self.waits = list(waits)
        self.wait_timeouts = []

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        result = self.waits.pop(0)
        if isinstance(result, BaseException):
            raise result
        self.returncode = result
        return result


class MockedCancelTests(unittest.TestCase):
    def setUp(self):
        self.kill = self.enterContext(mock.patch.object(ct, "kill_process_tree"))

    def run_capture(self, proc, **kwargs):
        with mock.patch.object(ct.subprocess, "Popen", return_value=proc):
            return ct.run_capture(["x"], env={}, **kwargs)

    def test_interrupt_while_waiting_kills_tree_and_reraises(self):
        error = KeyboardInterrupt()
        proc = _Proc(error, -9)
        with self.assertRaises(KeyboardInterrupt) as raised:
            self.run_capture(proc, timeout=60)
        self.assertIs(raised.exception, error)
        self.kill.assert_called_once_with(4242)
        self.assertEqual(proc.wait_timeouts, [60, 10])

    def test_failure_starting_the_reader_kills_tree(self):
        proc = _Proc(-9)
        with mock.patch.object(ct, "_start_bounded_reader",
                               side_effect=RuntimeError("sin hilos")), \
                self.assertRaisesRegex(RuntimeError, "sin hilos"):
            self.run_capture(proc)
        self.kill.assert_called_once_with(4242)
        self.assertEqual(proc.wait_timeouts, [10])

    def test_interrupt_in_reader_join_does_not_kill_a_reaped_pid(self):
        reader = mock.Mock()
        reader.join.side_effect = KeyboardInterrupt
        with mock.patch.object(ct, "_start_bounded_reader",
                               return_value=(lambda: "", reader)), \
                self.assertRaises(KeyboardInterrupt):
            self.run_capture(_Proc(0))
        self.kill.assert_not_called()

    def test_interrupt_during_timeout_cleanup_kills_again(self):
        self.kill.side_effect = [KeyboardInterrupt(), True]
        proc = _Proc(subprocess.TimeoutExpired("x", 1), -9)
        with self.assertRaises(KeyboardInterrupt):
            self.run_capture(proc, timeout=1)
        self.assertEqual(self.kill.call_count, 2)

    def test_cleanup_failure_keeps_the_original_exception(self):
        self.kill.side_effect = OSError("taskkill")
        with self.assertRaises(KeyboardInterrupt):
            self.run_capture(_Proc(KeyboardInterrupt()))

    def test_timeout_kills_once_even_if_the_child_is_not_reaped(self):
        proc = _Proc(subprocess.TimeoutExpired("x", 1),
                     subprocess.TimeoutExpired("x", 10))
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_capture(proc, timeout=1)
        self.kill.assert_called_once_with(4242)

    def test_normal_exit_does_not_kill(self):
        res = self.run_capture(_Proc(3), timeout=5)
        self.assertEqual((res.returncode, res.stdout), (3, ""))
        self.kill.assert_not_called()


class TokenUploadCancelTests(unittest.TestCase):
    def test_upload_is_killed_before_the_remote_cleanup(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.dict(os.environ, {"COLAB_T3_HOME": tmp}))
        order = []
        proc = _Proc(KeyboardInterrupt(), -9)
        with mock.patch.object(ct.subprocess, "Popen", return_value=proc), \
                mock.patch.object(ct, "colab_command", return_value=["colab"]), \
                mock.patch.object(ct, "colab_env", return_value={}), \
                mock.patch.object(ct, "kill_process_tree",
                                  side_effect=lambda pid: order.append("kill")), \
                mock.patch.object(ct, "_cleanup_remote_hf_token",
                                  side_effect=lambda *a: order.append("cleanup") or True), \
                self.assertRaises(KeyboardInterrupt):
            ct._upload_hf_token(Path("colab"), "s", "hf_falso")
        self.assertEqual(order, ["kill", "cleanup"])


class RealProcessCancelTests(unittest.TestCase):
    def test_interrupt_kills_child_and_grandchild(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pids_file = tmp / "pids.txt"
        parent_code = (
            "import os, pathlib, subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"path = pathlib.Path({str(pids_file)!r})\n"
            "part = path.with_suffix('.part')\n"
            "part.write_text(f'{os.getpid()} {child.pid}')\n"
            "os.replace(part, path)\n"
            "time.sleep(60)\n")
        cmd = [sys.executable, "-c", parent_code]
        error = KeyboardInterrupt()
        started = []
        pids = []

        def leftovers():
            for pid in pids:
                if ct.pid_alive(pid):
                    ct.kill_process_tree(pid)
            for proc in started:
                proc.wait(timeout=10)

        class Interrupted(subprocess.Popen):
            """Ctrl+C en la primera espera del padre, con el nieto ya lanzado."""

            def wait(self, timeout=None):
                # taskkill/ps tambien pasan por aqui: solo se interrumpe el padre.
                if self.args != cmd or self in started:
                    return super().wait(timeout=timeout)
                started.append(self)
                pids.append(self.pid)
                deadline = time.monotonic() + 30
                while not pids_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                pids.extend(int(p) for p in pids_file.read_text().split())
                raise error

        self.addCleanup(leftovers)
        with mock.patch.object(ct.subprocess, "Popen", Interrupted), \
                self.assertRaises(KeyboardInterrupt) as raised:
            ct.run_capture(cmd, timeout=60, env=dict(os.environ))
        self.assertIs(raised.exception, error)
        deadline = time.monotonic() + 10
        while any(ct.pid_alive(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertEqual([pid for pid in pids if ct.pid_alive(pid)], [])
        self.assertIsNotNone(started[0].returncode)  # y el hijo directo, recogido


if __name__ == "__main__":
    unittest.main()
