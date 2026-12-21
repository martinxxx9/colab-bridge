import os
import re
import unittest
from unittest import mock

import colab_t3 as ct
import studio


ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{7}Z$")


@unittest.skipUnless(os.name == "nt", "Windows-only Win32 ctypes process tests")
class Win32ProcessTests(unittest.TestCase):
    def test_current_pid_alive_without_subprocess(self):
        real_run_capture = ct._ORIG_RUN_CAPTURE
        self.assertIs(ct.run_capture, real_run_capture)
        with mock.patch("subprocess.run", side_effect=AssertionError("must not spawn subprocess")):
            self.assertTrue(ct._win32_pid_alive(os.getpid()))
            self.assertTrue(ct.pid_alive(os.getpid()))

    def test_invalid_and_dead_pids_false_without_subprocess(self):
        dead_pid = 2_147_483_000
        with mock.patch("subprocess.run", side_effect=AssertionError("must not spawn subprocess")):
            for pid in (0, -1, "abc", None, dead_pid):
                self.assertFalse(ct._win32_pid_alive(pid))
                self.assertFalse(ct.pid_alive(pid))

    def test_process_starttime_iso_and_consistent(self):
        with mock.patch("subprocess.run", side_effect=AssertionError("must not spawn subprocess")):
            s1 = ct._process_starttime(os.getpid())
            s2 = ct._process_starttime(os.getpid())
        self.assertIsNotNone(s1)
        self.assertRegex(s1, ISO_UTC_RE)
        self.assertEqual(s1, s2)
        key = ct._starttime_key(s1)
        self.assertTrue(ct.pid_alive(os.getpid(), key))
        self.assertFalse(ct.pid_alive(os.getpid(), key + "x"))

    def test_dead_pid_skips_powershell_in_process_info(self):
        dead_pid = 2_147_483_000
        with mock.patch("subprocess.run", side_effect=AssertionError("must not spawn powershell")):
            self.assertIsNone(ct._windows_process_info(dead_pid))
            self.assertIsNone(studio._process_info(dead_pid))

    def test_mocked_run_capture_fallback_preserved(self):
        fake = mock.Mock(stdout='"4242","python.exe"\n')
        with mock.patch.object(ct, "run_capture", return_value=fake) as m:
            self.assertTrue(ct.pid_alive(4242))
            self.assertTrue(m.called)
        with mock.patch.object(ct, "run_capture", return_value=mock.Mock(stdout="")):
            self.assertFalse(ct.pid_alive(4242))


if __name__ == "__main__":
    unittest.main()
