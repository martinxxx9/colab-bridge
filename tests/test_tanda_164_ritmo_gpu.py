"""Ritmo de `colab new`: pausas entre peticiones, HTTP 429 y reintento estandar."""

import re
import unittest
from pathlib import Path
from unittest import mock

import colab_t3 as ct

CAPACITY = (1, "[colab] Backend returned HTTP 503 while allocating A100.")
QUOTA = (1, "[colab] Backend rejected accelerator 'A100'.")
LIMIT = (1, "[colab] Allocation refused (precondition failed). This can mean "
            "too many active sessions, or a temporary usage or capacity limit.")
RATE = (1, "HTTP 429")
# Salida real de google-colab-cli 0.8.1: sin codigo HTTP y con saltos de linea.
RATE_TRACEBACK = (1, "|   131     except TooManyAssignmentsError:   |\n"
                     "|   135     except requests.exceptions.ReadTimeout:   |\n"
                     "ColabRequestError: Failed to issue request POST \n"
                     "https://colab.example/tun/m/assign?accelerator=A100&shape=hm: Too Many\nRequests\n")
OK = (0, "ok")
REQUEST_SECONDS = 5.0


class GrabPacingTests(unittest.TestCase):
    def grab(self, results, gpus="A100", every=60, max_wait="12h", high_mem=False, sessions=None):
        """Ejecuta portable_grab con reloj simulado; `requests` guarda (gpu, high_mem, inicio)."""
        self.clock = 1000.0
        self.requests = []
        self.sleeps = []
        self.lines = []
        pending = list(results)

        def run(cmd, timeout=None, **_kw):
            self.requests.append((cmd[cmd.index("--gpu") + 1], "--high-mem" in cmd, self.clock))
            self.assertGreater(timeout, 0)
            self.clock += REQUEST_SECONDS
            return pending.pop(0)

        def sleep(seconds):
            self.sleeps.append(seconds)
            self.clock += seconds

        self.sessions = mock.Mock(return_value=sessions or {})
        with mock.patch.object(ct, "colab_exe", return_value=Path("colab.exe")), \
                mock.patch.object(ct, "colab_command", side_effect=lambda exe, *a: [str(exe), *a]), \
                mock.patch.object(ct, "colab_env", return_value={}), \
                mock.patch.object(ct, "get_sessions", self.sessions), \
                mock.patch.object(ct, "emit", side_effect=self.lines.append), \
                mock.patch.object(ct, "run_stream", side_effect=run), \
                mock.patch.object(ct.secrets, "randbelow", return_value=0), \
                mock.patch.object(ct.time, "monotonic", side_effect=lambda: self.clock), \
                mock.patch.object(ct.time, "sleep", side_effect=sleep):
            try:
                return ct.portable_grab("s", gpus, every, max_wait, high_mem)
            finally:
                self.shapes = [request[:2] for request in self.requests]
                self.assertEqual(pending, [])

    # --- Clasificacion -----------------------------------------------------

    def test_429_is_its_own_kind(self):
        for text in ("HTTP 429", "429 Client Error: Too Many Requests for url", "Too Many Requests",
                     "too many 429 error responses", RATE_TRACEBACK[1]):
            with self.subTest(text=text):
                self.assertEqual(ct._gpu_failure_kind(text), "rate")
                self.assertEqual(ct._gpu_failure_detail(text), "HTTP 429")

    def test_session_limit_is_not_a_429(self):
        for text in (LIMIT[1], "HTTP 412 Too Many Requests", "too many active sessions"):
            with self.subTest(text=text):
                self.assertEqual(ct._gpu_failure_kind(text), "limit")
                self.assertEqual(ct._gpu_failure_detail(text), "HTTP 412")

    # --- HTTP 429 ----------------------------------------------------------

    def test_429_ends_round_without_standard_retry_or_other_gpus(self):
        for rate in (RATE, RATE_TRACEBACK):
            with self.subTest(rate=rate):
                self.assertEqual(self.grab([rate, OK], "A100,H100,G4", high_mem=True), "A100")
                self.assertEqual(self.shapes, [("A100", True), ("A100", True)])
                self.assertEqual(self.sleeps, [240])
                self.sessions.assert_not_called()

    def test_429_on_standard_retry_also_ends_round(self):
        self.assertEqual(self.grab([CAPACITY, RATE, OK], "A100,H100", high_mem=True), "A100")
        self.assertEqual(self.shapes, [("A100", True), ("A100", False), ("A100", True)])
        self.assertEqual(self.sleeps, [ct.GRAB_REQUEST_SPACING, 240])

    def test_429_wait_grows_is_bounded_and_resets(self):
        self.grab([RATE] * 5 + [CAPACITY, RATE, OK])
        self.assertEqual(self.sleeps, [240, 480, 720, 720, 720, 120, 240])

    def test_429_wait_exceeds_normal_backoff_with_large_every(self):
        self.grab([CAPACITY, RATE, OK], every=600)
        self.assertEqual(self.sleeps, [600, 1200])

    def test_429_wait_respects_deadline_and_keeps_countdown_event(self):
        with self.assertRaisesRegex(ct.ToolError, "agotado"):
            self.grab([RATE], "A100,H100", max_wait="100s")
        self.assertEqual(self.sleeps, [95])
        self.assertIn("GPU_TIMEOUT=95.00", self.lines[-1])
        self.grab([RATE, OK])
        self.assertTrue(any(re.search(r"GPU_RETRY=240\.00$", line) for line in self.lines))

    # --- Pausa entre peticiones --------------------------------------------

    def test_requests_in_a_round_are_spaced(self):
        self.assertEqual(self.grab([CAPACITY, CAPACITY, LIMIT, OK], "A100,H100,G4", high_mem=True), "G4")
        self.assertEqual(self.shapes, [("A100", True), ("A100", False), ("H100", False), ("G4", False)])
        starts = [request[2] for request in self.requests]
        self.assertEqual(starts[0], 1000.0)
        gaps = [b - a - REQUEST_SECONDS for a, b in zip(starts, starts[1:])]
        self.assertEqual(gaps, [ct.GRAB_REQUEST_SPACING] * 3)

    def test_no_spacing_after_last_request_of_the_round(self):
        self.grab([CAPACITY, CAPACITY, OK], "A100,H100")
        self.assertEqual(self.sleeps, [ct.GRAB_REQUEST_SPACING, 60])

    def test_spacing_that_does_not_fit_sends_no_more_requests(self):
        for high_mem in (False, True):
            with self.subTest(high_mem=high_mem):
                with self.assertRaisesRegex(ct.ToolError, "agotado"):
                    self.grab([CAPACITY], "A100,H100", max_wait="20s", high_mem=high_mem)
                self.assertEqual(self.clock, 1020.0)

    def test_high_mem_400_without_time_for_standard_does_not_blame_quota(self):
        with self.assertRaisesRegex(ct.ToolError, "agotado"):
            self.grab([QUOTA], max_wait="20s", high_mem=True)
        self.assertEqual(self.clock, 1020.0)

    # --- Reintento estandar ------------------------------------------------

    def test_standard_retry_runs_once_per_gpu_and_search(self):
        self.grab([CAPACITY] * 6 + [OK], "A100,T4", high_mem=True)
        self.assertEqual(self.shapes, [
            ("A100", True), ("A100", False), ("T4", True), ("T4", False),
            ("A100", True), ("T4", True), ("A100", True)])

    def test_high_mem_400_keeps_standard_shape_in_later_rounds(self):
        self.grab([QUOTA, CAPACITY, CAPACITY, OK], high_mem=True)
        self.assertEqual(self.shapes, [("A100", True)] + [("A100", False)] * 3)

    def test_high_mem_400_after_spent_retry_still_uses_standard(self):
        self.grab([CAPACITY, CAPACITY, QUOTA, CAPACITY, OK], high_mem=True)
        self.assertEqual(self.shapes, [
            ("A100", True), ("A100", False), ("A100", True), ("A100", False), ("A100", False)])

    # --- Lo que no cambia ---------------------------------------------------

    def test_ambiguous_failure_checks_sessions_before_next_gpu(self):
        timeout = (1, "Allocation request for A100 timed out.")
        self.assertEqual(self.grab([timeout, OK], "A100,H100", high_mem=True), "H100")
        self.sessions.assert_called_once()
        self.assertEqual(self.grab([timeout], "A100,H100", sessions={"s": {}}), "A100")

    def test_standard_400_still_discards_the_gpu(self):
        with self.assertRaisesRegex(ct.ToolError, "Ninguna GPU"):
            self.grab([QUOTA, QUOTA], high_mem=True)

    def test_auth_still_fails_fast(self):
        with self.assertRaisesRegex(ct.ToolError, "login"):
            self.grab([(1, "HTTP 401")], "A100,H100", high_mem=True)
        self.assertEqual(self.sleeps, [])


if __name__ == "__main__":
    unittest.main()
