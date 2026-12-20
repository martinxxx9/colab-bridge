"""Pruebas offline de la parte 4 de la auditoria 1.5.5 (estimaciones, cotas y limpieza)."""
import importlib.util
import unittest
from pathlib import Path
from unittest import mock

import colab_t3 as cli
import models

ROOT = Path(__file__).resolve().parent.parent


def load_agent():
    spec = importlib.util.spec_from_file_location(
        "remote_agent_p4", ROOT / "remote" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EstimatesAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = load_agent()

    def test_unknown_cli_kv_uses_conservative_512_and_marks_unknown(self):
        args = cli.build_parser().parse_args([
            "up", "--repo", "org/desconocido-GGUF", "--model-file", "x-Q4_K_M.gguf",
            "--size-gib", "30", "--no-mmproj"])
        opts = cli.resolve_up_options(args, {})
        self.assertEqual(opts["kv_kib"], models.UNKNOWN_KV_KIB)
        self.assertFalse(opts["kv_known"])
        state = cli._provisional_state(opts, {})
        self.assertFalse(state["kv_known"])
        # Un --kv-kib invalido tampoco se convierte en 128 "conocido".
        bad = cli.build_parser().parse_args([
            "up", "--repo", "org/desconocido-GGUF", "--model-file", "x-Q4_K_M.gguf",
            "--size-gib", "30", "--kv-kib", "0", "--no-mmproj"])
        bad_opts = cli.resolve_up_options(bad, {})
        self.assertEqual(bad_opts["kv_kib"], models.UNKNOWN_KV_KIB)
        self.assertFalse(bad_opts["kv_known"])

    def test_remote_unknown_kv_is_never_below_512(self):
        self.assertEqual(self.agent._known_kv_kib({"kv_kib": 128, "kv_known": False}), 512)
        self.assertEqual(self.agent._known_kv_kib({"kv_kib": 0}), 512)
        self.assertEqual(self.agent._known_kv_kib({"kv_kib": 128}), 128)

    def test_compatibility_and_context_share_092_budget(self):
        # Cabe al 100 % de 20 GiB, pero no con el presupuesto real 0.92.
        tight = models.Model("T", "org/t.gguf", "t.gguf", "General", 16.0, 64, 131072)
        self.assertGreater(tight.memory(4096), 20 * models.MEMORY_UTILIZATION)
        self.assertLess(tight.memory(4096), 20)
        state, reason = tight.compatibility("NVIDIA A100", 20, "8.0", context=4096)
        self.assertEqual((state, reason), ("incompatible", "vram"))
        self.assertEqual(tight.context(20), 0)
        # Si compatibility dice compatible, context() ofrece al menos 4096.
        roomy = models.Model("R", "org/r.gguf", "r.gguf", "General", 10.0, 64, 131072)
        state, _ = roomy.compatibility("NVIDIA A100", 20, "8.0", context=4096)
        self.assertEqual(state, "compatible")
        self.assertGreaterEqual(roomy.context(20), 4096)

    def test_models_compatibility_vision_uses_092_budget(self):
        vision = models.Model("V", "org/v.gguf", "v.gguf", "General", 15.0, 64,
                              131072, "mmproj.gguf", projection_gib=2.0)
        self.assertGreater(vision.memory(4096, True), 20 * models.MEMORY_UTILIZATION)
        state, reason = vision.compatibility("NVIDIA A100", 20, "8.0",
                                             context=4096, vision=True)
        self.assertIn(state, ("limited", "incompatible"))
        self.assertNotEqual((state, reason), ("compatible", ""))


if __name__ == "__main__":
    unittest.main()
