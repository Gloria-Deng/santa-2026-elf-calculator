"""Unit tests for the Santa 2026 Elf Calculator register VM verifier."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from santa_io import replay


class SantaVMTests(unittest.TestCase):
    def test_valid_program_passes(self):
        # Compute 10 and 20 from starts [2, 3, 5] within 48 registers
        prog = [
            ["*", 0, 2, 3],  # r3 = 2 * 5 = 10
            ["+", 3, 3, 4],  # r4 = 10 + 10 = 20
        ]
        ok, msg = replay([2, 3, 5], [10, 20], 1000, prog, registers=48)
        self.assertTrue(ok, msg)

    def test_rejects_non_exact_division(self):
        prog = [["/", 2, 0, 3]]  # 5 / 2 invalid
        ok, _ = replay([2, 5], [2], 1000, prog, registers=8)
        self.assertFalse(ok)

    def test_rejects_limit_overflow(self):
        prog = [["*", 0, 0, 1]]
        ok, _ = replay([100], [10000], 999, prog, registers=4)
        self.assertFalse(ok)

    def test_target_remains_satisfied_after_register_reuse(self):
        prog = [["+", 0, 1, 2], ["+", 0, 0, 2]]
        ok, msg = replay([2, 3], [5], 1000, prog, registers=4)
        self.assertTrue(ok, msg)


if __name__ == "__main__":
    unittest.main()
