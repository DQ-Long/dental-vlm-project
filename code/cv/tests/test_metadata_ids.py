"""perturb_id 唯一性与参数补零的回归测试。"""
from __future__ import annotations
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "cv"))

from utils.metadata import make_perturb_id  # noqa: E402


class PerturbIdTest(unittest.TestCase):
    def test_same_image_different_lesions_are_unique(self):
        a = make_perturb_id("img01", "L1", "translate", 10)
        b = make_perturb_id("img01", "L2", "translate", 10)
        self.assertNotEqual(a, b)

    def test_param_is_zero_padded(self):
        self.assertEqual(make_perturb_id("img01", "L1", "translate", 5), "img01_L1_translate_05")
        self.assertEqual(make_perturb_id("img01", "L1", "scale", 110), "img01_L1_scale_110")


if __name__ == "__main__":
    unittest.main(verbosity=2)
