"""fdi_localization.py 的单元测试（标准库 unittest，不依赖 pytest）。

覆盖：侧别过滤、guard band、同 FDI 保留最高置信度、mirror 合成对侧、IoU/margin 阈值、
确定性平局规则、以及 guarded 输出满足 JSON 接口 v1 的 schema。
运行：python code/cv/tests/test_fdi_localization.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "cv"))

from utils import schema as S  # noqa: E402
from utils.fdi_localization import localize, select_teeth  # noqa: E402
from utils.types import Lesion, Tooth  # noqa: E402

WIDTH = 1000


def T(tid, x1, y1, x2, y2, conf=0.9):
    return Tooth(tid, (x1, y1, x2, y2), conf)


def L(lid, x1, y1, x2, y2, cat="periapical_radiolucency"):
    return Lesion(lid, cat, (x1, y1, x2, y2), 0.9)


class SelectTeethTest(unittest.TestCase):
    def test_guarded_keeps_correct_side_and_drops_mismatch(self):
        teeth = [T("36", 600, 0, 700, 100), T("46", 600, 0, 700, 100)]
        kept = select_teeth(teeth, WIDTH, "guarded")
        self.assertEqual([t.tooth_id for t in kept], ["36"])

    def test_guard_band_drops_midline_boxes(self):
        teeth = [T("36", 480, 0, 520, 100), T("37", 600, 0, 700, 100)]
        kept = select_teeth(teeth, WIDTH, "guarded")
        self.assertEqual([t.tooth_id for t in kept], ["37"])

    def test_mirror_synthesizes_contralateral(self):
        # 画面左侧（患者右侧）出现 36（象限3，属对侧标注错误）→ mirror 改为 46
        teeth = [T("36", 100, 0, 200, 100)]
        kept = select_teeth(teeth, WIDTH, "mirror")
        self.assertEqual([t.tooth_id for t in kept], ["46"])

    def test_keep_highest_confidence_per_fdi(self):
        teeth = [T("36", 600, 0, 700, 100, 0.3), T("36", 610, 0, 710, 100, 0.9)]
        kept = select_teeth(teeth, WIDTH, "guarded")
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(kept[0].confidence, 0.9)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            select_teeth([], 0, "guarded")
        with self.assertRaises(ValueError):
            select_teeth([], 1000, "nope")


class LocalizeTest(unittest.TestCase):
    def test_assign_when_iou_and_margin_ok(self):
        teeth = [T("36", 600, 0, 700, 100)]
        les = [L("L1", 610, 10, 690, 90)]
        out_teeth, diags = localize(les, teeth, WIDTH, "guarded", {})
        self.assertEqual(les[0].tooth_id, "36")
        self.assertEqual(les[0].pairing_status, "assigned")
        # 单候选 margin = 自身 IoU
        self.assertGreater(les[0].score_margin, 0.10)
        self.assertEqual(diags[0]["pairing_status"], "assigned")
        self.assertEqual([t.tooth_id for t in out_teeth], ["36"])

    def test_uncertain_when_margin_small(self):
        # 两个同侧相邻牙框与病灶框 IoU 相同 -> margin=0 -> uncertain
        teeth = [T("36", 600, 0, 700, 100), T("37", 600, 0, 700, 100)]
        les = [L("L1", 600, 0, 700, 100)]
        localize(les, teeth, WIDTH, "guarded", {})
        self.assertIsNone(les[0].tooth_id)
        self.assertEqual(les[0].pairing_status, "uncertain")

    def test_guarded_thresholds_are_configurable(self):
        teeth = [T("36", 600, 0, 700, 100)]
        les = [L("L1", 610, 10, 690, 90)]
        localize(les, teeth, WIDTH, "guarded", {"guarded_min_iou": .70})
        self.assertEqual(les[0].pairing_status, "uncertain")
        localize(les, teeth, WIDTH, "guarded", {"guarded_min_iou": .50, "guarded_min_margin": .10})
        self.assertEqual(les[0].pairing_status, "assigned")

    def test_uncertain_when_best_iou_low(self):
        teeth = [T("36", 600, 0, 700, 100)]
        les = [L("L1", 750, 0, 850, 100)]
        localize(les, teeth, WIDTH, "guarded", {})
        self.assertIsNone(les[0].tooth_id)
        self.assertEqual(les[0].pairing_status, "uncertain")

    def test_deterministic_no_candidates(self):
        les = [L("L1", 0, 0, 10, 10)]
        localize(les, [], WIDTH, "guarded", {})
        self.assertEqual(les[0].pairing_status, "uncertain")
        self.assertIsNone(les[0].distance_px)

    def test_guarded_output_passes_v1_schema(self):
        teeth = [T("36", 600, 0, 700, 100), T("37", 750, 0, 850, 100)]
        les = [L("L1", 610, 10, 690, 90)]
        out_teeth, _ = localize(les, teeth, WIDTH, "guarded", {})
        obj = S.build_detection(
            image_id="synthetic",
            image_path="none.png",
            width=WIDTH,
            height=500,
            teeth=[t.as_json() for t in out_teeth],
            lesions=[l.as_json() for l in les],
            detector={"backend": "yolo", "weights": "w.pt", "imgsz": 1024, "conf": 0.25, "iou": 0.7},
            timing={"preprocess": 0, "inference": 0, "postprocess": 0, "total": 0},
        )
        self.assertEqual(S.validate_detection(obj), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
