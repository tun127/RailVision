"""验证 1.2 版融合、导出及交付材料的关键数字。"""

import json
from pathlib import Path
import unittest
import numpy as np

from consensus import fuse, Consensus
from detector import Detector
from evaluation import metrics
from review_sheet import printable
from store import decode


class TestConsensus(unittest.TestCase):
    def test_vote_once(self):
        box = [0, 0.5, 0.5, 0.2, 0.2, 0.8]
        second = [1, 0.5, 0.5, 0.2, 0.2, 0.6]
        result = fuse([[box, box], [second], [], [box]])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][0], 0)
        self.assertAlmostEqual(result[0][-1], 0.4)
        self.assertEqual(fuse([[], [], [], []]), [])

    def test_sheet(self):
        row = dict(
            state="已确认",
            pred=[],
            boxes=[],
            id=2,
            rev=1,
            source="<a>.jpg",
            run=dict(model="<test>", size=416, conf=0.3, iou=0.5),
            info={"sha": "abc"},
            blocked=False,
        )
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        s = printable(row, ["squat"], img).decode("utf-8")
        self.assertIn("已确认无目标", s)
        self.assertIn("&lt;test&gt;", s)
        self.assertNotIn("<test>", s)
        row["state"] = "待复核"
        with self.assertRaises(ValueError):
            printable(row, ["squat"], img)

    def test_evidence(self):
        root = Path("experiment")
        refined = json.loads((root / "refined/report.json").read_text())
        dual = json.loads((root / "strong/both.json").read_text())
        strong = json.loads((root / "strong/report.json").read_text())
        for report in (strong, dual):
            self.assertEqual(
                [(i["name"], i["gt"]) for i in report["cases"]],
                [(i["name"], i["gt"]) for i in refined["cases"]],
            )
        for report, conf, counts in [
            (refined, 0.25, (39, 47, 57)),
            (strong, 0.25, (48, 60, 48)),
            (dual, 0.3, (39, 27, 57)),
            (dual, 0.2, (52, 48, 44)),
        ]:
            stats, _, _ = metrics(report, conf)
            self.assertEqual(tuple(stats[k] for k in ("TP", "FP", "FN")), counts)
        check = json.loads((root / "holdout/check.json").read_text())
        for report in check.values():
            self.assertEqual(len(report["cases"]), 10)
            self.assertEqual(report["metrics"], metrics(report, report["conf"])[0])

    def test_real_pair(self):
        model = Consensus([Detector("models/rail_s.pt"), Detector("models/rail_refined.pt")])
        pred, run = model.predict(
            decode(Path("sample/images/val_0001.jpg").read_bytes()), conf=0.30, size=416
        )
        self.assertEqual(len(run["views"]), 4)
        self.assertEqual(len(pred), 2)
        expected = json.loads(Path("experiment/strong/both.json").read_text())["cases"][1]
        np.testing.assert_allclose(pred, [x for x in expected["pred"] if x[5] >= 0.3], atol=0.003)
