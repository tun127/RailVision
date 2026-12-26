import hashlib
import json
import unittest
from pathlib import Path

from detector import Detector, RAIL
from evaluation import metrics
from store import decode


class RailTest(unittest.TestCase):
    def test_report(self):
        report = json.loads(Path("experiment/report.json").read_text(encoding="utf-8"))
        self.assertEqual(len(report["cases"]), 96)
        self.assertEqual(report["names"], RAIL)
        digest = hashlib.sha256(Path("models/rail_best.pt").read_bytes()).hexdigest()
        self.assertEqual(digest, report["sha256"])
        for conf in [0.1, 0.25, 0.5]:
            stats, matrix, cases = metrics(report, conf)
            self.assertEqual(sum(c["fp"] for c in cases), stats["FP"])
            self.assertEqual(sum(c["fn"] for c in cases), stats["FN"])
            self.assertEqual(stats["TP"] + stats["FN"], sum(len(c["gt"]) for c in cases))
            self.assertEqual(stats["TP"] + stats["FP"], sum(len(c["pred"]) for c in cases))
            self.assertEqual(matrix.shape, (4, 4))

    def test_rail_inference(self):
        model = Detector("models/rail_best.pt")
        self.assertEqual(model.names, RAIL)
        image = decode(Path("sample/images/val_0001.jpg").read_bytes())
        boxes, meta = model.predict(image)
        self.assertTrue(boxes)
        print("RSD / val_0001.jpg", meta, boxes)
