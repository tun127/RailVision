"""规则测试使用人工构造边界值；真实模型测试用 Ultralytics 随包照片。"""

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

from store import Library, files, STATES
from quality import inspect, parse, iou, yolo, DEFAULT
from detector import Detector, RAIL


class Core(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lib = Library(tmp.name)
        self.addCleanup(self.lib.db.close)
        self.sid = self.lib.create("测试", RAIL)
        self.raw = cv2.imencode(".png", np.zeros((120, 120, 3), dtype=np.uint8))[1].tobytes()
        self.box = [0, 0.5, 0.5, 0.2, 0.2]

    def rows(self):
        return inspect(self.lib.rows(self.sid))

    def test_negative_and_missing(self):
        self.lib.add(self.sid, [("空.png", self.raw, ""), ("缺.png", self.raw, None)])
        a, b = self.rows()
        self.assertFalse(a["errors"])
        self.assertTrue(b["blocked"])
        self.lib.update(a, [self.box + [0.9]], run={"test": True})
        tags = {x[0] for x in self.rows()[0]["issues"]}
        self.assertIn("负样本分歧", tags)
        self.assertNotIn("疑似漏标", tags)

    def test_invalid(self):
        boxes, errors = parse(
            "0 nan 0 1 1\n-1 .5 .5 1 1\n1 .5 .5 0 1\n1 0 0 .1 .1\n1.1 .5 .5 .2 .2", 3
        )
        self.assertFalse(boxes)
        self.assertEqual({e[0] for e in errors}, {"格式异常", "类别异常", "宽高非法", "坐标越界"})

    def test_image(self):
        self.lib.add(
            self.sid,
            [
                ("bad.jpg", b"bad", None),
                ("1.png", self.raw, ""),
                ("2.png", self.raw, ""),
                ("3.png", self.raw + b"x", ""),
            ],
        )
        tags = {k for r in self.rows() for k, _ in r["issues"]}
        self.assertTrue(
            {"图片损坏", "完全重复", "近似重复", "疑似模糊", "亮度异常", "分辨率异常"} <= tags
        )

    def test_overlap(self):
        self.assertAlmostEqual(iou(self.box, self.box), 1.0)
        self.assertEqual(iou(self.box, [0, 0.1, 0.1, 0.1, 0.1]), 0.0)
        self.lib.add(
            self.sid, [("1.png", self.raw, yolo([self.box, self.box, [1, 0.51, 0.5, 0.2, 0.2]]))]
        )
        row = self.rows()[0]
        self.assertTrue(row["blocked"])
        self.assertEqual(row["reasons"]["高重叠"], 15)

    def test_disagreements(self):
        self.lib.add(self.sid, [("t.png", self.raw, yolo([self.box]))])
        for x, cls, tag in [(0.5, 1, "疑似错标"), (0.6, 0, "疑似定位偏差"), (0.85, 0, "疑似漏标")]:
            self.lib.update(self.rows()[0], [[cls, x, 0.5, 0.2, 0.2, 0.9]], run={"test": True})
            self.assertIn(tag, {k for k, _ in self.rows()[0]["issues"]})
        self.assertEqual(len(self.lib.history(self.rows()[0])), 3)

    def test_roundtrip(self):
        self.lib.add(self.sid, [("同名.png", self.raw, None), ("同名.png", self.raw, "")])
        a, b = self.rows()
        self.lib.update(a, [self.box + [0.25]], run={"test": True})
        self.assertEqual(self.rows()[0]["state"], STATES[1])
        self.assertIn("低置信度", self.rows()[0]["reasons"])
        with self.assertRaises(ValueError):
            self.lib.update(a, [])
        self.lib.update(self.rows()[0], [self.box], True)
        self.lib.update(b, [], True)
        self.lib.update(self.rows()[0], [], run={"test": True})
        self.assertEqual(self.rows()[0]["boxes"], [self.box])
        z = zipfile.ZipFile(io.BytesIO(self.lib.export(self.rows(), RAIL)))
        self.assertEqual(z.read("labels/rv_000002.txt"), b"")
        self.assertEqual(z.read("labels/rv_000001.txt").decode(), yolo([self.box]))

    def test_real_yolo(self):
        from ultralytics.utils import ASSETS

        det = Detector("models/yolov8n.pt")
        sid = self.lib.create("COCO", det.names)
        self.lib.add(sid, files(str(ASSETS / "bus.jpg")))
        row = self.lib.rows(sid)[0]
        pred, meta = det.predict(self.lib.image(row))
        print("COCO / bus.jpg", meta, len(pred))
        self.assertTrue(pred and meta["network_ms"] > 0)
        self.lib.update(row, pred, run=meta)
        current = self.lib.rows(sid)[0]
        self.assertEqual(current["pred"], pred)
        self.assertFalse(current["human"])


if __name__ == "__main__":
    unittest.main()
