"""使用真实归档回放。用临时库验证来源、图片身份和已有工作的保护。"""
import io
import json
import tempfile
import unittest
import zipfile
import yaml
from pathlib import Path
from unittest.mock import patch

from detector import RAIL
from quality import inspect
from replay import replay_plan
from store import Library, files
from triage import totals


class ReplayTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.db = Library(Path(root.name))
        self.addCleanup(self.db.db.close)
        self.sid = self.db.create("回放", RAIL)
        self.db.add(self.sid, files("sample"))

    def plan(self):
        return replay_plan(self.db.rows(self.sid), self.db.root)

    @patch("detector.Detector.__init__", side_effect=AssertionError("回放不应加载模型"))
    def test_validation_records_only(self, _):
        plan = self.plan()
        self.assertEqual(len(plan), 20)
        for row, pred, run in plan:
            self.assertTrue(run["replay"])
            self.assertFalse(set(run) & {"gt", "network_ms", "ms"})
            self.db.update(row, pred, run=run)
            if row["original"] is not None:
                self.assertEqual(self.db.sample(self.sid, row["id"])["boxes"], row["boxes"])
        rows = self.db.rows(self.sid)
        self.assertEqual(totals(rows)["pending"], 6)
        self.assertEqual(rows[0]["boxes"], [])
        self.assertEqual(len(rows[1]["pred"]), 2)
        self.assertEqual(self.plan(), [])
        self.assertEqual(self.db.history(rows[1])[0]["event"], "历史预测回放")

    def test_skip_existing_review_and_live_run(self):
        a, b, *_ = self.db.rows(self.sid)
        self.db.update(a, [], confirm=True)
        self.db.update(b, [], run={"model": "unit-test"})
        self.assertEqual(len(self.plan()), 18)
        self.assertEqual([r["rev"] for r in self.db.rows(self.sid)[:2]], [1, 1])

    def test_modified_image_rejected(self):
        row = self.db.rows(self.sid)[-1]
        (self.db.root / row["asset"]).write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "内容不一致"):
            self.plan()
        self.assertFalse(any(x["rev"] for x in self.db.rows(self.sid)))

    def test_validation_export_separates_training_and_hard_cases(self):
        self.db.update(self.db.rows(self.sid)[0], [[2,.3,.5,.2,.1]], confirm=True)
        rows = inspect([self.db.sample(self.sid, 1)])
        for demo in (True, False):
            for hard in (True, False):
                data = self.db.export(rows, RAIL, hard, demo=demo)
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    review = json.loads(z.read("review.json"))
                    self.assertEqual((review["demo_only"], review["review_only"]), (demo, hard))
                    self.assertEqual(review["samples"][0]["sha256"], rows[0]["info"]["sha"])
                    self.assertEqual("演示验证图请勿回训.txt" in z.namelist(), demo)
                    self.assertEqual("data.yaml" not in z.namelist(), hard)
                    if not hard:
                        spec = yaml.safe_load(z.read("data.yaml"))
                        self.assertEqual(spec["train"], None if demo else "images")
                        self.assertEqual(spec["val"], "images" if demo else None)
