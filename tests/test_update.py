import hashlib
import json
import unittest
from pathlib import Path

from evaluation import metrics
from quality import inspect
from store import Library, files
from tempfile import TemporaryDirectory


class ReviewUpdate(unittest.TestCase):
    def test_one_picture_matches_full_scan(self):
        with TemporaryDirectory() as tmp:
            db = Library(tmp)
            try:
                sid = db.create("测试", ["spalling", "wheel burn", "squat"])
                db.add(sid, files("sample"))
                db.add(sid, files("sample/images/val_0001.jpg"))
                full = inspect(db.rows(sid))
                for i, row in enumerate(full):
                    single = inspect(db.rows(sid), only_id=row["id"])[i]
                    self.assertEqual(row["issues"], single["issues"])
            finally:
                db.db.close()

    def test_both_reports(self):
        before = json.loads(Path("experiment/report.json").read_text())
        after = json.loads(Path("experiment/refined/report.json").read_text())
        self.assertEqual([(x["name"], x["gt"]) for x in before["cases"]],
                         [(x["name"], x["gt"]) for x in after["cases"]])
        self.assertEqual(after["sha256"], hashlib.sha256(Path("models/rail_refined.pt").read_bytes()).hexdigest())
        for report in (before, after):
            print("mAP50", report["map50"], "mAP", report["map"], metrics(report,.25)[0])
